import numpy as np
import pandas as pd
import polars as pl
import pytest

from .calibrate import bounds, calibrate
from .evaluate import bootstrap
from .features import BANNED, History, fit_svd, guard, target
from .predict import inverse
from .train import blend_weight


def fixture():
    days = np.arange("2019-05-01", "2019-07-01", dtype="datetime64[D]")
    n = len(days)
    df = pl.DataFrame(
        {
            "channel_id": ["a"] * n + ["b"] * n,
            "published_at": np.tile(days, 2),
            "title": ["Budget headset review!"] * (2 * n),
            "view_count": np.arange(2 * n),
            "split": np.tile(
                np.where(days < np.datetime64("2019-06-11"), "train", "tune"), 2
            ),
            "is_unseen_creator": [False] * n + [True] * n,
        }
    )
    h = History(df)
    h.emb = np.random.default_rng(1).normal(size=(n * 2, 24)).astype("f")
    h.emb /= np.linalg.norm(h.emb, axis=1, keepdims=True)
    h.bind(h.emb, h.emb[0], fit_svd(df, h.emb))
    return h


@pytest.mark.parametrize("col", sorted(BANNED))
def test_banned(col):
    with pytest.raises(AssertionError):
        guard(pd.DataFrame({col: [3]}), [col])


def test_maturity_and_counts():
    h = fixture()
    idx, t, end = h.posts("train")
    assert idx[0] == 16 and end[0] == 10 and not h.held[idx].any()
    x, u = h.build((idx, t, end), "post")
    assert u[0] == 4.5 and x.review[0] == 1 and x.headset[0] == 1
    assert x.days_since_last_post[0] == 7 and x.posts_last_7d[0] == 7
    assert x.momentum_streak[0] == 5 and x.trend_slope_10[0] == 1
    assert not h.held[h.posts("tune")[0]].any()
    assert h.posts("train", 3)[0][0] == 9


def test_svd_isolation():
    h = fixture()
    old = fit_svd(h.df, h.emb)
    h.emb[h.held | (h.df["split"] == "tune").to_numpy()] = 9000
    np.testing.assert_array_equal(old.components_, fit_svd(h.df, h.emb).components_)


def test_plan_cannot_read_future_or_neighbor():
    h = fixture()
    rows = h.plans("2019-06-01")
    x, u = h.build(rows, "plan")
    assert list(u) == [19.5, 80.5]
    assert "title_svd_0" not in x
    for e, stop in zip(rows[2], [61, 122]):
        h.views[e:stop] = 999999
        h.emb[e:stop] = 1234
    after, v = h.build(rows, "plan")
    pd.testing.assert_frame_equal(x, after)
    np.testing.assert_array_equal(u, v)


def test_only_three():
    h = fixture()
    rows = tuple(v[:1] for v in h.posts("tune", 3))
    x, u = h.build(rows, "cold")
    h.views[: rows[2][0] - 3] = 1e8
    y, v = h.build(rows, "cold")
    pd.testing.assert_frame_equal(x, y)
    np.testing.assert_array_equal(u, v)


def test_math():
    assert blend_weight(np.array([1.0]), np.array([2.0]), np.array([0.0])) == 0.5
    assert calibrate(np.arange(9), np.zeros(9), np.zeros(9)) == 7
    lo, hi = bounds(np.array([2.0]), np.array([1.0]), 0.5)
    assert lo[0] == 0.5 and hi[0] == 2.5
    u = np.array([0.0, 2.0, 54.0])
    np.testing.assert_allclose(inverse(target(u, u), u), u)
    assert inverse(-100.0, 4) == 0.0
    assert bootstrap([0, 0, 1], {"gain": np.ones(3)})["gain"]["ci95"] == [1.0, 1.0]


def test_frozen_round_trip(tmp_path, monkeypatch):
    from . import train
    from .features import COLD, guard
    from .predict import Forecast, Predictor, bind_frozen, run_tree, tree
    from .splits import DATES

    # Multiple independent creators with varying activity and titles.
    rng = np.random.default_rng(7)
    days = np.arange("2018-10-01", "2019-09-30", dtype="datetime64[D]")
    frames = []
    for j in range(10):
        dates = days[rng.random(len(days)) < 0.18]
        split = np.where(
            dates < np.datetime64("2019-06-11"),
            "train",
            np.where(dates < np.datetime64("2019-08-06"), "tune", "test"),
        )
        frames.append(
            pl.DataFrame(
                {
                    "channel_id": [str(j)] * len(dates),
                    "published_at": dates,
                    "title": [
                        "Review" if i % 2 else "Setup?" for i in range(len(dates))
                    ],
                    "view_count": rng.integers(1, 1000, size=len(dates)),
                    "split": split,
                    "is_unseen_creator": [j == 9] * len(dates),
                }
            )
        )
    h = History(pl.concat(frames))
    emb = rng.normal(size=(h.df.height, 32)).astype("f")
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    monkeypatch.setitem(train.PARAMS, "n_estimators", 5)
    monkeypatch.setitem(train.CAT, "iterations", 5)
    train.train(h, emb, emb[0], tmp_path)
    bind_frozen(h, emb, tmp_path)
    for mode in ["post", "plan"]:
        predictor = Predictor(tmp_path, mode)
        records = list(predictor.records(h, DATES[0] if mode == "plan" else None))
        assert records
        for r in records:
            assert Forecast.model_validate_json(r.model_dump_json()) == r
            assert r.lower_80_views <= r.upper_80_views and len(r.top_drivers) == 2
            assert r.interval_width_log == r.q90_log - r.q10_log
    x, _ = h.build(h.posts("test", 3), "cold")
    assert len(run_tree(tree(tmp_path, "cold"), guard(x, COLD))) == len(x)


def test_publish_windows_exclude_held_and_out_of_window_labels():
    h = fixture()
    x, y = h.publish_training()
    # This creator stops on June 30. Perturb all holdout dates and all
    # post-training dates, then verify the weekly training examples are identical.
    train = h.df.filter((~pl.col("is_unseen_creator")) & (pl.col("split") == "train"))
    x2, y2 = History(train).publish_training()
    pd.testing.assert_frame_equal(x, x2)
    np.testing.assert_array_equal(y, y2)


def test_cadence_maturity_boundary():
    h = fixture()
    rows = h.plans("2019-06-12")
    x, u = h.build(rows, "plan")
    assert list(u) == [30.5, 91.5]
    assert list(x.posts_last_7d) == [7, 7]
    assert list(x.posts_last_28d) == [28, 28]
    assert list(x.posts_last_56d) == [36, 36]
    assert list(x.days_since_last_post) == [7, 7]
    assert (h.cadence(*rows).cadence_consistency == 1).all()


def test_same_day_cutoff_and_unknown_target_title():
    h = fixture()
    rows = tuple(a[:1] for a in h.posts("tune"))
    idx, _t, end = rows
    x_post, u = h.build(rows, "post")
    x_plan, _ = h.build(rows, "plan")
    # Only the known post title may change a feature, never a recent view.
    h.views[end[0] :] = 0
    h.projected[idx] = 99
    h.emb[idx] = 0
    after, v = h.build(rows, "post")
    future, _ = h.build(rows, "plan")
    pd.testing.assert_frame_equal(x_plan, future)
    np.testing.assert_array_equal(u, v)
    assert not np.array_equal(x_post.title_svd_0, after.title_svd_0)
    np.testing.assert_array_equal(x_post.log_usual_views, after.log_usual_views)
