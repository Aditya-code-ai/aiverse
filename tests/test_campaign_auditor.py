from collections import Counter

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from agents.campaign_auditor.baselines import jump_score
from agents.campaign_auditor.brief_fit import gate, safety
from agents.campaign_auditor.data_loader import DATES, FIELDS, Data, integrity
from agents.campaign_auditor.detectors import (
    History,
    burst_score,
    calibrate_gaps,
    detect,
    drift_score,
    gap_features,
    histories,
    mad,
)
from agents.campaign_auditor.evaluate import Record, credited_views, records, validate
from agents.campaign_auditor.fusion import fit, fuse, standardize
from agents.campaign_auditor.stress_test import (
    PLAN,
    TEST,
    VALIDATION,
    Simulator,
    burst,
    deletion,
)


@pytest.fixture
def data():
    frame = pd.DataFrame(
        {
            "channel_id": ["seen", "seen", "held", "seen", "held"],
            "video_id": list("abcde"),
            "upload_date": pd.to_datetime(
                ["2019-06-10", "2019-06-11", "2019-08-05", "2019-08-06", "2019-08-13"]
            ),
            "is_unseen_creator": [False, False, True, False, True],
            "split": ["train", "tuning", "tuning", "test", "test"],
            "description": [""] * 5,
            "title": ["title"] * 5,
            "view_count": range(5),
            "subscribers_cc": [999] * 5,
        }
    )
    return Data(frame, ("seen", "held"), frozenset(["held"]), [], {})


def test_isolation(data):
    bounds = {
        "train": ("2019-06-10", "2019-06-10", 1),
        "tuning": ("2019-06-11", "2019-08-05", 2),
        "test": ("2019-08-06", "2019-09-30", 2),
    }
    integrity(data.videos, data.ids, data.held, bounds)
    assert data.benchmark("validation").video_id.tolist() == ["b"]
    assert data.benchmark("test").video_id.tolist() == ["d", "e"]
    assert data.prior(DATES[0]).video_id.tolist() == list("abc")
    assert data.prior(DATES[1]).video_id.tolist() == list("abcd")
    data.videos.loc[2, "is_unseen_creator"] = False
    with pytest.raises(ValueError, match="holdout"):
        integrity(data.videos, data.ids, data.held, bounds)
    data.videos.loc[2, "is_unseen_creator"] = True
    data.videos.loc[[1, 3], "split"] = ["test", "tuning"]
    with pytest.raises(ValueError, match="boundary"):
        integrity(data.videos, data.ids, data.held, bounds)


@pytest.mark.parametrize("bad", [2, 3, 0])
def test_validation_refuses_contamination(data, bad, monkeypatch, tmp_path):
    monkeypatch.setattr(data, "benchmark", lambda phase: data.videos.iloc[[1, bad]])
    with pytest.raises(ValueError, match="leakage"):
        validate(data, None, None, tmp_path)


def test_no_followers(data):
    assert "subscribers_cc" not in FIELDS
    vectors = np.eye(5)

    def run():
        hs = dict(histories(data.videos, vectors))
        assert History._fields == ("days", "views", "vectors")
        return detect(hs["seen"], calibrate_gaps(hs))

    a = run()
    data.videos["subscribers_cc"] = np.inf
    np.testing.assert_array_equal(a, run())


def test_burst_against_exhaustive_scan():
    rng = np.random.default_rng(42)
    for n in (3, 7, 33, 200, 500):
        days = np.sort(rng.integers(0, 70, n))
        views = rng.integers(0, 20, n).astype(float)
        scores = []
        for t in range(days[0], days[-1] - 12):
            inside = (days >= t) & (days < t + 14)
            if 2 <= inside.sum() < n:
                scores.append(
                    np.log((views[inside].min() + 1) / (np.median(views[~inside]) + 1))
                )
        expected = max(scores, default=0) / max(0.25, mad(np.log1p(views)))
        assert burst_score(days, views) == pytest.approx(expected)


def test_gap_and_drift():
    g = np.array([1, 1, 1, 17])
    np.testing.assert_allclose(
        gap_features(np.r_[0, g.cumsum()]),
        [17 / 20, np.log1p(17 / 1.5), 17 / (np.percentile(g, 90) + 0.5)],
    )
    v = np.eye(2)[[0] * 10 + [1] * 5]
    assert drift_score(v) == pytest.approx(25)
    assert drift_score(v[:5]) == 0


def test_baseline():
    assert jump_score(np.array([1.0] * 10 + [10, 5])) == 5
    assert jump_score(np.ones(11)) == 0
    assert jump_score(np.array([1.0] * 5 + [3.0] * 5 + [10, 6])) == 2
    assert jump_score(np.zeros(15)) == 0


def test_fusion_and_seed_boundaries():
    assert len(set(VALIDATION + TEST + PLAN)) == 75
    x = np.array([[1, 3, 1], [1, 1, 3]])
    s = standardize(x)
    np.testing.assert_allclose(fuse(s, [1, 2, 3]), [2, 3])
    np.testing.assert_allclose(fuse(np.ones((1, 3)), [1, 2, 3]), [3.45])
    with pytest.raises(ValueError):
        fit([])


def test_draw_repeatable_and_plan_credit():
    hs = {
        str(i): History(np.arange(56), np.ones(56), np.tile(np.eye(60)[i], (56, 1)))
        for i in range(60)
    }
    sim = Simulator(hs, calibrate_gaps(hs))
    a = sim.draw(42)
    assert len(set(a.ids)) == 50
    assert Counter(a.planted.values()) == {"burst": 3, "deletion": 3, "drift": 4}
    np.testing.assert_allclose(a.scores, sim.draw(42).scores)
    with pytest.raises(ValueError):
        fit([sim.draw(TEST[0])] * 50)
    d = sim.draw(PLAN[0], list(hs)[:25])
    assert len(d.planted) == 5
    assert sum(credited_views(dict.fromkeys(d.ids, 100), d.planted).values()) == 2000
    rng = np.random.default_rng(42)
    h = hs["0"]
    assert (burst(h, rng).views == 5).sum() == 14
    assert len(deletion(h, rng).days) in (37, 38)
    assert np.all(h.views == 1)
    assert np.all(sim.drift("0", rng).vectors[-5:, 0] == 0)


def test_gate():
    assert gate(3, 0.25, 0, "SAFE")["eligible"]
    assert gate(3, 0, 0.35, "SAFE")["eligible"]
    assert not gate(2, 1, 1, "SAFE")["eligible"]
    assert not gate(3, 0.249, 0.349, "SAFE")["eligible"]
    assert safety("Headset unboxing") == "SAFE"
    assert safety("violent shooter") == "REVIEW"
    for text in ("gore", "NSFW", "gambling", "blood and porn"):
        assert safety(text) == "BLOCK"
        assert not gate(5, 0.8, 1, safety(text))["eligible"]


def test_output_schema():
    ids = list("abcde")
    gates = dict.fromkeys(ids, gate(3, 0.25, 0, "SAFE"))
    result = list(
        records(ids, DATES[0], gates, np.arange(15).reshape(5, 3), [1.0, 1.0, 1.0])
    )
    assert sum(r.trust_tier == "FLAGGED" for r in result) == 1
    for r in result:
        assert Record.model_validate_json(r.model_dump_json()) == r
    for bad in [
        {"subscribers_cc": 10},
        {"trust_risk_score": 1.1},
        {"plan_date": "2019-08-07"},
        {"brand_safety_status": "UNKNOWN"},
    ]:
        with pytest.raises(ValidationError):
            Record.model_validate(result[0].model_dump() | bad)
