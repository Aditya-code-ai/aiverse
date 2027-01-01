"""Fit only on seen training data. Tune weights and calibrate only on seen tuning data."""

import gzip
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from catboost import CatBoostRegressor

from .baselines import empirical, usual
from .calibrate import bounds, calibrate
from .features import COLD, PLAN, POST, PUBLISH, fit_svd, guard, target
from .splits import SEED

PARAMS = {
    "random_state": SEED,
    "n_jobs": 4,
    "n_estimators": 180,
    "learning_rate": 0.06,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
}
CAT = {
    "loss_function": "MAE",
    "random_seed": SEED,
    "iterations": 300,
    "depth": 6,
    "learning_rate": 0.07,
    "thread_count": 4,
    "verbose": False,
    "allow_writing_files": False,
}


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def save_tree(model, path):
    raw = model.booster_.model_to_string().encode()
    path.write_bytes(gzip.compress(raw, mtime=0))


def blend_weight(y, a, b):
    # MAE is minimized by a weighted median of (y-b)/(a-b).
    diff = a - b
    keep = diff != 0
    if not keep.any():
        return 0.5
    z = (y - b)[keep] / diff[keep]
    w = np.abs(diff[keep])
    order = np.argsort(z)
    i = np.searchsorted(np.cumsum(w[order]), w.sum() / 2)
    return float(np.clip(z[order[i]], 0, 1))


def summary(y, p, lo, hi):
    return {
        "n": len(y),
        "mae": float(np.mean(abs(y - p))),
        "coverage": float(np.mean((lo <= y) & (y <= hi))),
        "mean_width_log": float(np.mean(hi - lo)),
    }


def example(h, split, mode):
    rows = h.posts(split, 3 if mode == "cold" else 10)
    idx = rows[0]
    if split not in ("train", "tune") or h.held[idx].any():
        raise AssertionError("Invalid fitting rows")
    X, u = h.build(rows, mode)
    return X, target(h.views[idx], u)


def fit_mode(h, root, mode):
    x, y = example(h, "train", mode)
    z, v = example(h, "tune", mode)
    cols = {"post": POST, "plan": PLAN}[mode]
    guard(x, cols)
    guard(z, cols)
    print(mode, len(y), len(v), flush=True)
    pred = []
    for name, kwargs in [
        ("point", {"objective": "regression_l1"}),
        ("q10", {"objective": "quantile", "alpha": 0.1}),
        ("q90", {"objective": "quantile", "alpha": 0.9}),
    ]:
        model = lgb.LGBMRegressor(**PARAMS, **kwargs).fit(x, y)
        save_tree(model, root / f"{mode}_{name}.txt.gz")
        pred.append(model.predict(z))
    cat = CatBoostRegressor(**CAT).fit(x, y)
    cat.save_model(str(root / f"{mode}.cbm"))
    b = cat.predict(z, thread_count=4)
    a, low, high = pred
    w = blend_weight(v, a, b)
    q = calibrate(v, low, high)
    lo, hi = bounds(low, high, q)
    ref = empirical(y)
    metrics = {
        "usual": summary(v, usual(v), *ref),
        "lightgbm": summary(v, a, low, high),
        "ensemble_cqr": summary(v, w * a + (1 - w) * b, lo, hi),
    }
    return {
        "lightgbm_weight": w,
        "Q_hat": q,
        "baseline_quantiles": ref.tolist(),
        "train_n": len(y),
        "tune_n": len(v),
    }, metrics


def train(h, emb, brief, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    svd = fit_svd(h.df, emb)
    np.savez_compressed(
        root / "svd.npz",
        components=svd.components_,
        brief=brief,
        singular_values=svd.singular_values_,
        explained_variance=svd.explained_variance_,
        explained_variance_ratio=svd.explained_variance_ratio_,
    )
    h.bind(emb, brief, svd)
    config = {
        "lightgbm": PARAMS,
        "catboost": CAT,
        "svd_n": int(((h.df["split"] == "train") & ~h.df["is_unseen_creator"]).sum()),
    }
    tune = {}
    for mode in ("post", "plan"):
        config[mode], tune[mode] = fit_mode(h, root, mode)
    x, y = example(h, "train", "cold")
    cold = {
        "reg_alpha": 5.0,
        "reg_lambda": 10.0,
        "max_depth": 3,
        "objective": "regression_l1",
    }
    config["cold"] = cold
    save_tree(
        lgb.LGBMRegressor(**PARAMS, **cold).fit(guard(x, COLD), y), root / "cold.txt.gz"
    )
    x, y = h.publish_training()
    save_tree(
        lgb.LGBMClassifier(**PARAMS, objective="binary").fit(guard(x, PUBLISH), y),
        root / "publish.txt.gz",
    )
    dump(root / "calibration.json", config)
    dump(root / "tuning_metrics.json", tune)
