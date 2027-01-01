"""Frozen post-level evaluation with paired, creator-cluster resampling."""

from pathlib import Path

import numpy as np

from .baselines import read_archive, usual
from .features import COLD, guard, target
from .predict import Predictor, run_tree, tree
from .splits import SEED
from .train import dump, summary


def bootstrap(groups, deltas):
    _, inv = np.unique(groups, return_inverse=True)
    n = np.bincount(inv)
    total = np.stack([np.bincount(inv, weights=v) for v in deltas.values()], axis=1)
    rng = np.random.default_rng(SEED)
    sample = rng.integers(len(n), size=(1000, len(n)))
    means = total[sample].sum(axis=1) / n[sample].sum(axis=1)[:, None]
    intervals = np.percentile(means, [2.5, 97.5], axis=0)
    return {
        name: {"gain": float(v.mean()), "ci95": ci.tolist(), "win": bool(ci[0] > 0)}
        for (name, v), ci in zip(deltas.items(), intervals.T, strict=True)
    }


def evaluate(h, root, freeze):
    root = Path(root)
    model = Predictor(root, "post")
    rows = h.posts("test")
    idx = rows[0]
    u, p, lo, hi, _, _ = model.predict(h, rows)
    y = target(h.views[idx], u)
    lower, upper = model.config["baseline_quantiles"]
    metrics = {"freeze_commit": freeze, "bootstrap_replicates": 1000}
    held = h.held[idx]
    for key, m in [("all", np.ones(len(idx), bool)), ("seen", ~held), ("unseen", held)]:
        result = summary(y[m], p[m], lo[m], hi[m])
        ref = summary(y[m], usual(y[m]), lower, upper)
        ci = bootstrap(
            h.group[idx[m]],
            {
                "mae": abs(y[m]) - abs(y[m] - p[m]),
                "width": (upper - lower) - (hi[m] - lo[m]),
            },
        )
        metrics[key] = {
            "model": result,
            "baseline": ref,
            "improvements": ci,
            "interval_pass": 0.75 <= result["coverage"] <= 0.85 and ci["width"]["win"],
            "median_abs_error": float(np.median(abs(y[m] - p[m]))),
            "p90_abs_error": float(np.quantile(abs(y[m] - p[m]), 0.9)),
            "below": float((y[m] < lo[m]).mean()),
            "above": float((y[m] > hi[m]).mean()),
        }
    # Only three prior posts reach this estimator. Rebase its raw forecast
    # to the common ten-post target strictly inside evaluation.
    cold_rows = h.posts("test", 3)
    if not np.array_equal(cold_rows[0], idx[held]):
        raise ValueError("Frozen cold cohort mismatch")
    x, u3 = h.build(cold_rows, "cold")
    pred3 = run_tree(tree(root, "cold"), guard(x, COLD))
    diff = abs(target(h.views[idx[held]], u3) - pred3)
    metrics["cold_report_only"] = {
        "n": len(diff),
        "mae": float(diff.mean()),
        "gains": bootstrap(
            h.group[idx[held]],
            {
                "vs_usual": abs(y[held]) - diff,
                "full_vs_cold": diff - abs(y[held] - p[held]),
            },
        ),
    }
    r, answers = read_archive(h, root / "llm_baseline_200.jsonl")
    err = abs(y[r] - target(answers, u[r]))
    metrics["llm_200"] = {
        "seen": int((~held[r]).sum()),
        "unseen": int(held[r].sum()),
        "llm_mae": float(err.mean()),
        "model_mae": float(abs(y[r] - p[r]).mean()),
        "usual_mae": float(abs(y[r]).mean()),
        "gains": bootstrap(h.group[idx[r]], {"vs_llm": err - abs(y[r] - p[r])}),
    }
    dump(root / "test_metrics.json", metrics)
    return metrics
