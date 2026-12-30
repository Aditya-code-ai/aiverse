"""Run with python -m agents.campaign_auditor.evaluate."""

import argparse
import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .brief_fit import CONFIG, classify
from .data_loader import DATES, load, require
from .detectors import calibrate_gaps, histories
from .embeddings import GRAPH, MODEL, REV, Encoder
from .fusion import fit, fuse, rank, standardize
from .stress_test import PLAN, TEST, TYPES, VALIDATION, Simulator

ART = Path(__file__).with_name("artifacts")
FLAGS = ("BURST_5X_SUSPECTED", "DELETION_1_3_SUSPECTED", "TOPIC_DRIFT_5_SUSPECTED")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Scores(Strict):
    burst_z: float
    deletion_z: float
    drift_z: float


class Record(Strict):
    creator_id: str = Field(min_length=1)
    plan_date: Literal[*DATES]
    eligible: bool
    is_brief_fit: bool
    posts_last_28d: int = Field(ge=0)
    brand_safety_status: Literal["SAFE", "REVIEW", "BLOCK"]
    trust_risk_score: float = Field(ge=0, le=1)
    trust_tier: Literal["FLAGGED", "TRUSTED"]
    anomaly_flags: list[Literal[*FLAGS]]
    detector_scores: Scores
    evidence_summary: str
    model_version: Literal["ca_youniverse_v1.0_frozen"] = "ca_youniverse_v1.0_frozen"


def save(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def metrics(draws, w):
    def report(d, scores):
        selected = [d.planted.get(d.ids[i]) for i in rank(scores)[:10]]
        counts = {t: selected.count(t) for t in TYPES}
        return dict(total=sum(counts.values()), **counts)

    rows = [
        {
            "seed": d.seed,
            "auditor": report(d, fuse(standardize(d.scores), w)),
            "jump": report(d, d.jumps),
        }
        for d in draws
    ]
    means = {
        model: {
            t: float(np.mean([r[model][t] for r in rows])) for t in ("total", *TYPES)
        }
        for model in ("auditor", "jump")
    }
    return {
        "means": means,
        "target_met": means["auditor"]["total"] >= 6
        and means["auditor"]["total"] > means["jump"]["total"],
        "draws": rows,
    }


def build(frame, encoder, cache):
    frame = frame.reset_index(drop=True)
    vectors = np.empty((len(frame), 384), np.float32)
    for idx, values in encoder.cached(frame, cache):
        vectors[idx] = values
    return dict(histories(frame, vectors))


def validate(data, encoder, cache, out):
    frame = data.benchmark("validation")
    require(
        set(frame.split) == {"tuning"}
        and not set(frame.channel_id) & data.held
        and not frame.is_unseen_creator.any(),
        "validation leakage",
    )
    hs = build(frame, encoder, cache)
    calibration = calibrate_gaps(hs)
    sim = Simulator(hs, calibration)
    draws = [sim.draw(seed) for seed in VALIDATION]
    w = fit(draws)
    result = metrics(draws, w)
    save(out / "validation_metrics.json", result)
    save(
        out / "weights.json",
        {
            "gap_calibration": calibration,
            "weights": dict(zip(TYPES, w)),
            "model": MODEL,
            "revision": REV,
            "graph": GRAPH,
            "split": "tuning",
            "creators": len(sim.keys),
            "videos": len(frame),
            "seeds": list(VALIDATION),
        },
    )
    print("Validation", w, result["means"], flush=True)
    return w, calibration


def records(ids, date, gates, z, w):
    s = standardize(z)
    order = rank(fuse(s, w))
    for position, i in enumerate(order):
        k = ids[i]
        flagged = position < round(0.2 * len(ids))
        main = int(np.argmax(s[i] * w))
        name = ("14-day burst", "inter-post gap", "five-post topic drift")[main]
        yield Record(
            creator_id=k,
            plan_date=date,
            **gates[k],
            trust_risk_score=1 - position / max(len(ids) - 1, 1),
            trust_tier="FLAGGED" if flagged else "TRUSTED",
            anomaly_flags=[FLAGS[main]] if flagged else [],
            detector_scores=Scores(
                **dict(zip(("burst_z", "deletion_z", "drift_z"), z[i]))
            ),
            evidence_summary=f"Strongest weighted signal: {name} (z={z[i, main]:.2f}). Risk rank {position + 1} of {len(ids)}.",
        )


def export(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(r.model_dump_json() + "\n")


def credited_views(views, altered):
    """Budget Planner adapter. Preserve each creator's spend, zero affected views."""
    return {k: 0 if k in altered else v for k, v in views.items()}


def plan(data, date, seed, vectors, query, w, calibration, out, outputs):
    prior = data.prior(date)
    hs = dict(histories(prior, vectors))
    require(set(hs) == set(data.ids), "missing plan histories")
    day = np.datetime64(date, "D").astype(int)
    require(all(h.days.max() < day for h in hs.values()), "future post")
    recent = prior.groupby("channel_id").tail(CONFIG["recent_posts"])
    gates = {}
    for k, g in recent.groupby("channel_id"):
        texts = (g.title + "\n" + g.description).tolist()
        gates[k] = classify(texts, hs[k], day, query)
    ids = [k for k in data.ids if gates[k]["eligible"]]
    save(out / f"eligible_{date}.json", ids)
    sim = Simulator(hs, calibration)
    clean = np.array([sim.original[k][0] for k in data.ids])
    export(outputs / f"{date}.jsonl", records(data.ids, date, gates, clean, w))
    draw = sim.draw(seed, ids)
    export(
        outputs / f"{date}_stress.jsonl", records(draw.ids, date, gates, draw.scores, w)
    )
    flagged = [
        ids[i] for i in rank(fuse(standardize(draw.scores), w))[: len(draw.planted)]
    ]
    summary = {
        "seed": seed,
        "eligible": len(ids),
        "altered": len(draw.planted),
        "caught": len(set(flagged) & draw.planted.keys()),
    }
    save(
        outputs / f"{date}_truth.json",
        dict(
            **summary,
            alterations=draw.planted,
            credit_multiplier=credited_views(dict.fromkeys(ids, 1), draw.planted),
        ),
    )
    print(date, summary, flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--hf-repo")
    p.add_argument("--cache", default=".cache")
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--outputs", type=Path, default=Path("outputs"))
    args = p.parse_args()
    data = load(args.data, args.hf_repo)
    encoder = Encoder()
    w, calibration = validate(data, encoder, args.cache, ART)
    if args.validate_only:
        return
    test = Simulator(build(data.benchmark("test"), encoder, args.cache), calibration)
    result = metrics([test.draw(seed) for seed in TEST], w)
    save(ART / "test_metrics.json", result)
    print("Test", result["means"], flush=True)
    del test
    query = encoder.encode([CONFIG["query"]])[0]
    vectors = np.empty((len(data.videos), 384), np.float32)
    summary = {}
    last = np.datetime64("2017-10-01")
    for date, seed in zip(DATES, PLAN):
        new = data.prior(date)
        new = new.loc[new.upload_date >= last]
        for index, values in encoder.cached(new, args.cache):
            vectors[index] = values
        last = np.datetime64(date)
        summary[date] = plan(
            data, date, seed, vectors, query, w, calibration, ART, args.outputs
        )
    save(ART / "plan_metrics.json", summary)


if __name__ == "__main__":
    main()
