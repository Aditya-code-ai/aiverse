"""Post-run checks for make reproduce. No model training or new draws."""

import json
from pathlib import Path

from agents.campaign_auditor.data_loader import DATES
from agents.campaign_auditor.evaluate import ART, Record
from agents.campaign_auditor.stress_test import PLAN, TEST, TYPES, VALIDATION


def read(path):
    return json.loads(path.read_text())


def check_metrics():
    for name, seeds in [("validation", VALIDATION), ("test", TEST)]:
        report = read(ART / f"{name}_metrics.json")
        rows = report["draws"]
        assert tuple(row["seed"] for row in rows) == seeds
        for method in ("auditor", "jump"):
            for row in rows:
                counts = row[method]
                assert counts["total"] == sum(counts[k] for k in TYPES)
                assert all(
                    0 <= counts[k] <= limit for k, limit in zip(TYPES, (3, 3, 4))
                )
            for key, mean in report["means"][method].items():
                assert mean == sum(row[method][key] for row in rows) / len(rows)


def verify(root):
    check_metrics()
    summary = read(ART / "plan_metrics.json")
    cohort = None
    for date, seed in zip(DATES, PLAN):

        def rows(suffix, date=date):
            with (root / f"{date}{suffix}.jsonl").open() as f:
                result = [Record.model_validate_json(line) for line in f]
            assert all(row.plan_date == date for row in result)
            assert len(result) == len({row.creator_id for row in result})
            assert sum(row.trust_tier == "FLAGGED" for row in result) == round(
                0.2 * len(result)
            )
            return result

        clean = rows("")
        assert len(clean) == 1256
        ids = {r.creator_id for r in clean}
        if cohort is None:
            cohort = ids
        assert cohort == ids
        assert all(
            r.eligible
            == (
                r.is_brief_fit
                and r.posts_last_28d >= 3
                and r.brand_safety_status == "SAFE"
            )
            for r in clean
        )
        eligible = sorted(r.creator_id for r in clean if r.eligible)
        assert eligible == read(ART / f"eligible_{date}.json")
        stress = rows("_stress")
        assert sorted(r.creator_id for r in stress) == eligible
        truth = read(root / f"{date}_truth.json")
        altered = set(truth["alterations"])
        assert altered <= set(eligible)
        assert len(altered) == round(0.2 * len(eligible))
        assert truth["credit_multiplier"] == {
            k: int(k not in altered) for k in eligible
        }
        assert summary[date] == {
            "seed": seed,
            "eligible": len(eligible),
            "altered": len(altered),
            "caught": sum(
                r.trust_tier == "FLAGGED" and r.creator_id in altered for r in stress
            ),
        }
    print(
        "Verified both benchmarks, 6,280 creator records, all eligible lists and stress exports."
    )


if __name__ == "__main__":
    verify(Path("outputs"))
