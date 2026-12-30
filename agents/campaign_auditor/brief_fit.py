import json
import re
from pathlib import Path

import numpy as np

from .detectors import unit

CONFIG = json.loads(
    Path(__file__).with_name("artifacts").joinpath("brief_fit.json").read_text()
)


def pattern(name):
    return re.compile(
        r"(?<!\w)(?:" + "|".join(map(re.escape, CONFIG[name])) + r")(?!\w)",
        re.IGNORECASE,
    )


KEYWORDS, BLOCK, REVIEW = map(pattern, ["keywords", "block", "review"])


def safety(text):
    if BLOCK.search(text):
        return "BLOCK"
    if REVIEW.search(text):
        return "REVIEW"
    return "SAFE"


def gate(count, rate, similarity, status):
    fit = bool(rate >= 0.25 or similarity >= 0.35)
    return {
        "posts_last_28d": int(count),
        "is_brief_fit": fit,
        "brand_safety_status": status,
        "eligible": bool(count >= 3 and fit and status == "SAFE"),
    }


def classify(recent_text, h, day, query):
    n = CONFIG["recent_posts"]
    rate = sum(bool(KEYWORDS.search(x)) for x in recent_text) / len(recent_text)
    sim = unit(h.vectors[-n:].mean(0)) @ query
    return gate(
        np.count_nonzero((h.days >= day - 28) & (h.days < day)),
        rate,
        sim,
        safety("\n".join(recent_text)),
    )
