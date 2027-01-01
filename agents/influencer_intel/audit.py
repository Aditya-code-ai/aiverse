"""Independent history check against per-creator slices of the frozen export."""

import numpy as np

from .data_loader import check
from .splits import DATES, WINDOWS


def audit(h):
    out = {}
    for split, (_, _, raw) in WINDOWS.items():
        idx, t, end = h.posts(split)
        if split != "test":
            check(not h.held[idx].any(), "holdout exposure")
        check(
            len(idx) == {"train": 438654, "tune": 45533, "test": 47333}[split],
            "scored count",
        )
        check(np.all(h.group[end - 10] == h.group[idx]), "wrong history owner")
        check(
            np.all(h.dates[end - 1] <= t - np.timedelta64(7, "D")), "immature history"
        )
        check(np.all(h.dates[end] > t - np.timedelta64(7, "D")), "skipped mature post")
        out[split] = {
            "raw": raw,
            "eligible": len(idx),
            "eligible_unseen": int(h.held[idx].sum()),
        }
    for date in DATES:
        idx, t, end = h.plans(date)
        check(len(idx) == 1256, "missing creator")
        for i, a, b in zip(end, h.first, np.r_[h.first[1:], len(h.day)], strict=True):
            allowed = np.flatnonzero(h.dates[a:b] <= np.datetime64(date) - 7) + a
            check(
                np.array_equal(allowed[-10:], np.arange(i - 10, i)),
                "plan history mismatch",
            )
        out[date] = len(idx)
    return out
