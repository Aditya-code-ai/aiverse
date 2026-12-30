"""Pure array detectors. Times are sorted integer publication days."""

from typing import NamedTuple

import numpy as np


class History(NamedTuple):
    days: np.ndarray
    views: np.ndarray
    vectors: np.ndarray


def histories(frame, vectors):
    for creator, g in frame.groupby("channel_id"):
        yield (
            creator,
            History(
                g.upload_date.to_numpy(dtype="datetime64[D]").astype(int),
                g.view_count.to_numpy(float),
                vectors[g.index],
            ),
        )


def mad(x):
    return np.median(np.abs(x - np.median(x)))


def windows(days):
    # Window membership changes only on entry and exit days.
    starts = np.unique(np.r_[days[0], days - 13, days + 1])
    starts = starts[(starts >= days[0]) & (starts <= days[-1] - 13)]
    a, b = days.searchsorted(starts), days.searchsorted(starts + 14)
    valid = (b - a >= 2) & (b - a < len(days))
    return a[valid], b[valid]


def burst_score(days, views):
    if len(days) < 3:
        return 0.0
    scale = max(0.25, mad(np.log1p(views)))
    a, b = windows(days)
    if not len(a):
        return 0.0
    # Map outside-window median ranks back into the full sorted array.
    # Each excluded value shifts the desired index by one if the count
    # of retained values below it is <= the desired rank.
    n = len(views)
    sizes = b - a
    offsets = sizes.cumsum() - sizes
    group = np.repeat(np.arange(len(a)), sizes)
    local = np.arange(len(group)) - offsets[group]
    indices = a[group] + local
    order = np.argsort(views)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(n)
    excluded = np.sort(group * n + ranks[indices]) % n
    retained_below = excluded - local

    def kth(k):
        shift = np.add.reduceat(retained_below <= k[group], offsets)
        return views[order[k + shift]]

    med = (kth((n - sizes - 1) // 2) + kth((n - sizes) // 2)) / 2
    minima = np.minimum.reduceat(views[indices], offsets)
    return np.log((minima + 1) / (med + 1)).max() / scale


def gap_features(days):
    g = np.diff(days)
    if len(g) < 2 or not g.sum():
        return np.zeros(3)
    m = g.max()
    return np.array(
        [
            m / g.sum(),
            np.log1p(m / (np.median(g) + 0.5)),
            m / (np.percentile(g, 90) + 0.5),
        ]
    )


def cadence(days):
    return str(int(min(4, np.median(np.diff(days)) // 1))) if len(days) > 1 else "0"


def calibrate_gaps(histories):
    """Estimate robust location and spread on pristine validation histories only."""
    groups = {"pooled": []}
    for h in histories.values():
        x = gap_features(h.days)
        groups.setdefault(cadence(h.days), []).append(x)
        groups["pooled"].append(x)
    result = {}
    for key, rows in groups.items():
        if key != "pooled" and len(rows) < 20:
            continue
        center = np.median(rows, axis=0)
        spread = np.median(abs(rows - center), axis=0)
        result[key] = [
            center.tolist(),
            np.maximum(spread, [0.025, 0.12, 0.15]).tolist(),
        ]
    return result


def deletion_score(days, calibration):
    center, scale = calibration.get(cadence(days), calibration["pooled"])
    return np.mean((gap_features(days) - center) / scale)


def unit(x):
    return x / max(np.linalg.norm(x), 1e-12)


def drift_score(vectors):
    if len(vectors) < 7:
        return 0.0
    x = vectors[:-5]
    past = x.sum(0)
    # Exclude self-similarity when estimating historical dispersion.
    centers = past - x
    hist = 1 - (x * centers).sum(1) / np.maximum(np.linalg.norm(centers, axis=1), 1e-12)
    return (1 - vectors[-5:].mean(0) @ unit(past) - np.median(hist)) / max(
        mad(hist), 0.04
    )


def detect(h, calibration):
    return np.array(
        [
            burst_score(h.days, h.views),
            deletion_score(h.days, calibration),
            drift_score(h.vectors),
        ]
    )
