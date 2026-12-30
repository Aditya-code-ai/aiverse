"""Seed-separated simulations. Never modify source histories."""

from typing import NamedTuple

import numpy as np

from .baselines import jump_score
from .detectors import History, detect, unit

VALIDATION = tuple(range(42, 92))
TEST = tuple(range(92, 112))
PLAN = tuple(range(112, 117))
TYPES = ("burst", "deletion", "drift")


class Draw(NamedTuple):
    seed: int
    ids: tuple
    planted: dict
    scores: np.ndarray
    jumps: np.ndarray


def burst(h, rng):
    days = h.days
    if len(days) < 2:
        return None
    starts = np.arange(days[0], max(days[0] + 1, days[-1] - 12))
    starts = starts[days.searchsorted(starts + 14) - days.searchsorted(starts) >= 2]
    if not len(starts):
        return None
    start = rng.choice(starts)
    views = h.views.copy()
    views[(days >= start) & (days < start + 14)] *= 5
    return h._replace(views=views)


def deletion(h, rng):
    d = h.days
    if len(d) < 2 or d[-1] == d[0]:
        return None
    width = (d[-1] - d[0]) / 3
    # Sample uniformly conditional on removing at least one observation.
    for _ in range(100):
        start = rng.uniform(d[0], d[-1] - width)
        keep = (d < start) | (d >= start + width)
        if not keep.all():
            return History(*(x[keep] for x in h))
    return None


class Simulator:
    def __init__(self, histories, calibration):
        self.calibration = calibration
        self.histories = histories
        self.keys = tuple(sorted(histories))
        self.original = {
            k: (detect(h, calibration), jump_score(h.views))
            for k, h in histories.items()
        }
        self.donors = [k for k in self.keys if len(histories[k].days) >= 5]
        self.centers = np.array(
            [unit(histories[k].vectors[-5:].mean(0)) for k in self.donors]
        )

    def drift(self, k, rng):
        h = self.histories[k]
        if len(h.days) < 5:
            return None
        # Select a different creator in the least similar decile.
        sim = self.centers @ unit(h.vectors.mean(0))
        pool = [self.donors[i] for i in np.argsort(sim) if self.donors[i] != k]
        if not pool:
            return None
        other = self.histories[pool[rng.integers(max(1, len(pool) // 10))]]
        return History(
            h.days.copy(),
            np.r_[h.views[:-5], other.views[-5:]],
            np.vstack((h.vectors[:-5], other.vectors[-5:])),
        )

    def draw(self, seed, eligible=None):
        rng = np.random.default_rng(seed)
        if eligible is None:
            ids = tuple(rng.choice(self.keys, 50, replace=False).tolist())
        else:
            ids = tuple(sorted(eligible))
        n = round(0.2 * len(ids))
        quotas = n * np.array([0.3, 0.3, 0.4])
        counts = quotas.astype(int)
        counts[np.argsort(counts - quotas, kind="stable")[: n - counts.sum()]] += 1
        altered = {}
        planted = {}
        for kind, count in zip(TYPES, counts):
            if not count:
                continue
            for i in rng.permutation(len(ids)):
                k = ids[i]
                if k in altered:
                    continue
                h = self.histories[k]
                if kind == "drift":
                    new = self.drift(k, rng)
                else:
                    new = (burst if kind == "burst" else deletion)(h, rng)
                if new is None:
                    continue
                planted[k] = kind
                altered[k] = (detect(new, self.calibration), jump_score(new.views))
                count -= 1
                if not count:
                    break
            if count:
                raise ValueError(f"insufficient histories for {kind}")
        z, jump = zip(*(altered.get(k, self.original[k]) for k in ids))
        return Draw(seed, ids, planted, np.array(z), np.array(jump))
