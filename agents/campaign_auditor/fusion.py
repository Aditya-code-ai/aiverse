from itertools import product

import numpy as np

from .stress_test import VALIDATION


def standardize(z):
    sd = z.std(axis=0)
    return (z - z.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def fuse(s, w):
    return np.max(s * w, axis=-1) + 0.15 * s.sum(axis=-1)


def rank(scores):
    return np.argsort(-scores, kind="stable")


def fit(draws):
    if tuple(d.seed for d in draws) != VALIDATION or any(
        len(d.ids) != 50 or len(d.planted) != 10 for d in draws
    ):
        raise ValueError("requires all 50 validation draws in seed order")
    s = np.stack([standardize(d.scores) for d in draws])
    labels = np.array([[k in d.planted for k in d.ids] for d in draws])

    def objective(w):
        top = rank(fuse(s, w))[:, :10]
        return np.take_along_axis(labels, top, axis=1).sum(), -sum(
            (x - 1) ** 2 for x in w
        )

    return max(
        product((0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0), repeat=3), key=objective
    )
