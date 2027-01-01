"""Split conformal calibration on the disjoint seen tuning partition."""

import math

import numpy as np


def calibrate(y, low, high):
    lo, hi = np.minimum(low, high), np.maximum(low, high)
    score = np.maximum(lo - y, y - hi)
    k = math.ceil(0.80 * (len(score) + 1))
    if k > len(score) or not np.isfinite(score).all():
        raise ValueError("Invalid calibration set")
    return float(np.partition(score, k - 1)[k - 1])


def bounds(low, high, q_hat):
    lo = np.minimum(low, high) - q_hat
    hi = np.maximum(low, high) + q_hat
    middle = (lo + hi) / 2
    return np.minimum(lo, middle), np.maximum(hi, middle)
