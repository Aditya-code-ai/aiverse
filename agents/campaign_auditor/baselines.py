import numpy as np


def jump_score(views):
    """Each post has its own ten strictly prior observations in sequence."""
    if len(views) < 12:
        return 0.0
    usual = np.median(np.lib.stride_tricks.sliding_window_view(views, 10)[:-1], axis=1)
    values = views[10:]
    ratios = np.divide(
        values, usual, out=np.where(values > 0, np.inf, 0.0), where=usual != 0
    )
    return np.minimum(ratios[:-1], ratios[1:]).max()
