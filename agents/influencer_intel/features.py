"""All historical indices are exclusive upper bounds in creator-sorted data."""

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

from .data_loader import partition
from .splits import SEED, WINDOWS

BANNED = {
    "subscriber_count",
    "subscribers_cc",
    "subscriber_rank_sb",
    "price_inr",
    "price_band",
}
TEMP = [
    "dow_sin",
    "dow_cos",
    "hour_sin",
    "hour_cos",
    "is_weekend",
    "month_sin",
    "month_cos",
]
MOMENTUM = [
    "ratio_med3_med10",
    "ratio_med5_med10",
    "mean_med10_log_diff",
    "rolling_mad_10",
    "rolling_iqr_10",
    "rolling_std_10",
    "trend_slope_10",
    "momentum_streak",
    "min_ratio_10",
    "max_ratio_10",
    "log_usual_views",
    "days_since_last_post",
    "posts_last_7d",
    "posts_last_28d",
    "posts_last_56d",
    "median_interpost_gap_10",
    "gap_ratio",
]
SVD = [f"title_svd_{i}" for i in range(16)]
WORDS = ["review", "unboxing", "vs", "budget", "headset", "setup"]
CONTENT = (
    SVD
    + [
        "cos_sim_to_creator_10",
        "cos_sim_to_creator_3",
        "title_length",
        "uppercase_ratio",
        "punctuation_count",
    ]
    + WORDS
)
PLAN = MOMENTUM + TEMP + ["cos_sim_to_brief"]
POST = PLAN + CONTENT
COLD = SVD + TEMP + ["log_median_3", "mad_3", "trend_3", "median_gap_3"]
PUBLISH = ["posts_last_28d", "cadence_consistency"]


def guard(frame, columns):
    if BANNED.intersection(frame.columns) or list(frame.columns) != columns:
        raise AssertionError("Quarantined field or unexpected model schema")
    if not np.isfinite(frame.to_numpy()).all():
        raise AssertionError("Non-finite features")
    return frame


def fit_svd(df, emb):
    return TruncatedSVD(16, random_state=SEED).fit(emb[partition(df, "train")])


def temporal(dates):
    t = pd.DatetimeIndex(dates)
    x = {}
    for key, values, period in [
        ("dow", t.dayofweek, 7),
        ("hour", t.hour, 24),
        ("month", t.month, 12),
    ]:
        r = values * (2 * np.pi / period)
        x[key + "_sin"] = np.sin(r)
        x[key + "_cos"] = np.cos(r)
    x["is_weekend"] = t.dayofweek >= 5
    return x


def cosine(a, b):
    return np.einsum("ij,ij->i", a, b) / np.maximum(np.linalg.norm(b, axis=1), 1e-12)


def days(a):
    return np.asarray(a, dtype="datetime64[D]").astype(np.int64)


class History:
    """Frozen export is midnight-resolution. Offsets separate creators by 10,000 days."""

    def __init__(self, df):
        self.df = df
        self.dates = df["published_at"].to_numpy()
        self.day = days(self.dates)
        self.views = df["view_count"].to_numpy().astype(float)
        self.first = np.flatnonzero(df["channel_id"].is_first_distinct().to_numpy())
        self.group = np.cumsum(df["channel_id"].is_first_distinct().to_numpy()) - 1
        self.keys = self.group * 10000 + self.day
        if np.any(np.diff(self.keys) < 0) or np.any(
            self.dates != self.dates.astype("datetime64[D]")
        ):
            raise ValueError("Expected sorted day-level data")
        self.held = df["is_unseen_creator"].to_numpy()

    def bind(self, emb, brief, svd):
        self.emb = emb
        self.brief = brief
        self.projected = svd.transform(emb)

    def at(self, idx, t, k=10):
        cutoff = self.group[idx] * 10000 + days(t) - 7
        end = np.searchsorted(self.keys, cutoff, side="right")
        valid = end - self.first[self.group[idx]] >= k
        return idx[valid], t[valid], end[valid]

    def posts(self, split, k=10):
        idx = np.flatnonzero(partition(self.df, split))
        if k == 3:
            if split == "test":
                idx = idx[self.held[idx]]
        elif k != 10:
            raise ValueError(k)
        return self.at(idx, self.dates[idx], k)

    def plans(self, date):
        return self.at(self.first, np.full(len(self.first), np.datetime64(date)))

    def windows(self, idx, t, end, n):
        return end - np.searchsorted(
            self.keys, self.group[idx] * 10000 + days(t) - 7 - n, side="right"
        )

    def cadence(self, idx, t, end):
        gaps = np.diff(self.day[end[:, None] + np.arange(-10, 0)], axis=1)
        x = {
            "posts_last_28d": self.windows(idx, t, end, 28),
            "cadence_consistency": 1
            / (1 + gaps.std(1) / np.maximum(gaps.mean(1), 1e-9)),
        }
        return guard(pd.DataFrame(x), PUBLISH)

    def publish_training(self):
        start, stop, _ = WINDOWS["train"]
        # Weekly anchors, including the full [t,t+28) label inside training.
        dates = np.arange(np.datetime64(start), np.datetime64(stop) - 26, 7)
        seen = self.first[~self.held[self.first]]
        idx, t, end = self.at(np.repeat(seen, len(dates)), np.tile(dates, len(seen)))
        a = self.group[idx] * 10000 + days(t)
        labels = np.searchsorted(self.keys, a + 28) > np.searchsorted(self.keys, a)
        return self.cadence(idx, t, end), labels

    def build(self, rows, mode):
        idx, t, end = rows
        k = 3 if mode == "cold" else 10
        hist = end[:, None] + np.arange(-k, 0)
        v = self.views[hist]
        u = np.median(v, 1)
        gaps = np.diff(self.day[hist], axis=1)
        x = temporal(t)
        if mode in ("post", "cold"):
            x.update(zip(SVD, self.projected[idx].T))
        mad = np.median(abs(v - u[:, None]), axis=1)
        gap = np.median(gaps, axis=1)
        trend = (
            v @ (np.arange(k) - (k - 1) / 2) / np.sum((np.arange(k) - (k - 1) / 2) ** 2)
        )
        if mode == "cold":
            x.update(
                log_median_3=np.log1p(u), mad_3=mad, trend_3=trend, median_gap_3=gap
            )
            return guard(pd.DataFrame(x, columns=COLD, dtype="float32"), COLD), u
        age = days(t) - self.day[end - 1]
        denom = np.maximum(u, 1)
        x.update(
            ratio_med3_med10=np.median(v[:, -3:], 1) / denom,
            ratio_med5_med10=np.median(v[:, -5:], 1) / denom,
            mean_med10_log_diff=np.log1p(v.mean(1)) - np.log1p(u),
            rolling_mad_10=mad,
            rolling_iqr_10=np.subtract(*np.percentile(v, [75, 25], axis=1)),
            rolling_std_10=v.std(1),
            trend_slope_10=trend,
            momentum_streak=(v[:, -5:] > u[:, None]).sum(1),
            min_ratio_10=v.min(1) / denom,
            max_ratio_10=v.max(1) / denom,
            log_usual_views=np.log1p(u),
            days_since_last_post=age,
            median_interpost_gap_10=gap,
            gap_ratio=age / np.maximum(gap, 1),
        )
        for n in (7, 28, 56):
            x[f"posts_last_{n}d"] = self.windows(idx, t, end, n)
        x["cos_sim_to_brief"] = np.empty(len(idx))
        if mode == "post":
            title = self.df["title"].gather(idx).str
            x.update(
                title_length=title.len_chars().to_numpy(),
                uppercase_ratio=title.count_matches(r"\p{Lu}").to_numpy()
                / np.maximum(title.len_chars().to_numpy(), 1),
                punctuation_count=title.count_matches(r"\p{P}").to_numpy(),
            )
            for w in WORDS:
                x[w] = title.contains(r"(?i)\b" + w + r"\b").to_numpy()
            for n in (3, 10):
                x[f"cos_sim_to_creator_{n}"] = np.empty(len(idx))
        elif mode != "plan":
            raise ValueError(mode)
        for i in range(0, len(idx), 2048):
            s = slice(i, i + 2048)
            past = self.emb[hist[s]]
            avg = past.mean(1)
            if mode == "post":
                target = self.emb[idx[s]]
                x["cos_sim_to_creator_10"][s] = cosine(target, avg)
                x["cos_sim_to_creator_3"][s] = cosine(target, past[:, -3:].mean(1))
                x["cos_sim_to_brief"][s] = target @ self.brief
            else:
                x["cos_sim_to_brief"][s] = cosine(
                    np.broadcast_to(self.brief, avg.shape), avg
                )
        cols = POST if mode == "post" else PLAN
        return guard(pd.DataFrame(x, columns=cols, dtype="float32"), cols), u


def target(views, usual):
    return np.log((views + 1) / (usual + 1))
