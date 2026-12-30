"""Locked inputs. Only projected columns can reach campaign code."""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DATES = tuple("2019-" + d for d in ("08-06", "08-13", "08-20", "08-27", "09-03"))
BOUNDS = {
    "train": ("2017-10-01", "2019-06-10", 503273),
    "tuning": ("2019-06-11", "2019-08-05", 49466),
    "test": ("2019-08-06", "2019-09-30", 47333),
}
FIELDS = [
    "video_id",
    "channel_id",
    "upload_date",
    "title",
    "description",
    "view_count",
    "split",
    "is_unseen_creator",
]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def integrity(v, ids, held, bounds=BOUNDS):
    require(
        v.video_id.is_unique and not v.drop(columns=["description"]).isna().any().any(),
        "missing or duplicate records",
    )
    require(set(v.channel_id) == set(ids) and held <= set(ids), "creator mismatch")
    require(
        v.channel_id.isin(held).equals(v.is_unseen_creator), "holdout marker mismatch"
    )
    require((v.view_count >= 0).all(), "negative views")
    require(set(v.split) == set(bounds), "unknown split")
    for label, (lo, hi, n) in bounds.items():
        dates = v.loc[v.split == label, "upload_date"]
        require(
            len(dates) == n and dates.between(lo, hi).all(),
            f"invalid {label} boundary or count",
        )


@dataclass
class Data:
    videos: pd.DataFrame
    ids: tuple
    held: frozenset
    topics: list
    stats: dict

    def benchmark(self, phase):
        require(phase in ("validation", "test"), "invalid phase")
        v = self.videos
        if phase == "validation":
            return v.loc[
                (v.split == "tuning")
                & ~v.channel_id.isin(self.held)
                & ~v.is_unseen_creator
            ]
        return v.loc[v.split == "test"]

    def prior(self, date):
        require(date in DATES, "unknown plan date")
        return self.videos.loc[self.videos.upload_date < pd.Timestamp(date)]


def load(root="data", hf_repo=None):
    def path(name):
        if hf_repo:
            from huggingface_hub import hf_hub_download

            return Path(hf_hub_download(hf_repo, name, repo_type="dataset"))
        return Path(root) / name

    def read(name):
        return json.loads(path(name + ".json").read_text())

    stats = read("data_note_stats")
    unseen = read("unseen_creators")
    topics = read("topics_50")
    held = frozenset(unseen["channel_ids"])
    ids = tuple(
        sorted(
            pd.read_parquet(path("channels_final.parquet"), columns=["channel"]).channel
        )
    )
    require(
        len(ids) == len(set(ids)) == stats["final_creators"] == 1256
        and len(held)
        == len(unseen["channel_ids"])
        == unseen["count"]
        == stats["unseen_creators"]
        == 126,
        "creator counts",
    )
    require(
        stats["random_seed"] == unseen["seed"] == 42
        and tuple(stats["test_dates"]) == DATES
        and stats["metric"] == "view_count"
        and stats["zenodo_doi"] == "10.5281/zenodo.4650046",
        "invalid manifest",
    )
    require(
        stats["split_counts"] == {k: v[2] for k, v in BOUNDS.items()}
        and stats["final_videos"] == 600072
        and stats["splits"] == {k: f"{lo} to {hi}" for k, (lo, hi, _) in BOUNDS.items()}
        and stats["window"] == {"start": "2017-10-01", "end": "2019-09-30"},
        "split manifest",
    )
    require(
        topics["count"] == len(topics["topics"]) == stats["verified_topics_count"],
        "topic count",
    )
    v = pd.concat(
        [
            pd.read_parquet(path(f"videos_part_{i}.parquet"), columns=FIELDS)
            for i in (1, 2)
        ],
        ignore_index=True,
    )
    integrity(v, ids, held)
    v["description"] = v.description.fillna("")
    v = v.sort_values(["channel_id", "upload_date", "video_id"], ignore_index=True)
    return Data(v, ids, held, topics["topics"], stats)
