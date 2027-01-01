"""Load only the frozen YouNiverse export. Never pass channel metadata to models."""

import hashlib
import json
from pathlib import Path

import polars as pl

from .splits import DATES, SEED, WINDOWS

HOLDOUT = "fe74398c51dc44e9ee835a683748befbbe4f966a3e0973a3f5945daead320664"
COLS = [
    "video_id",
    "channel_id",
    "upload_date",
    "title",
    "view_count",
    "split",
    "is_unseen_creator",
]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(data, repo=None, cache=None):
    def locate(*names):
        for name in names:
            try:
                return locate_local(data, name)
            except FileNotFoundError:
                continue
        if repo:
            from huggingface_hub import hf_hub_download, list_repo_files

            files = list_repo_files(repo, repo_type="dataset")
            for name in names:
                if name in files:
                    return Path(hf_hub_download(repo, name, repo_type="dataset"))
        raise FileNotFoundError(names)

    def read(name):
        return json.loads(locate(name + ".json").read_text())

    stats = read("data_note_stats")
    u = read("unseen_creators")
    ids = sorted(u["channel_ids"])
    check(
        len(set(ids)) == len(ids) == u["count"] == 126
        and u["seed"] == SEED
        and hashlib.sha256("\n".join(ids).encode()).hexdigest() == HOLDOUT,
        "wrong holdout",
    )
    topics = read("topics_50")
    check(
        len(set(topics["topics"]))
        == topics["count"]
        == stats["verified_topics_count"]
        == 62,
        "topics",
    )
    check(
        tuple(stats["test_dates"]) == DATES
        and stats["random_seed"] == SEED
        and stats["metric"] == "view_count"
        and stats["zenodo_doi"] == "10.5281/zenodo.4650046"
        and stats["window"]
        == {"start": WINDOWS["train"][0], "end": WINDOWS["test"][1]},
        "metadata",
    )
    parts = []
    for n in (1, 2):
        name = f"videos_part_{n}.parquet"
        try:
            p = locate_local(data, name)
            part = pl.read_parquet(p, columns=COLS)
        except FileNotFoundError:
            if not repo:
                raise
            from datasets import load_dataset

            ds = load_dataset(repo, data_files={"part": name}, split="part")
            part = pl.from_arrow(ds.select_columns(COLS).data.table)
        part = part.with_columns(pl.col("split").replace("tuning", "tune"))
        check(set(part["split"]) == set(WINDOWS), "part splits")
        parts.append(part)
    df = (
        pl.concat(parts, how="vertical_relaxed")
        .rename({"upload_date": "published_at"})
        .sort("channel_id", "published_at", "video_id")
    )
    check(
        df.height == stats["final_videos"] == df["video_id"].n_unique() == 600072,
        "video count or duplicate",
    )
    check(
        not any(df.null_count().row(0)) and df["view_count"].min() >= 0, "invalid data"
    )
    meta = locate("channels_final.parquet", "rate_card.parquet")
    key = "channel" if "channel" in pl.read_parquet_schema(meta) else "channel_id"
    channels = pl.read_parquet(meta, columns=[key])[key]
    check(
        len(channels) == stats["final_creators"] == 1256
        and set(channels) == set(df["channel_id"]),
        "creator mismatch",
    )
    check(
        set(ids) <= set(channels)
        and stats["unseen_creators"] == 126
        and (df["channel_id"].is_in(ids) == df["is_unseen_creator"]).all(),
        "unseen flag",
    )
    for s, (lo, hi, count) in WINDOWS.items():
        fold = df.filter(pl.col("split") == s)
        d = fold["published_at"].dt.date()
        source = "tuning" if s == "tune" else s
        check(
            stats["splits"].get(source) == f"{lo} to {hi}"
            and fold["is_unseen_creator"].sum()
            == {"train": 47011, "tune": 3933, "test": 3640}[s],
            "split metadata or holdout count",
        )
        check(
            len(d) == count == stats["split_counts"].get(source)
            and str(d.min()) == lo
            and str(d.max()) == hi,
            s,
        )
    if cache:
        Path(cache).mkdir(parents=True, exist_ok=True)
        df.write_parquet(Path(cache) / "videos.parquet")
    return df


def locate_local(data, name):
    p = Path(data) / name
    for f in [p, p.with_stem(p.stem + "(1)")]:
        if f.is_file():
            return f
    raise FileNotFoundError(name)


def partition(df, split):
    mask = df["split"] == split
    if split != "test":
        mask = mask & ~df["is_unseen_creator"]
    return mask.to_numpy()
