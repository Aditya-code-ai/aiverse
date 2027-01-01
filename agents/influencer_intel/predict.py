"""Inference with frozen trees. Plan features never access a target title."""

import gzip
import json
from pathlib import Path
from typing import Literal

import lightgbm as lgb
import numpy as np
from catboost import CatBoostRegressor, Pool
from pydantic import BaseModel, ConfigDict, Field
from sklearn.decomposition import TruncatedSVD

from .calibrate import bounds
from .features import PLAN, POST, PUBLISH, guard
from .splits import DATES


class Forecast(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    creator_id: str
    plan_date: str
    usual_views: float
    y_hat_log: float
    q10_log: float
    q90_log: float
    expected_views: float = Field(ge=0)
    lower_80_views: float = Field(ge=0)
    upper_80_views: float = Field(ge=0)
    p_publish: float = Field(ge=0, le=1)
    interval_width_log: float = Field(ge=0)
    top_drivers: list[str]
    model_version: Literal["ii_youniverse_v1.0_frozen"] = "ii_youniverse_v1.0_frozen"


def inverse(y, u):
    return np.maximum(0.0, np.exp(y) * (u + 1) - 1)


def bind_frozen(h, emb, root):
    with np.load(Path(root) / "svd.npz", allow_pickle=False) as data:
        svd = TruncatedSVD(16)
        svd.components_ = data["components"]
        svd.n_features_in_ = svd.components_.shape[1]
        h.bind(emb, data["brief"], svd)


def tree(root, name):
    return lgb.Booster(
        model_str=gzip.decompress((Path(root) / f"{name}.txt.gz").read_bytes()).decode()
    )


def run_tree(model, x, **kwargs):
    guard(x, model.feature_name())
    return model.predict(x, num_threads=4, **kwargs)


def drivers(x, contrib):
    result = []
    for values, effect in zip(x.to_numpy(), contrib, strict=True):
        row = []
        for j in np.argsort(-abs(effect))[:2]:
            key = x.columns[j]
            val = values[j]
            if key in ("ratio_med3_med10", "ratio_med5_med10"):
                label = f"{key[9]}-post momentum {val - 1:+.1%} vs 10-post median"
            elif key == "cos_sim_to_brief":
                label = f"Brief alignment (cosine={val:.3f})"
            else:
                label = f"{key.replace('_', ' ')} = {val:.4g}"
            row.append(f"{label} ({effect[j]:+.4f} log views)")
        result.append(row)
    return result


class Predictor:
    def __init__(self, root, mode):
        self.mode = mode
        self.cols = {"plan": PLAN, "post": POST}[mode]
        self.config = json.loads((Path(root) / "calibration.json").read_text())[mode]
        self.point, self.low, self.high = [
            tree(root, f"{mode}_{k}") for k in ("point", "q10", "q90")
        ]
        self.publish = tree(root, "publish")
        self.cat = CatBoostRegressor().load_model(str(Path(root) / f"{mode}.cbm"))

    def predict(self, h, rows, explain=False):
        x, u = h.build(rows, self.mode)
        guard(x, self.cols)
        w = self.config["lightgbm_weight"]
        p = w * run_tree(self.point, x) + (1 - w) * self.cat.predict(
            guard(x, self.cat.feature_names_), thread_count=4
        )
        lo, hi = bounds(
            run_tree(self.low, x), run_tree(self.high, x), self.config["Q_hat"]
        )
        prob = run_tree(self.publish, guard(h.cadence(*rows), PUBLISH))
        why = None
        if explain:
            a = run_tree(self.point, x, pred_contrib=True)[:, :-1]
            b = self.cat.get_feature_importance(
                Pool(x), type="ShapValues", thread_count=4
            )[:, :-1]
            why = drivers(x, w * a + (1 - w) * b)
        return u, p, lo, hi, prob, why

    def records(self, h, date=None):
        if self.mode == "plan":
            if date not in DATES:
                raise ValueError("Not a frozen plan date")
            rows = h.plans(date)
        else:
            rows = h.posts("test")
        u, p, lo, hi, prob, why = self.predict(h, rows, True)
        ids = h.df["channel_id"].gather(rows[0]).to_list()
        ev, lv, hv = [inverse(y, u) for y in (p, lo, hi)]
        for i, c in enumerate(ids):
            yield Forecast(
                creator_id=c,
                plan_date=str(rows[1][i].astype("datetime64[D]")),
                usual_views=u[i],
                y_hat_log=p[i],
                q10_log=lo[i],
                q90_log=hi[i],
                expected_views=ev[i],
                lower_80_views=lv[i],
                upper_80_views=hv[i],
                p_publish=prob[i],
                interval_width_log=hi[i] - lo[i],
                top_drivers=why[i],
            )


def export(h, root):
    predictor = Predictor(root, "plan")
    for date in DATES:
        records = list(predictor.records(h, date))
        if len({r.creator_id for r in records}) != 1256:
            raise ValueError("Incomplete plan")
        with (Path(root) / f"plan_{date}.jsonl").open("w") as out:
            for record in records:
                print(record.model_dump_json(), file=out)
