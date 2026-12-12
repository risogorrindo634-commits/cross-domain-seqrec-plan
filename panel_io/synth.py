"""合成面板生成器（M1）。

造一个**完全合法**的小面板：`validate` 在它上面必须一条违规都不报。它有三个用处：

1. 校验器的正例。规则写错方向（把合法的判成违规）比漏判更难发现，所以每次测试都先
   跑一遍正例。
2. 校验器反例的底板。每条反例都是"拿正例改坏一处"，这样反例里只有一处不同，断言才
   指向得准。
3. M3 之后 `train` / `predict` 的 `selftest` 数据源，不必等真实数据。

它不是适配器。真实适配器要处理的回填列识别、簇中心拟合、阈值定标都不在这里；这里只
把 `meta.json` 里该有的登记项填齐，让校验器的每条分支都有东西可查。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from panel_io.meta import PanelMeta
from panel_io.tables import FrameSource, canonical_user_digest, write_panel


@dataclass(frozen=True)
class SynthConfig:
    """合成面板的形状。默认值刻意取小：测试要快，而且每条规则都要有东西可查。

    规模范围（01 §2）是对真实面板的要求，不是对这个生成器的要求：这里 40 个用户，
    下限是 10 万。要造一个落在规模范围里的面板，把 `n_users` 调上去就行。
    """

    n_users: int = 40
    n_periods: int = 12
    feature_start: int = 0
    n_numeric: int = 3
    n_enum: int = 1
    enum_n_values: int = 4
    n_hist: int = 1
    hist_window: int = 4
    hist_reveal_lag: int = 4
    n_static_numeric: int = 1
    n_static_enum: int = 1
    tasks: tuple[str, ...] = ("churn",)
    positive_rate: float = 0.25
    #: 标签里有多少是特征能解释的，0…1。默认 0.0：标签与特征独立，校验器用不着信号。
    #:
    #: M3 的 `selftest` 要的是另一件事。标签完全随机时验证 AUC 恒在 0.5 附近，于是
    #: "特征根本没接到预测头上"这种接线错误从指标上看不出来——跑通了，却什么都没验到。
    #: 调高这个值，标签就按 `c_000` 的用户均值单调倾斜，验证 AUC 应当明显高于 0.5。
    #: 它只改标签取值，面板仍然完全合法，`validate` 一条违规都不该报。
    label_signal: float = 0.0
    absent_rate: float = 0.2
    #: 历史标签列里有多少比例是"标签未知"（置空）。01 §6 要求未知与负例分开表示。
    hist_unknown_rate: float = 0.15
    test_share: float = 0.5
    dataset: str = "synth"
    anchor: str = "A00"
    period_unit: str = "week"
    contract_version: str = "0.4"
    #: 问题说明 3：桥数据集的 split 由适配器构造，不是数据方给的，要如实登记。
    split_source: str = "adapter"
    seed: int = 0


@dataclass
class SynthPanel:
    """一个合成面板。`meta_json` 和各张表都是可变的，测试照着改坏就是反例。"""

    meta_json: dict[str, Any]
    features: pd.DataFrame
    static: pd.DataFrame | None
    labels: pd.DataFrame | None
    eval_users: dict[str, pd.DataFrame] = field(default_factory=dict)

    def copy(self) -> "SynthPanel":
        return SynthPanel(
            meta_json=copy.deepcopy(self.meta_json),
            features=self.features.copy(deep=True),
            static=None if self.static is None else self.static.copy(deep=True),
            labels=None if self.labels is None else self.labels.copy(deep=True),
            eval_users={k: v.copy(deep=True) for k, v in self.eval_users.items()},
        )

    def source(self, *, eval_users_sha256: Mapping[str, str] | None = None) -> FrameSource:
        return FrameSource(
            self.features,
            static=self.static,
            labels=self.labels,
            eval_users=self.eval_users,
            eval_users_sha256=eval_users_sha256,
            name=f"<合成面板 {self.meta_json.get('dataset')}/{self.meta_json.get('anchor')}>",
        )

    def meta(self) -> PanelMeta:
        return PanelMeta.from_json(self.meta_json)

    def refresh_eval_users_digest(self) -> None:
        """按当前清单重算 meta 里的人数和 sha256。改过 labels 之后用它。"""
        for task in self.meta_json.get("tasks", []):
            name = task["name"]
            frame = self.eval_users.get(name)
            if frame is None:
                continue
            task["eval_users"]["n"] = int(len(frame))
            task["eval_users"]["sha256"] = canonical_user_digest(frame["user_id"])

    def write(self, anchor_dir: Path) -> Path:
        """按 01 §4 落到磁盘。要 pyarrow。"""
        return write_panel(
            anchor_dir,
            self.meta_json,
            self.source(),
            tasks=tuple(self.eval_users),
        )


def _feature_rank(features: pd.DataFrame, column: str, users: list[str]) -> np.ndarray:
    """每个用户在场周期上某一列的均值，换成 0…1 的分位。给 `label_signal` 用。

    只看 `present = 1` 的行：缺席期那一列按 01 §6 填 0，把它算进均值等于让"缺了几期"
    主导信号，而这里要的是一个干净的、单调的特征—标签关系。
    """
    present = features.loc[features["present"] == 1, ["user_id", column]]
    means = present.groupby(present["user_id"].astype(str))[column].mean()
    values = means.reindex(users).to_numpy(dtype="float64")
    values = np.nan_to_num(values, nan=float(np.nanmin(values)) if np.isfinite(values).any() else 0.0)
    order = np.argsort(np.argsort(values, kind="stable"), kind="stable")
    denom = max(len(users) - 1, 1)
    return order.astype(np.float64) / denom


def _user_ids(n: int) -> list[str]:
    width = max(3, len(str(n - 1)))
    return [f"u{i:0{width}d}" for i in range(n)]


def make_panel(cfg: SynthConfig | None = None) -> SynthPanel:
    """造一个合法面板。同一个 `seed` 得到同一个面板。"""
    cfg = cfg or SynthConfig()
    rng = np.random.default_rng(cfg.seed)
    users = _user_ids(cfg.n_users)
    feature_end = cfg.feature_start + cfg.n_periods - 1

    n_rows = cfg.n_users * cfg.n_periods
    user_col = np.repeat(np.array(users, dtype=object), cfg.n_periods)
    period_col = np.tile(np.arange(cfg.n_periods, dtype=np.int16), cfg.n_users)
    present = (rng.random(n_rows) >= cfg.absent_rate).astype(np.int8)
    # 第一个用户全程在场，最后一个用户至少缺一期：两条分支都要有数据可查。
    present[: cfg.n_periods] = 1
    present[-1] = 0

    frame: dict[str, Any] = {
        "user_id": pd.Series(user_col, dtype=object),
        "period": period_col,
        "present": present,
    }

    numeric_names = [f"c_{i:03d}" for i in range(cfg.n_numeric)]
    enum_names = [f"c_{cfg.n_numeric + i:03d}" for i in range(cfg.n_enum)]
    hist_names = [f"h_{i:03d}" for i in range(cfg.n_hist)]

    columns_json: list[dict[str, Any]] = []
    for i, name in enumerate(numeric_names):
        values = np.where(present == 1, rng.gamma(2.0, 1.5, n_rows), 0.0)
        if i == 1:  # 留一列可能为负的，signed_log1p 分支才有数据
            values = np.where(present == 1, rng.normal(0.0, 1.0, n_rows), 0.0)
        frame[name] = values.astype(np.float32)
        columns_json.append(
            {
                "name": name,
                "kind": "numeric",
                "transform": "signed_log1p" if i == 1 else "log1p",
                "group": "activity" if i == 0 else None,
            }
        )
    for name in enum_names:
        codes = rng.integers(0, cfg.enum_n_values, n_rows)
        values = np.where(present == 1, codes, cfg.enum_n_values)
        frame[name] = values.astype(np.float32)
        columns_json.append({"name": name, "kind": "enum", "n_values": cfg.enum_n_values})

    g = cfg.feature_start + period_col
    masked = (g + cfg.hist_reveal_lag) > feature_end
    for name in hist_names:
        raw = (rng.random(n_rows) < 0.3).astype(np.float64)
        unknown = rng.random(n_rows) < cfg.hist_unknown_rate
        values = np.where(unknown, np.nan, raw)
        values = np.where(masked, np.nan, values)  # 按可用期遮掉（01 §6）
        frame[name] = values.astype(np.float32)
        columns_json.append(
            {
                "name": name,
                "kind": "hist_label",
                "window": cfg.hist_window,
                "reveal_lag": cfg.hist_reveal_lag,
                "negatives": "explicit",
            }
        )

    features = pd.DataFrame(frame).sort_values(["user_id", "period"], kind="stable").reset_index(drop=True)

    static_json: list[dict[str, Any]] = []
    static_frame: dict[str, Any] = {"user_id": pd.Series(np.array(users, dtype=object), dtype=object)}
    for i in range(cfg.n_static_numeric):
        name = f"s_{i:03d}"
        static_frame[name] = rng.normal(0.0, 1.0, cfg.n_users).astype(np.float32)
        # 一列注册期（可用期 0），一列压 available_at = feature_end 的边界
        static_json.append(
            {
                "name": name,
                "kind": "numeric",
                "transform": "none",
                "available_at": cfg.feature_start if i == 0 else feature_end,
            }
        )
    for j in range(cfg.n_static_enum):
        name = f"s_{cfg.n_static_numeric + j:03d}"
        static_frame[name] = rng.integers(0, 3, cfg.n_users).astype(np.float32)
        static_json.append({"name": name, "kind": "enum", "n_values": 3, "available_at": cfg.feature_start})
    static = pd.DataFrame(static_frame) if static_json else None

    n_test = max(2, int(round(cfg.n_users * cfg.test_share)))
    split = np.array(["train"] * cfg.n_users, dtype=object)
    split[-n_test:] = "test"
    labels_frame: dict[str, Any] = {
        "user_id": pd.Series(np.array(users, dtype=object), dtype=object),
        "split": pd.Series(split, dtype=object),
    }
    # 标签信号的来源：每个用户在场周期上 c_000 的均值，换成 0…1 的分位。
    signal_rank = _feature_rank(features, numeric_names[0], users) if cfg.label_signal > 0 else None

    tasks_json: list[dict[str, Any]] = []
    eval_users: dict[str, pd.DataFrame] = {}
    for t, task in enumerate(cfg.tasks):
        draw = rng.random(cfg.n_users)
        if signal_rank is None:
            label = (draw < cfg.positive_rate).astype(np.int8)
        else:
            # 混进特征分位，再按正例率取分位做阈值：信号强弱都不改正例率
            s = float(min(max(cfg.label_signal, 0.0), 1.0))
            mixed = (1.0 - s) * draw + s * signal_rank
            cut = float(np.quantile(mixed, 1.0 - cfg.positive_rate))
            label = (mixed >= cut).astype(np.int8)
        # 两端各钉一个，保证 train 和 test 都同时有正例和负例（01 §10）
        label[0] = 1
        label[1] = 0
        label[-1] = 1
        label[-2] = 0
        # 一小部分人不在该任务人群内，空值（01 §8 规则 3）
        out_of_population = rng.random(cfg.n_users) < 0.1
        out_of_population[[0, 1, cfg.n_users - 1, cfg.n_users - 2]] = False
        values = pd.array(np.where(out_of_population, None, label), dtype="Int8")
        labels_frame[task] = values

        eligible = [
            u
            for u, sp, lab in zip(users, split, values)
            if sp == "test" and lab is not pd.NA and not pd.isna(lab)
        ]
        listed = pd.DataFrame({"user_id": pd.Series(np.array(eligible, dtype=object), dtype=object)})
        eval_users[task] = listed
        label_start = feature_end + 1 + 4 * t
        tasks_json.append(
            {
                "name": task,
                "label_start": label_start,
                "label_end": label_start + 3,
                "available_at": label_start + 3,
                "n_population": int(sum(1 for v in values if not pd.isna(v))),
                "positive_rate": float(np.nanmean(np.array(values, dtype="float64"))),
                "eval_users": {
                    "file": f"eval_users/{task}.parquet",
                    "source": "all_test_labeled",
                    "n": len(eligible),
                    "excluded": 0,
                    "excluded_positives": 0,
                    "sha256": canonical_user_digest(eligible),
                },
            }
        )
    labels = pd.DataFrame(labels_frame) if tasks_json else None

    meta_json: dict[str, Any] = {
        "contract_version": cfg.contract_version,
        "dataset": cfg.dataset,
        "anchor": cfg.anchor,
        "period_unit": cfg.period_unit,
        "n_periods": cfg.n_periods,
        "feature_start": cfg.feature_start,
        "feature_end": feature_end,
        "columns": columns_json,
        "static": static_json,
        # 01 §3.1：有一列"月底发布、回填到各周"的合成金丝雀列，按替换处理。
        # 识别和遮掉的验收在适配器那边（M7），这里只登记。
        "backfilled": [{"source_index": 7, "action": "replaced"}],
        "tasks": tasks_json,
        "split_source": cfg.split_source,
        # 问题说明 6：适配器侧的拟合产物只在最早训练锚点的特征窗口内做一次。
        "fitted": [
            {"name": "content_kmeans", "max_period": feature_end},
            {"name": "label_thresholds", "max_period": feature_end},
        ],
    }
    return SynthPanel(meta_json=meta_json, features=features, static=static, labels=labels, eval_users=eval_users)
