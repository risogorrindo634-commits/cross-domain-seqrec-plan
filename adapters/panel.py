"""中间表 → 一个锚点的面板目录（01 §4），写完就校验、再经 `UsageLedger` 读回。

这一步做的事：

1. 按锚点读特征窗口 `feature_start…feature_end` 和标签窗口 `label_start…label_end`，两次
   读取都在 `WeeklyStore` 上登记；读完立刻断言「特征没越过 `feature_end`、标签只读了标签
   窗口」，再把登记落进 `adapter_reads.json`。
2. 人群：特征窗口里至少有一周在场的用户。每人正好 P 行，缺席周 `present = 0`，数值列填 0、
   枚举列填 `n_values`（01 §6）。
3. 列名换成不透明编号 `c_000…`，对照表留在适配器代码里（方案「面板构造」）。计数和时长列
   按 meta 里声明的 `transform` 做 log1p（01 §5）。
4. 三个任务按方案的定义和**方案给的默认阈值**出标签。阈值反过来按目标正例率定标是 M5 的事，
   这里不定标、不拟合，所以 meta 的 `fitted` 为空；用了哪套阈值写在 `adapter_provenance.json`。
5. split 用 `adapters.split`，应评用户按 `all_test_labeled` 一次算好写进 meta（01 §8）。
6. 先写到同目录下的临时目录，`validate` 全过才改名成正式目录；不过就删掉临时目录、报错退出，
   不留一个半成品面板让人误用。

不在这一步里的：内容簇占比列和枚举（M5/M7）、金丝雀回填列（M7）、历史标签列和三列合成
静态列（方案里有，随 M5 的适配器补）。所以 `backfilled` 现在是空列表——01 §10 要求的是
「已填写」，空列表合法。
"""

from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from adapters.anchors import AnchorSpec
from adapters.split import SPLIT_SALT, TEST_SHARE, assign
from adapters.weekly import WeeklyError, WeeklyStore
from panel_io.meta import EVAL_USERS_DIR, FEATURES_DIR, LABELS_FILE, META_FILE
from panel_io.tables import canonical_user_digest

#: 契约版本：照 contracts/01 文件头。
CONTRACT_VERSION = "0.4"
READS_FILE = "adapter_reads.json"
PROVENANCE_FILE = "adapter_provenance.json"
#: 每个特征分片放多少用户。10 万用户 × 12 周 × 90 列约 0.4 GB，分 5 片。
SHARD_USERS = 20_000


@dataclass(frozen=True)
class TaskRule:
    """方案「任务与标签设计」表里一个数据集的一套口径。阈值是方案的默认值，M5 定标。"""

    active: tuple[str, ...]  # Listen+ 的列（VK：完成率 ≥ 0.5）
    feedback: tuple[str, ...]  # 正反馈列（like_onset 用）
    drop_ratio: float = 0.5
    drop_min_active: int = 20
    window: int = 4


TASK_RULES: dict[str, TaskRule] = {
    "yambda": TaskRule(active=("n_listen_plus",), feedback=("n_like",)),
    "vk_lsvd": TaskRule(active=("n_complete_half",), feedback=("n_like", "n_share", "n_bookmark")),
}

TASKS = ("churn_4w", "drop_50", "like_onset")


class PanelBuildError(RuntimeError):
    """面板没生成出来：截止期断言没过、校验没过，或者读回失败。"""


def _sum_cols(frame: pd.DataFrame, cols: tuple[str, ...]) -> pd.Series:
    return frame[list(cols)].sum(axis=1)


def _per_user(frame: pd.DataFrame, values: pd.Series, users: np.ndarray, weeks: range | None = None) -> np.ndarray:
    """按用户求和；`weeks` 给了就只算这些周。没有行的用户是 0。"""
    if weeks is not None:
        keep = frame["week"].between(weeks.start, weeks.stop - 1)
        frame, values = frame[keep], values[keep]
    s = values.groupby(frame["user_id"]).sum()
    return s.reindex(users, fill_value=0.0).to_numpy(dtype=np.float64)


def assert_reads(store: WeeklyStore, spec: AnchorSpec) -> None:
    """截止期断言：特征类读取不越过 `feature_end`，标签读取只落在标签窗口里（01 §9）。"""
    for r in store.reads:
        if r.purpose in ("features", "population"):
            if r.first_week < spec.feature_start or r.last_week > spec.feature_end:
                raise PanelBuildError(
                    f"01 §9：{r.purpose} 读了周 {r.first_week}…{r.last_week}，越出特征窗口"
                    f" {spec.feature_start}…{spec.feature_end}（{r.why}）"
                )
        elif r.purpose == "labels":
            if r.first_week < spec.label_start or r.last_week > spec.label_end:
                raise PanelBuildError(
                    f"01 §9：标签读了周 {r.first_week}…{r.last_week}，不在标签窗口"
                    f" {spec.label_start}…{spec.label_end}（{r.why}）"
                )
        else:
            raise PanelBuildError(f"未登记用途的读取：{r.purpose}")


def build_tables(store: WeeklyStore, spec: AnchorSpec) -> dict[str, Any]:
    """读中间表、算出面板的四张表和 meta。不碰磁盘上的面板目录。"""
    if spec.dataset != store.dataset:
        raise PanelBuildError(f"锚点 {spec.name} 属于 {spec.dataset}，中间表是 {store.dataset}")
    if spec.label_end >= store.n_weeks:
        raise PanelBuildError(
            f"{spec.dataset} 的中间表只有周 0…{store.n_weeks - 1}，锚点 {spec.name} 的标签要用到周 {spec.label_end}；"
            "按方案要整体重排锚点表，不截断"
        )
    rule = TASK_RULES[spec.dataset]
    cols = store.columns
    feats = store.read(
        spec.feature_start, spec.feature_end, purpose="features", why=f"{spec.name} 特征窗口"
    )
    label_cols = tuple(dict.fromkeys(rule.active + rule.feedback))
    labs = store.read(
        spec.label_start, spec.label_end, purpose="labels", columns=label_cols, why=f"{spec.name} 标签窗口"
    )
    assert_reads(store, spec)

    users = np.array(sorted(feats["user_id"].astype(str).unique()), dtype=object)
    if not len(users):
        raise PanelBuildError(f"{spec.name} 的特征窗口里一个在场用户都没有")
    P = spec.n_periods
    U = len(users)
    u_idx = np.searchsorted(users, feats["user_id"].astype(str).to_numpy())
    p_idx = feats["week"].to_numpy(dtype=np.int64) - spec.feature_start
    row = u_idx * P + p_idx

    data: dict[str, Any] = {
        "user_id": pd.Series(np.repeat(users, P), dtype=object),
        "period": np.tile(np.arange(P, dtype=np.int16), U),
    }
    present = np.zeros(U * P, dtype=np.int8)
    present[row] = 1
    data["present"] = present
    meta_cols: list[dict[str, Any]] = []
    mapping: list[dict[str, str]] = []
    for i, c in enumerate(cols):
        name = f"c_{i:03d}"
        raw = feats[c.name].to_numpy(dtype=np.float64)
        if c.kind == "enum":
            arr = np.full(U * P, float(c.n_values), dtype=np.float32)
            arr[row] = raw.astype(np.float32)
            meta_cols.append({"name": name, "kind": "enum", "n_values": int(c.n_values), "group": c.group})
        else:
            if c.transform == "log1p":
                if (raw < 0).any():
                    raise PanelBuildError(f"{c.name} 有负值，不能声明 log1p")
                raw = np.log1p(raw)
            arr = np.zeros(U * P, dtype=np.float32)
            arr[row] = raw.astype(np.float32)
            meta_cols.append({"name": name, "kind": "numeric", "transform": c.transform, "group": c.group})
        data[name] = arr
        mapping.append({"panel_column": name, "adapter_column": c.name})
    features = pd.DataFrame(data)

    # ---- 标签（方案「任务与标签设计」）
    w = rule.window
    e = spec.feature_end
    active_feat = _sum_cols(feats, rule.active)
    fb_feat = _sum_cols(feats, rule.feedback)
    active_lab = _per_user(labs, _sum_cols(labs, rule.active), users)
    fb_lab = _per_user(labs, _sum_cols(labs, rule.feedback), users)
    active_e = _per_user(feats, active_feat, users, range(e, e + 1))
    active_pre = _per_user(feats, active_feat, users, range(e - w + 1, e + 1))
    fb_window = _per_user(feats, fb_feat, users)

    labels: dict[str, Any] = {"user_id": pd.Series(users, dtype=object)}
    split = assign(users, spec.dataset)
    labels["split"] = pd.Series(split, dtype=object)
    task_values = {
        # 锚点周有 Listen+，之后 4 个周期 Listen+ 为 0
        "churn_4w": (active_e > 0, active_lab == 0),
        # 锚点前 4 周至少 20 次 Listen+；之后 4 周比之前下降超过 50%
        "drop_50": (active_pre >= rule.drop_min_active, active_lab < rule.drop_ratio * active_pre),
        # 特征窗口内正反馈为 0；之后 4 周至少 1 次
        "like_onset": (fb_window == 0, fb_lab >= 1),
    }
    tasks_json: list[dict[str, Any]] = []
    eval_users: dict[str, pd.DataFrame] = {}
    for name in TASKS:
        in_pop, positive = task_values[name]
        values = pd.array(np.where(in_pop, positive.astype(np.int8), None), dtype="Int8")
        labels[name] = values
        eligible = users[(split == "test") & in_pop]
        eval_users[name] = pd.DataFrame({"user_id": pd.Series(eligible, dtype=object)})
        n_pop = int(in_pop.sum())
        tasks_json.append(
            {
                "name": name,
                "label_start": spec.label_start,
                "label_end": spec.label_end,
                "available_at": spec.label_end,
                "n_population": n_pop,
                "positive_rate": float(positive[in_pop].mean()) if n_pop else None,
                "eval_users": {
                    "file": f"{EVAL_USERS_DIR}/{name}.parquet",
                    "source": "all_test_labeled",
                    "n": int(len(eligible)),
                    "excluded": 0,
                    "excluded_positives": 0,
                    "sha256": canonical_user_digest(eligible),
                },
            }
        )
    meta = {
        "contract_version": CONTRACT_VERSION,
        "dataset": spec.dataset,
        "anchor": spec.name,
        "period_unit": "week",
        "n_periods": P,
        "feature_start": spec.feature_start,
        "feature_end": spec.feature_end,
        "columns": meta_cols,
        "static": [],
        "backfilled": [],
        "tasks": tasks_json,
        "split_source": "adapter",
        "fitted": [],
    }
    provenance = {
        "anchor_role": spec.role,
        "weekly_store": {
            "weekly_sha256": store.meta.get("weekly_sha256"),
            "n_weeks": store.n_weeks,
            "checks_timestamp": store.meta.get("checks", {}).get("timestamp"),
            "truncated": store.meta.get("checks", {}).get("truncated_at_max_rows")
            or store.meta.get("checks", {}).get("truncated_at_max_rows_per_week"),
        },
        "source": store.meta.get("source"),
        "split": {"salt": SPLIT_SALT, "test_share": TEST_SHARE},
        "task_thresholds": {
            "status": "方案默认值，未按目标正例率定标（定标是 M5）",
            "active_columns": list(rule.active),
            "feedback_columns": list(rule.feedback),
            "drop_ratio": rule.drop_ratio,
            "drop_min_active": rule.drop_min_active,
            "window": rule.window,
        },
        "column_mapping": mapping,
        "not_included": ["内容簇占比列（M5/M7）", "金丝雀回填列（M7）", "历史标签列 h_000/h_001", "合成静态列 s_000–s_002"],
    }
    return {
        "meta": meta,
        "features": features,
        "labels": pd.DataFrame(labels),
        "eval_users": eval_users,
        "reads": store.reads_json(),
        "provenance": provenance,
    }


def _write(anchor_dir: Path, tables: dict[str, Any], shard_users: int) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    (anchor_dir / FEATURES_DIR).mkdir(parents=True)
    features: pd.DataFrame = tables["features"]
    P = int(tables["meta"]["n_periods"])
    step = shard_users * P
    for k, start in enumerate(range(0, len(features), step)):
        part = features.iloc[start : start + step]
        pq.write_table(
            pa.Table.from_pandas(part, preserve_index=False), anchor_dir / FEATURES_DIR / f"part-{k:05d}.parquet"
        )
    tables["labels"].to_parquet(anchor_dir / LABELS_FILE, index=False)
    (anchor_dir / EVAL_USERS_DIR).mkdir()
    for name, frame in tables["eval_users"].items():
        frame.to_parquet(anchor_dir / EVAL_USERS_DIR / f"{name}.parquet", index=False)
    (anchor_dir / META_FILE).write_text(json.dumps(tables["meta"], ensure_ascii=False, indent=2), encoding="utf-8")
    (anchor_dir / READS_FILE).write_text(json.dumps(tables["reads"], ensure_ascii=False, indent=2), encoding="utf-8")
    (anchor_dir / PROVENANCE_FILE).write_text(
        json.dumps(tables["provenance"], ensure_ascii=False, indent=2), encoding="utf-8"
    )


def read_back(anchor_dir: Path) -> dict[str, Any]:
    """经 `UsageLedger` 把刚写好的面板读一遍：登记、开特征读取器、走完所有批。

    用 `norm_stats` 这个用途，因为它只读特征、截止期是 `feature_end`；不开标签。这一遍证明
    面板能从模型那条唯一的读路径上读出来，而不只是「`validate` 说格式对」。
    """
    from ledger.usage import UsageLedger

    ledger = UsageLedger()
    meta = ledger.register(anchor_dir, role="--panel")
    reader = ledger.open_features(meta, "norm_stats", batch_size=4096, pad_last=False)
    seen = 0
    for batch in reader:
        seen += batch.n_real
    if seen != reader.n_users:
        raise PanelBuildError(f"读回 {seen} 人，读取器说有 {reader.n_users} 人")
    return {"users": seen, "data_usage": ledger.to_json()}


def build_panel(
    store: WeeklyStore,
    spec: AnchorSpec,
    panel_root: Path,
    *,
    overwrite: bool = False,
    shard_users: int = SHARD_USERS,
    validate: Callable[[Path], list] | None = None,
    log=print,
) -> dict[str, Any]:
    """生成 `<panel_root>/<dataset>/<anchor>/`。返回概要（人数、各任务正例率、读回结果）。"""
    from panel_io.validate import validate_panel

    validate = validate or validate_panel
    final = Path(panel_root) / spec.dataset / spec.name
    if final.exists() and not overwrite:
        raise PanelBuildError(f"{final} 已存在；要重建就加 --overwrite")
    tables = build_tables(store, spec)
    tmp = final.parent / f".{spec.name}.tmp-{uuid.uuid4().hex[:8]}"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write(tmp, tables, shard_users)
        violations = validate(tmp)
        if violations:
            lines = "\n".join(f"  ✗ {v.rule}：{v.detail}" for v in violations)
            raise PanelBuildError(f"{spec.dataset}/{spec.name} 没通过 panel_io validate：\n{lines}")
        if final.exists():
            shutil.rmtree(final)
        tmp.rename(final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    back = read_back(final)
    summary = {
        "panel": f"{spec.dataset}/{spec.name}",
        "path": str(final),
        "users": int(len(tables["labels"])),
        "columns": len(tables["meta"]["columns"]),
        "tasks": {t["name"]: {"n_population": t["n_population"], "positive_rate": t["positive_rate"]} for t in tables["meta"]["tasks"]},
        "read_back": back,
    }
    log(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def ensure_weekly(store_dir: Path) -> WeeklyStore:
    try:
        return WeeklyStore.open(store_dir)
    except WeeklyError as exc:
        raise PanelBuildError(str(exc)) from exc
