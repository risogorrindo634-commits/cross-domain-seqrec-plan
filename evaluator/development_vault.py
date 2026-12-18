"""01§4、§8、§10：仅由独立评测端核对正式首轮两个开发期的隔离标签库。"""

import hashlib
import json
from pathlib import Path
import re

import pandas as pd

from launcher import core
from panel_io.meta import PanelMeta
from panel_io.views import verify_view, view_digest
from panel_io.tables import FrameSource, ParquetSource
from panel_io.validate import validate_source


def _check(ok):
    if not ok:
        raise ValueError("01§4、§8、§10：开发面板、标签库、清单或冻结摘要不一致")


def _labels(frame, task, split):
    _check(list(frame.columns) == ["user_id", "split", task] and set(frame["split"]) == {split}
           and frame["split"].notna().all() and frame.user_id.is_unique
           and all(type(u) is str and u and u == u.strip() for u in frame.user_id)
           and str(frame[task].dtype) == "Int8" and set(frame[task].dropna()) <= {0, 1})


def _verify_test(frame, task, registered):
    _labels(frame, task, "test")
    known = frame.dropna(subset=[task]).sort_values("user_id")
    _check(set(known[task]) == {0, 1})
    h = hashlib.sha256()
    for uid, y in zip(known.user_id, known[task], strict=True):
        h.update((json.dumps([uid, int(y)], ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    _check(registered == {"n": len(known), "sha256": h.hexdigest()})


def _projection(raw):
    """01§5：从完整面板提取白名单。只剔除评测专有信息，保留列顺序和全部时间边界。"""
    keys = ("contract_version", "schema_version", "dataset", "anchor", "period_unit",
            "n_periods", "feature_start", "feature_end", "columns", "static")
    result = {k: raw[k] for k in keys}
    if "fitted" in raw:
        result["fitted"] = raw["fitted"]
    result["tasks"] = [{k: spec[k] for k in ("name", "label_start", "label_end", "available_at")}
                       for spec in raw["tasks"]]
    return result


def _snapshot(panel, vault, task, expected, view, view_sha256, roster_sha256):
    # 只拿到文件名到摘要的映射无法验证两个 meta 的含义。必须核对已冻结的推理投影。
    _check(isinstance(view, Path) and all(p.is_dir() and not p.is_symlink() for p in (panel, vault, view))
           and panel.name == vault.name == view.name and not (panel / "receipt.json").exists()
           and not (panel / "test_labels.parquet").exists())
    files = core.tree_digests(panel)
    held_files = core.tree_digests(vault)
    _check(set(held_files) == {"test_labels.parquet"} and "labels.parquet" in files
           and (vault / "test_labels.parquet").stat().st_size > 0
           and (panel / "labels.parquet").stat().st_size > 0
           and hashlib.sha256(core.canonical(dict(panel=files, vault=held_files))).hexdigest() == expected)
    raw = json.loads((panel / "meta.json").read_bytes())
    meta = PanelMeta.from_json(raw)
    _check(meta.contract_version == "1.1" and meta.schema_version == "panel-2"
           and meta.dataset == "yambda_5b" and list(meta.tasks) == [task]
           and meta.anchor == panel.name and meta.feature_end in (23, 27)
           and meta.has_backfilled_key and meta.period_unit == "week" and meta.n_periods == 12
           and meta.feature_start == meta.feature_end - 11)
    spec = meta.tasks[task]
    _check(spec.label_start == meta.feature_end + 1 and spec.label_end == meta.feature_end + 4
           and spec.available_at >= spec.label_end)
    _check(verify_view(view, meta.panel_id, "inference") and view_digest(view) == view_sha256)
    visible = json.loads((view / "receipt.json").read_bytes())["files"]
    projected = json.loads((view / "meta.json").read_bytes())
    _check(core.canonical(_projection(raw)) == core.canonical(projected))
    # 完整面板恰好多一份训练标签。双向核对分片集合，额外分片也要拒绝。
    _check(set(files) == set(visible) | {"labels.parquet"}
           and all(files[k] == v for k, v in visible.items() if k != "meta.json"))
    source = ParquetSource(panel)
    roster = spec.eval_users
    registered = raw["tasks"][0].get("test_labels")
    users = source.eval_users(task)
    _check(roster.source == "all_test_labeled" and roster.excluded == roster.excluded_positives == 0
           and roster.file == f"eval_users/{task}.parquet"
           and users is not None and list(users) == ["user_id"] and users.user_id.is_unique
           and users.user_id.notna().all() and len(users) == roster.n
           and all(type(u) is str and u and u == u.strip() for u in users.user_id)
           and roster.sha256 == roster_sha256 == source.eval_users_sha256(task)
           and isinstance(registered, dict) and set(registered) == {"n", "sha256"} and type(registered["n"]) is int
           and registered["n"] == roster.n > 0 and isinstance(registered["sha256"], str)
           and re.fullmatch("[0-9a-f]{64}", registered["sha256"]))
    return meta, source, registered


def check_snapshot(panel, vault, task, expected, view, view_sha256, roster_sha256):
    """01§10：预检只核对冻结材料和名单，标签文件仅取字节摘要，不解码标签或返回统计。"""
    _snapshot(panel, vault, task, expected, view, view_sha256, roster_sha256)


def validated(panel, vault, task, expected, view, view_sha256, roster_sha256):
    """01§8、§10：登记查询后重新核对快照，再由独立评测端解码标签。"""
    meta, source, registered = _snapshot(panel, vault, task, expected, view, view_sha256, roster_sha256)
    train = source.labels()
    _check(train is not None)
    _labels(train, task, "train")
    held = pd.read_parquet(vault / "test_labels.parquet")
    _verify_test(held, task, registered)
    _check(not train.user_id.isin(held.user_id).any())
    users = source.eval_users(task)
    # 仅在受保护评测进程内向原校验器提供逻辑并集，磁盘上始终物理隔离。
    class Combined(ParquetSource):
        def labels(self):
            return pd.concat([train, held], ignore_index=True)

    checked = Combined(panel)
    _check(not validate_source(meta, checked))
    return meta, FrameSource(pd.DataFrame(), labels=held, eval_users={task: users})
