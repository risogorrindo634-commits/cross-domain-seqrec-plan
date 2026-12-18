"""01§4、§8、§10：仅由独立评测端核对正式首轮两个开发期的隔离标签库。"""

import hashlib
import json

import pandas as pd

from launcher import core
from panel_io.views import manifest
from panel_io.tables import FrameSource, ParquetSource, open_panel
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


def validated(panel, vault, task, expected, visible):
    """不把标签库路径交给通用读取器。完整性检查在评测进程内进行。"""
    files = manifest(panel)
    held_files = core.tree_digests(vault)
    _check(set(held_files) == {"test_labels.parquet"} and not (panel / "receipt.json").exists()
           and hashlib.sha256(core.canonical(dict(panel=files, vault=held_files))).hexdigest() == expected
           and all(files.get(k) == v for k, v in visible.items() if k != "meta.json"))
    meta, source = open_panel(panel)
    _check(meta.contract_version == "1.1" and meta.dataset == "yambda_5b" and list(meta.tasks) == [task]
           and meta.anchor == vault.name == panel.name and meta.feature_end in (23, 27)
           and not (panel / "test_labels.parquet").exists())
    train = source.labels()
    _check(train is not None)
    _labels(train, task, "train")
    held = pd.read_parquet(vault / "test_labels.parquet")
    raw = json.loads((panel / "meta.json").read_text())
    _verify_test(held, task, raw["tasks"][0]["test_labels"])
    _check(not train.user_id.isin(held.user_id).any())
    users = source.eval_users(task)
    _check(users is not None and list(users) == ["user_id"] and meta.tasks[task].eval_users.source == "all_test_labeled")
    # 仅在受保护评测进程内向原校验器提供逻辑并集，磁盘上始终物理隔离。
    class Combined(ParquetSource):
        def labels(self):
            return pd.concat([train, held], ignore_index=True)

    checked = Combined(panel)
    _check(not validate_source(meta, checked))
    return meta, FrameSource(pd.DataFrame(), labels=held, eval_users={task: users})
