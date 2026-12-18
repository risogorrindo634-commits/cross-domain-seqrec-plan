"""完整面板由准备进程校验。训练只挂载有摘要的训练视图，预测不挂载标签。"""

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from panel_io import taste
from panel_io.meta import PanelMeta
from panel_io.tables import open_panel
from panel_io.validate import validate_source


def manifest(path: Path) -> dict[str, str]:
    files = {}
    for item in sorted(path.rglob("*")):
        if item.is_symlink():
            raise ValueError("01 §4：面板中不能有符号链接")
        if item.is_file() and item != path / "receipt.json":
            with item.open("rb") as fp:
                files[str(item.relative_to(path))] = hashlib.file_digest(fp, "sha256").hexdigest()
    return files


def export_view(panel: Path, dest: Path, *, training: bool) -> None:
    """仅由准备进程调用，源数据校验通过之后才能生成训练或推理目录。"""
    meta, src = open_panel(panel)
    errors = validate_source(meta, src)
    if errors:
        raise ValueError(f"01 §10：{errors[:3]}")
    dest.mkdir(parents=True, exist_ok=False)
    for file in panel.rglob("*"):
        rel = file.relative_to(panel)
        if file.is_symlink():
            raise ValueError("01 §4：面板中不能有符号链接")
        # 只链接已知输入文件。拒绝把标签备份、质检样例等随面板带进训练或推理进程。
        folders = {"features"} if training else {"features", "eval_users"}
        allowed = len(rel.parts) == 2 and rel.parts[0] in folders and file.suffix == ".parquet"
        if not file.is_file() or not (allowed or str(rel) in {"meta.json", "static.parquet"}):
            continue
        copy = dest / rel
        copy.parent.mkdir(parents=True, exist_ok=True)
        if file == panel / "meta.json":
            # 准备端保留完整标签统计。训练和推理均不需要这些总体先验。
            data = json.loads(file.read_text())
            for task in data["tasks"]:
                task.pop("positive_rate", None)
                task.pop("n_population", None)
            copy.write_text(json.dumps(data, ensure_ascii=False, indent=2))
        else:
            os.link(file, copy)
    if training:
        labels = src.labels()
        labels.loc[labels["split"] == "train"].to_parquet(dest / "labels.parquet", index=False)
    receipt = {
        "validated": meta.panel_id,
        "role": "train" if training else "inference",
        "files": manifest(dest),
    }
    (dest / "receipt.json").write_text(json.dumps(receipt, sort_keys=True))


def view_digest(path: Path) -> str:
    """对已核验的只读视图回执取摘要，包含文件名、内容摘要、面板和角色。"""
    # 名单和日期相同也可能用不同特征。回执已由 verify_view 与每个文件逐项对过。
    receipt = json.loads((path / "receipt.json").read_text())
    canonical = json.dumps(receipt, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def verify_view(path: Path, panel_id: str, role: str) -> bool:
    """校验来自只读准备目录的视图，防止旧回执对应到被改过的分片。"""
    file = path / "receipt.json"
    if not file.exists():
        if panel_id.startswith(("yambda_", "vk_")):
            raise ValueError("01 §8：桥面板须使用准备端生成的隔离视图")
        return False
    # 先拒绝带标签的推理输入，不能为了计算回执摘要而打开标签文件。
    if role == "inference" and (path / "labels.parquet").exists():
        raise ValueError("01 §8：预测视图不得带标签，拒绝核验回执")
    meta = PanelMeta.load(path, allow_view=True)
    if meta.panel_id != panel_id:
        raise ValueError("01 §5：面板标识与视图不一致")
    if taste.is_development_layout(meta):
        taste.check_development(meta, role)
    if json.loads(file.read_text()) != {"validated": panel_id, "role": role, "files": manifest(path)}:
        raise ValueError("01 §10：视图角色或文件与数据准备回执不一致")
    if role == "train":
        split = pd.read_parquet(path / "labels.parquet", columns=["split"])["split"]
        if set(split) != {"train"}:
            raise ValueError("01 §8：训练视图包含非训练标签")
    return True
