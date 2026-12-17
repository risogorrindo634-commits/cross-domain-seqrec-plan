"""M9 §10、04 §3：核对 VQ 的不同监督投影，冻结同一输入的开发对照草案。

只接收已授权的视图及其清单，不接收完整面板、原始事件、标签库或模型输出。
"""

import argparse
from pathlib import Path
import sys

from rsi import guard, space, windows
from rsi.first_round import DEVELOPMENT
from rsi.recorded import valid_hash
from rsi.schema import Blocked, canonical, digest, fields, identifier, number, plain, read, require, save


def _order(coverage, catalog):
    """先核对所有相对标识和角色。不能从路径自动发现窗口或补缺。"""
    fields(catalog, "evidence_sha256 views")
    entries = catalog["views"]
    require(isinstance(entries, list) and catalog["evidence_sha256"] == coverage["evidence_sha256"],
            "01§5：开发覆盖摘要与 VQ 清单不一致")
    requests = []
    for window in coverage["windows"]:
        training = window["use"] == "training"
        counts = space.SEARCH_SPACE["n_tasks"] if training else (1,)
        for n in counts:
            requests.append((window, "train" if training else "inference", n))
    require(len(entries) == len(requests), "01§5：开发窗口或监督投影数量错误")
    families = {}
    for row, (window, role, count) in zip(entries, requests, strict=True):
        fields(row, "anchor feature_end role tasks view_sha256 eval_users_sha256")
        end = window["feature_end"]
        anchor = identifier(row["anchor"])
        require(anchor in DEVELOPMENT[end] and number(row["feature_end"], integer=True) == end and role == row["role"]
                and row["tasks"] == list(space.TASKS[:count]), "01§5：锚点、时间、角色或监督顺序不符")
        valid_hash(row["view_sha256"])
        require(families.setdefault(end, anchor) == anchor, "01§9：同一末周的锚点不一致")
        if role == "train":
            require(row["eval_users_sha256"] is None, "01§8：训练不接收应评清单")
        else:
            valid_hash(row["eval_users_sha256"])
    return requests


def _check_meta(path, window, tasks, meta_sha256, *, width=346):
    data = read(path)
    require(digest(data) == meta_sha256, "01§10：两次核对时的元数据不同")
    fitted = data.get("fitted", [])
    require(data["period_unit"] == "week" and data["n_periods"] == 12 and data["static"] == []
            and all(data[k] == window[k] for k in ("feature_start", "feature_end"))
            and width in (311, 346) and len(data["columns"]) == width
            and all(col["name"] == f"c_{i:03}" and col["kind"] == "numeric"
                and col.get("transform") == ("none" if 14 <= i < 56 or i >= 311 else "log1p")
                for i, col in enumerate(data["columns"])),
            "01§3、§9：VQ 面板须使用预期的十二周和列布局")
    if width == 346:
        require(len(fitted) == 1 and fitted[0]["name"] == "item_context"
                and number(fitted[0]["max_period"], integer=True) == 11,
                "01§3、§9：须使用首窗冻结的曲目坐标")
    else:
        require(fitted == [], "01§9：剥离曲目后不能保留拟合产物")
    for name, spec in zip(tasks, data["tasks"], strict=True):
        last = window["label_start"] if name == "silent_1w" or name in space.WEEK_TARGETS else window["label_end"]
        require(spec == dict(name=name, label_start=window["label_start"], label_end=last, available_at=last),
                "01§8、§9：主辅任务及可用期必须符合已登记排布")
    return (valid_hash(fitted[0]["sha256"]) if width == 346 else None), digest(data["columns"][:311])


def bind(reference, profile, evidence, catalog, views):
    matrix = space.matrix(reference, profile)
    coverage = windows.verify(evidence, profile=profile)
    requests = _order(coverage, catalog)
    columns, coordinates, inputs = set(), set(), {}
    by_count = {str(n): [] for n in space.SEARCH_SPACE["n_tasks"]}
    evaluation = []
    for row, (window, role, n) in zip(catalog["views"], requests, strict=True):
        anchor, end = row["anchor"], window["feature_end"]
        name = coverage["dataset"] + "/" + anchor
        info = guard.panel_spec(views, name, role, coverage["task"], roster_sha256=row["eval_users_sha256"],
                                projected_tasks=row["tasks"])
        require(info["view_sha256"] == row["view_sha256"], "01§10：VQ 视图与清单摘要不一致")
        folder = guard.view_folder(anchor, n)
        coordinate, _ = _check_meta(views / folder / "meta.json", window, row["tasks"], info["meta_sha256"])
        coordinates.add(coordinate)
        columns.add(info["columns_sha256"])
        if role == "train":
            require(evidence["available_at"][str(end)] == info["available_at"],
                    "01§9：训练监督的实际可用期不同")
            require(inputs.setdefault(anchor, info["input_sha256"]) == info["input_sha256"],
                    "04§3：同窗标签投影以外的特征、拟合来源或主任务有变化")
            by_count[str(n)].append(info)
        else:
            evaluation.append(info)
    require(len(columns) == len(coordinates) == 1, "01§3、§9：跨窗输入或曲目坐标未冻结")
    # 只登记设计与可见输入。数据准备端须独立校验各投影的主标签逐行相等，编排器不读标签。
    base = dict(schema_version="vq-projections-v1", matrix_sha256=digest(matrix),
                evidence_sha256=coverage["evidence_sha256"], catalog_sha256=digest(catalog),
                item_sha256=coordinates.pop(), train=by_count, evaluation=evaluation)
    return dict(base, inputs_sha256=digest(base), state="draft", registrable=False, training_authorized=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=("historical", "three", "five"), required=True)
    for key in ("reference", "views", "catalog", "evidence", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args(argv)
    try:
        out = plain(args.out)
        for item in (guard.SOURCE, args.reference, args.views, args.catalog, args.evidence):
            guard.disjoint(plain(item), out)
        for path in (args.reference, args.catalog, args.evidence):
            require(path.is_file() and path.stat().st_nlink == 1, "01§5：只接受独立的开发清单和基线配方")
        require(not out.exists() or (out.is_file() and out.stat().st_nlink == 1), "03§1：输出须为独立文件")
        value = bind(read(args.reference), args.profile, read(args.evidence), read(args.catalog), plain(args.views))
        save(out, value)
        print(canonical({k: value[k] for k in ("inputs_sha256", "registrable", "training_authorized")}).decode())
        return 0
    except (Blocked, OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError):
        print("01§5、04§3：VQ 投影或输入范围不符，拒绝生成", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
