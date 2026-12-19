"""01§2–10、02§5、00§5.2。由人发起的开发会话起草，仅供独立数据准备方复核。

只接收独立截断的第 0–31 周开发事件、首窗冻结曲目和数据方的覆盖声明。训练端只收到
五个训练投影。两个开发期分别生成推理投影、完整面板和独立标签库。不能当作签发入口。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

from adapters import interval, panels, repertoire, taste, yambda
from adapters.intraweek import DAILY, SESSIONS
from panel_io import integrity, repertoire as layout, taste as early
from panel_io.bridge import YAMBDA_LARGE as DATASET
from panel_io.meta import MetaError, PanelMeta, meta_fingerprint
from panel_io.tables import canonical_user_digest
from panel_io.views import manifest, verify_view, view_digest

# 01§2.1：生产端只认已约定的七窗，不能从目录动态发现其他时期。
TRAIN_ENDS = {names[0]: end for end, names in early.DEVELOPMENT["train"].items()}
INFERENCE_ENDS = {names[0]: end for end, names in early.DEVELOPMENT["inference"].items()}
HISTORY = 12
TASK = panels.TASK


def require(ok, reason):
    if not ok:
        raise MetaError("01§4、§5、§8、§9、§10：" + reason)


def checked_file(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1, "输入须为独立普通文件")


def document(path):
    def unique(pairs):
        out = dict(pairs)
        require(len(out) == len(pairs), "输入有重复字段")
        return out

    checked_file(path)
    require(0 < path.stat().st_size <= 1024**2, "覆盖或来源登记大小异常")
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def checked_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def first_columns():
    # 01§5：复用公开列定义。时距之后是未取对数的方向和覆盖率。
    groups = (
        panels.GROUPS * 4
        + ["周内日序列"] * len(DAILY)
        + ["会话"] * len(SESSIONS)
        + [layout.GROUP] * len(layout.FIELDS)
        + [layout.INTERVAL_GROUP] * len(layout.INTERVAL_FIELDS)
        + [early.GROUP] * len(early.FIELDS)
    )
    require(len(groups) == early.WIDTH, "首轮列定义缺项")
    return [
        dict(
            name=f"c_{i:03}",
            kind="numeric",
            group=group,
            transform=(
                "log1p"
                if i < len(panels.GROUPS) or 4 * len(panels.GROUPS) <= i < layout.INTERVAL_WIDTH
                else "none"
            ),
        )
        for i, group in enumerate(groups)
    ]


def metadata(anchor, frozen):
    end = ANCHORS[anchor]
    early.check_digest(frozen)
    return dict(
        dataset=DATASET,
        anchor=anchor,
        contract_version="1.1",
        schema_version="panel-2",
        period_unit="week",
        n_periods=HISTORY,
        feature_start=end - HISTORY + 1,
        feature_end=end,
        static=[],
        columns=first_columns(),
        fitted=[dict(name="item_context", max_period=early.END, sha256=frozen)],
        tasks=[dict(name=TASK, label_start=end + 1, label_end=end + 4, available_at=end + 4)],
    )


ANCHORS = {**TRAIN_ENDS, **INFERENCE_ENDS}
DETAILS = (*DAILY, *SESSIONS, *layout.FIELDS, *layout.INTERVAL_FIELDS, *early.FIELDS)
END = max(INFERENCE_ENDS.values())
WEEKS = END + 5
P = len(DAILY) + len(SESSIONS)
R = P + len(layout.FIELDS)
I = R + len(layout.INTERVAL_FIELDS)


def canonical(doc):
    return json.dumps(
        doc, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def save(file, value):
    with file.open("xb") as f:
        f.write(canonical(value) + b"\n")
        f.flush()
        os.fsync(f.fileno())


def coverage(value):
    """不根据事件数量自行推断负例。这里仅校验数据维护者给出的覆盖声明。"""
    require(
        isinstance(value, dict)
        and set(value)
        == {
            "dataset",
            "task",
            "data_version",
            "complete_weeks",
            "available_at",
            "negatives_observable",
        }
        and value["dataset"] == DATASET
        and value["task"] == TASK
        and isinstance(value["data_version"], str)
        and value["data_version"].strip(),
        "需由准备端提供完整覆盖声明",
    )
    require(
        value["complete_weeks"] == list(range(WEEKS))
        and all(type(i) is int for i in value["complete_weeks"])
        and value["negatives_observable"] is True,
        "未确认开发周连续且负例可见",
    )
    require(
        value["available_at"] == {str(e): e + 4 for e in TRAIN_ENDS.values()}
        and all(type(e) is int for e in value["available_at"].values()),
        "此首轮投影只适用于监督均在窗末可用的已登记数据版本",
    )
    return hashlib.sha256(canonical(value)).hexdigest()


def clean_history(base, end):
    """01§3.1：随周表加入一列月末发布、整月回填的金丝雀。剔除后才构造滚动特征。"""
    require(
        end in ANCHORS.values()
        and base.ndim == 3
        and base.shape[2] == len(yambda.FIELDS)
        and base.shape[1] >= end + 1
        and base.shape[1] % 4 == 0,
        "历史周表维度错误",
    )
    weeks = np.arange(end - HISTORY + 1, end + 1)
    monthly = base[:, :, 0].reshape(len(base), base.shape[1] // 4, 4).sum(2)
    source = np.concatenate((base[:, weeks], monthly[:, weeks // 4, None]), axis=2)
    # 固定剔除此列，即便某个锚点恰好在月末。避免跨窗定义变化。
    flagged = len(yambda.FIELDS)
    cleaned = np.delete(source, flagged, axis=2)
    require(cleaned.shape[2] == flagged and np.array_equal(cleaned, base[:, weeks]), "回填金丝雀未完全剔除")
    return cleaned


def feature_block(base, details, end):
    """只接受本窗及以前可见的行为特征。复听的前四周不能引用窗外的 28 日历史。"""
    require(
        details.ndim == 3
        and details.shape[0] == len(base)
        and details.shape[1] >= end + 1
        and details.shape[2] == len(DETAILS),
        "周内明细维度错误",
    )
    raw = clean_history(base, end)
    core, present = panels.features(raw)
    more = details[:, end - HISTORY + 1 : end + 1].copy()
    more[:, :4, P:R] = 0
    require(np.isfinite(more).all() and not np.any(more[:, :, :I] < 0), "周内数据缺失或越界")
    np.log1p(more[:, :, :I], out=more[:, :, :I])
    values = np.concatenate((core, more), axis=2)
    require(
        values.dtype == np.float32
        and values.shape == (len(base), HISTORY, early.WIDTH)
        and np.isfinite(values).all()
        and not values[~present].any(),
        "特征宽度、空白值或缺席掩码错误",
    )
    return values, present


def select_users(base, split, end, role):
    """先用已发生的行为确定名单，未来行为不参与入组。"""
    require(
        role in ("train", "inference")
        and end in (TRAIN_ENDS if role == "train" else INFERENCE_ENDS).values(),
        "角色或截止周不在首轮内",
    )
    require(base.shape[1] > end and len(split) == len(base), "入组历史或角色缺失")
    seen = (base[:, : end + 1, 0] > 0).any(1)
    if role == "train":
        return seen & (split == "train")
    eligible = base[:, end - 3 : end + 1, 2].astype(np.int64).sum(1) >= 20
    return seen & (split == "test") & eligible


def inspect_part(frame):
    require(
        len(frame)
        and frame.uid.is_monotonic_increasing
        and frame.uid.dtype.kind in "iu"
        and frame.week.dtype.kind in "iu"
        and frame.week.between(0, WEEKS - 1).all()
        and not frame.duplicated(["uid", "week"]).any()
        and 0 <= frame.uid.min()
        and frame.uid.max() < 10**10,
        "用户分片、周期或顺序错误",
    )
    codes, ids = pd.factorize(frame.uid, sort=True)
    weeks = frame.week.to_numpy()
    users = np.asarray([f"u{int(k):010}" for k in ids])
    split = np.asarray([panels.split_of(u) for u in users])
    values = frame[list(yambda.FIELDS)].to_numpy(dtype=np.float32)
    require(
        np.isfinite(values).all()
        and (values >= 0).all()
        and (values[:, 0] > 0).all()
        and (values[:, :3] == np.floor(values[:, :3])).all()
        and (values[:, :3] < 2**24).all()
        and (values[:, 0] >= values[:, 1]).all()
        and (values[:, 1] >= values[:, 2]).all(),
        "周计数、合格播放或事件强度不合理",
    )
    base = np.zeros((len(ids), WEEKS, len(yambda.FIELDS)), dtype=np.float32)
    base[codes, weeks] = values
    valid = weeks <= END
    aux = frame[list(DETAILS)].to_numpy(dtype=np.float32)
    require(
        np.isfinite(aux).all() and (aux[:, :I] >= 0).all() and not np.any(aux[~valid, P:]),
        "复听、时距或曲目进入了未授权周",
    )
    require(
        np.allclose(
            aux[:, :21].reshape(len(aux), 3, 7).sum(2), frame[["listens", "qualified", "seconds"]], rtol=1e-6
        ),
        "日级合计和周计数不符",
    )
    if valid.any():
        x = aux[valid]
        q = values[valid, 2]
        n = values[valid, 1]
        repertoire.check(x[:, P:R], x[:, 7:14])
        interval.check(
            x[:, R:I], n, q, frame.sessions.to_numpy()[valid], organic_qualified=x[:, P + 1 : R : 7].sum(1)
        )
        taste.check(x[:, I:], weeks[valid], n, q)
    details = np.zeros((len(ids), END + 1, len(DETAILS)), dtype=np.float32)
    details[codes[valid], weeks[valid]] = aux[valid]
    return users, split, base, details


def _save_part(directory, part, ids, values, present):
    table = pd.DataFrame(values.reshape(len(ids) * HISTORY, -1), columns=[c["name"] for c in first_columns()])
    table.insert(0, "present", present.ravel().astype("int8"))
    table.insert(0, "period", np.tile(np.arange(HISTORY, dtype="int16"), len(ids)))
    table.insert(0, "user_id", np.repeat(ids, HISTORY))
    table.to_parquet(directory / "features" / f"part-{part:05}.parquet", index=False)


def _both_classes(frame, split):
    require(
        set(frame.split) == {split}
        and frame.split.notna().all()
        and str(frame[TASK].dtype) == "Int8"
        and set(frame[TASK].dropna()) == {0, 1},
        "每份有监督文件都须为单一切分并同时含正反例",
    )


def _write_judgement(view, panel, protected, projected, train, held):
    """01§4、§5：仅在独立准备端内存中登记标签。推理端不获得总体统计或标签摘要。"""
    _both_classes(held, "test")
    require(
        not held[TASK].isna().any() and not train.user_id.isin(held.user_id).any(),
        "开发判定名单与训练用户重合或未完成观察",
    )
    protected.mkdir(mode=0o700, parents=True, exist_ok=False)
    held.to_parquet(protected / "test_labels.parquet", index=False)
    digest = hashlib.sha256()
    for uid, label in zip(held.user_id, held[TASK], strict=True):
        digest.update(canonical([uid, int(label)]) + b"\n")
    roster = canonical_user_digest(held.user_id)
    (view / "eval_users").mkdir()
    name = f"eval_users/{TASK}.parquet"
    held[["user_id"]].to_parquet(view / name, index=False)
    spec = dict(
        file=name, source="all_test_labeled", n=len(held), sha256=roster, excluded=0, excluded_positives=0
    )
    all_known = len(held) + int(train[TASK].count())
    full_task = dict(
        projected["tasks"][0],
        eval_users=spec,
        n_population=all_known,
        positive_rate=int(train[TASK].sum() + held[TASK].sum()) / all_known,
        test_labels=dict(n=len(held), sha256=digest.hexdigest()),
    )
    full = dict(
        projected,
        split_source="adapter",
        tasks=[full_task],
        backfilled=[dict(source_index=len(yambda.FIELDS), action="dropped")],
    )
    # 复制普通文件。完整面板与投影既要有相同字节，又不能共享可替换的 inode。
    panel.mkdir(mode=0o700, parents=True, exist_ok=False)
    for sub in ("features", "eval_users"):
        shutil.copytree(view / sub, panel / sub, copy_function=shutil.copyfile)
    save(panel / "meta.json", full)
    train.to_parquet(panel / "labels.parquet", index=False)
    early.check_development(PanelMeta.load(panel), "inference")
    return roster


def _finish(views, truth, vault, anchor, role, groups, frozen):
    require(groups, "缺少已登记窗口人群")
    directory = views / anchor
    labels = pd.concat(groups, ignore_index=True)
    require(
        labels.user_id.is_monotonic_increasing
        and labels.user_id.is_unique
        and labels.split.isin(["train", "test"]).all(),
        "用户重复、乱序或切分错误",
    )
    projected = metadata(anchor, frozen)
    train = labels.loc[labels.split == "train"]
    _both_classes(train, "train")
    roster = None
    if role == "train":
        require(len(train) == len(labels), "训练视图混入其他角色")
        train.to_parquet(directory / "labels.parquet", index=False)
    else:
        roster = _write_judgement(
            directory, truth / anchor, vault / anchor, projected, train, labels.loc[labels.split == "test"]
        )
    save(directory / "meta.json", projected)
    save(
        directory / "receipt.json",
        dict(validated=DATASET + "/" + anchor, role=role, files=manifest(directory)),
    )
    meta = PanelMeta.load(directory, allow_view=True)
    require(verify_view(directory, meta.panel_id, role), "隔离视图交付失败")
    return dict(
        anchor=anchor,
        feature_end=ANCHORS[anchor],
        role=role,
        eval_users_sha256=roster,
        view_sha256=view_digest(directory),
    ), meta_fingerprint(meta)


def _project(weekly, views, truth, vault, frozen, evidence):
    """只在受保护准备端调用，不能用研究账号读取包含判定周的周表。"""
    coverage_sha = coverage(evidence)
    ref, weekly_counts = taste.read_record(weekly)
    require(ref == dict(name="item_context", max_period=11, sha256=frozen), "曲目词表来源错误")
    for a in ANCHORS:
        (views / a / "features").mkdir(parents=True)
    groups = {a: [] for a in ANCHORS}
    counts = np.zeros(WEEKS, dtype=np.int64)
    totals = np.zeros(WEEKS, dtype=np.int64)
    last = ""
    for frame in panels.users_per_part(weekly):
        users, split, base, details = inspect_part(frame)
        require(users[0] > last, "跨片用户顺序错误")
        last = users[-1]
        counts += base[:, :, 0].astype(np.int64).sum(0)
        totals += base[:, :, 1].astype(np.int64).sum(0)
        for a, e in ANCHORS.items():
            role = "train" if a in TRAIN_ENDS else "inference"
            selected = select_users(base, split, e, role)
            if role == "inference":
                # 01§10：完整面板与推理投影分片相同。保留有历史的训练用户，
                # 其监督只写入完整面板。独立应评名单仍只含当前有资格的测试用户。
                selected |= (split == "train") & (base[:, : e + 1, 0] > 0).any(1)
            if not selected.any():
                continue
            ids = users[selected]
            values, present = feature_block(base[selected], details[selected], e)
            _save_part(views / a, len(groups[a]), ids, values, present)
            # 监督列和应评名单在选定资格后分别写入，推理文件不能携带任何监督。
            target = panels.target(base[selected, :, 2].astype(np.int64), e)
            groups[a].append(pd.DataFrame(dict(user_id=ids, split=split[selected], drop_50=target)))
    require(np.all(counts > 0) and totals[:12].tolist() == weekly_counts, "事件覆盖或首窗曲目来源不符")
    rows, signatures = [], set()
    for a in ANCHORS:
        row, signature = _finish(
            views, truth, vault, a, "train" if a in TRAIN_ENDS else "inference", groups[a], frozen
        )
        rows.append(row)
        signatures.add(signature)
    require(len(signatures) == 1, "跨窗列或曲目坐标不一致")
    return dict(evidence_sha256=coverage_sha, views=rows)


def _authority(trust):
    """要求外网档、实际安装目录和独立附件。只确认技术条件，发布身份由部署侧隔离。"""
    root = integrity.repo_root().resolve()
    require(
        trust.resolve() == trust
        and trust.is_dir()
        and not trust.is_relative_to(root)
        and not root.is_relative_to(trust)
        and os.geteuid() != 0,
        "准备端必须与发布方的只读可信副本分开",
    )
    lock = Path(integrity.CONTRACTS_DIR) / integrity.ENV_LOCK
    for rel in (
        lock,
        Path(integrity.CONTRACTS_DIR) / integrity.CONTRACT_SUMS,
        Path(integrity.PROTECTED_SUMS),
    ):
        for path in (trust / rel, root / rel):
            checked_file(path)
            require(
                path.resolve() == path
                and path.stat().st_uid != os.geteuid()
                and not os.access(path, os.W_OK)
                and not os.access(path.parent, os.W_OK),
                "附件不独立或可写",
            )
        require((root / rel).read_bytes() == (trust / rel).read_bytes(), "发布附件与独立副本不符")
    report = integrity.require("adapter", root=root, formal=True)
    _check_release(report, root / lock)
    return _installation(root, trust, report)


def _check_release(report, lock):
    """00§5：发布版本与执行端一致，面板仍保留生成时的 01 数据版本。"""
    require(
        report.status == "verified"
        and report.env.profile == "external"
        and report.contract.version == integrity.TARGET_CONTRACT_SET
        and not report.protected.version.startswith("acceptance-")
        and not any(
            line.strip() == "# scope: acceptance-only" for line in lock.read_text().splitlines()
        ),
        f"00§5：只接受经核验的 {integrity.TARGET_CONTRACT_SET} 外网档",
    )


def _installation(root, trust, report):
    # 07§1.5–1.7：独立校验安装记录及解释器，避免把有清单的源码检出当作安装版本。
    from tools import offline

    require(root.parent.name == "releases" and not os.access(root, os.W_OK), "需从只读安装版本执行")
    installed, python, record = offline._pair(root.parent.parent, root.name)
    require(
        installed == root
        and Path(sys.executable) == python
        and record["profile"] == "release"
        and record["release_profile"] == "external"
        and record["env_id"] == report.env.env_id
        and not os.access(python.parent.parent, os.W_OK),
        "准备端安装记录、解释器或环境身份不匹配",
    )
    return dict(
        version=record["version"],
        commit=record["commit"],
        env_id=report.env.env_id,
        protected_version=report.protected.version,
        protected_sha256=integrity.sha256_file(trust / integrity.PROTECTED_SUMS),
    )


def _paths(events, items, evidence, trust, scratch, output, truth, vault):
    roots = (events, items, evidence, trust, scratch, output, truth, vault)
    for i, path in enumerate(roots):
        require(path.is_absolute() and path.resolve() == path and not path.is_symlink(), "路径不能包含别名")
        require(
            all(not a.is_relative_to(path) and not path.is_relative_to(a) for a in roots[:i]),
            "源、工作区、开发视图和标签库必须各自独立",
        )
    for path in (scratch, output, truth, vault):
        require(not path.exists() and path.parent.is_dir(), "各输出都须用独立的新目录")
    for path in (events, items / "fit.json", items / "items.safetensors", evidence):
        checked_file(path)
        require(
            path.stat().st_uid != os.geteuid()
            and not os.access(path, os.W_OK)
            and not os.access(path.parent, os.W_OK),
            "只接受受保护的只读来源",
        )


def _freeze(root):
    for p in root.rglob("*"):
        require(not p.is_symlink() and (p.is_dir() or p.is_file()), "临时输出含别名或特殊文件")
        if p.is_file():
            checked_file(p)
            p.chmod(0o400)
    for p in sorted((p for p in root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        p.chmod(0o500)
    root.chmod(0o500)


def prepare(*, trust, events, items, evidence, events_sha256, weights_sha256, fit_sha256, evidence_sha256,
            output, truth, vault, scratch, workers=1):
    """静态构建，由独立账号复验冻结后再投递。中断时不发布未完成的目录。"""
    release = _authority(trust)
    _paths(events, items, evidence, trust, scratch, output, truth, vault)
    require(
        checked_hash(fit_sha256) and checked_hash(evidence_sha256)
        and integrity.sha256_file(items / "fit.json") == fit_sha256
        and integrity.sha256_file(evidence) == evidence_sha256,
        "首窗拟合登记或覆盖文件与受控交付不符",
    )
    report = document(evidence)
    digest = coverage(report)
    require(
        checked_hash(events_sha256)
        and checked_hash(weights_sha256)
        and integrity.sha256_file(items / "items.safetensors") == weights_sha256
        and integrity.sha256_file(events) == events_sha256,
        "原始事件或冻结曲目与授权版本不符",
    )
    for root in (scratch, truth, vault, output):
        root.mkdir(mode=0o700)
    raw = scratch / "weekly.parquet"
    yambda.aggregate(
        events, raw, detail=True, repertoire=True, interval=True, early_items=items, first_round=True,
        workers=workers,
    )
    catalog = _project(raw, output / "views", truth, vault, weights_sha256, report)
    require(
        integrity.sha256_file(items / "items.safetensors") == weights_sha256
        and integrity.sha256_file(events) == events_sha256
        and integrity.sha256_file(items / "fit.json") == fit_sha256
        and integrity.sha256_file(evidence) == evidence_sha256
        and document(evidence) == report
        and _authority(trust) == release,
        "处理期间输入、授权证明或代码已改变",
    )
    # 仅保存保护端重验所需来源。不会把标签库位置或文件摘要写入研究者可见的目录。
    private = dict(
        release=release,
        source_sha256=events_sha256,
        frozen_sha256=weights_sha256,
        fit_sha256=fit_sha256,
        weekly_sha256=integrity.sha256_file(raw),
        evidence_sha256=digest,
        evidence_file_sha256=evidence_sha256,
        catalog_sha256=hashlib.sha256(canonical(catalog)).hexdigest(),
        backfilled=[dict(source_index=len(yambda.FIELDS), action="dropped")],
        split_source="adapter",
        split_version="yambda/split/v1",
        contract_version="1.1",
        schema_version="panel-2",
        truth_sha256={
            anchor: hashlib.sha256(
                canonical(dict(panel=manifest(truth / anchor), vault=manifest(vault / anchor)))
            ).hexdigest()
            for anchor in INFERENCE_ENDS
        },
    )
    save(scratch / "provenance.json", private)
    save(output / "coverage.json", report)
    save(output / "catalog.json", catalog)
    for root in (truth, vault, output, scratch):
        _freeze(root)
    return private["catalog_sha256"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trust", "events", "items", "evidence", "output", "truth", "vault", "scratch"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("events-sha256", "weights-sha256", "fit-sha256", "evidence-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--workers", type=int, default=1, help="周表汇总线程数，1 至 16")
    args = parser.parse_args(argv)
    previous = os.umask(0o077)
    try:
        digest = prepare(**vars(args))
    finally:
        os.umask(previous)
    print(
        json.dumps(dict(catalog_sha256=digest, registrable=False, training_authorized=False), sort_keys=True)
    )


if __name__ == "__main__":
    main()
