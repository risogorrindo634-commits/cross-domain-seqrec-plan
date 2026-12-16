"""从稀疏周表构建 12 周面板，完整校验后导出相互隔离的视图。"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from adapters import session
from panel_io import repertoire, taste
from panel_io.session import group as session_group
from adapters.intraweek import DAILY, SESSIONS
from adapters.listens import EVENTS, checked_items
from panel_io.listens import CARDINALITIES, BASE
from adapters.layout import JOINT_ANCHORS, LAYOUTS, VK
from adapters.yambda import FIELDS, WEEKS
from panel_io.bridge import VK_CLUSTERS, VK_CLUSTER_GROUP
from panel_io.tables import canonical_user_digest
from panel_io.views import export_view, manifest

TASK = "drop_50"
ANCHORS = {"A01": 11, "A02": 19, "A03": 27}
WIDTH = len(FIELDS)
GROUPS = ["活跃"] * 5 + ["反馈"] * 4 + ["比例", "比例", "时长", "间隔", "比例"]


def within_bridge_user_range(users):
    """01 §2 规定桥数据覆盖的规模。小样本仍可用于结构验证和开发。"""
    return 100_000 <= users <= 5_000_000


def split_of(uid, domain="yambda"):
    digest = hashlib.blake2b(("/".join((domain, "split", "v1|" + uid))).encode(), digest_size=8).digest()
    return "test" if int.from_bytes(digest, "big") % 5 == 0 else "train"


def target(q, e):
    """最近四周包含锚点。必须下降超过一半，未来四周不完整时不能判为流失。"""
    if q.shape[1] < e + 5:
        raise ValueError("01 §8：标签观察期未结束")
    h, f = q[:, e - 3 : e + 1].sum(1), q[:, e + 1 : e + 5].sum(1)
    return pd.array(np.where(h < 20, np.nan, 2 * f < h), dtype="Int8")


def auxiliary_targets(qualified, days, e):
    """01 §8：限定为主任务人群。分别监督短期中断、收听覆盖面、重度衰退。"""
    if qualified.shape[1] < e + 5 or days.shape != (*qualified.shape, 7):
        raise ValueError("01 §8：辅助任务需要完整的四周观察期和逐日有效收听量")
    past = slice(e - 3, e + 1)
    future = slice(e + 1, e + 5)
    h = qualified[:, past].sum(1)
    active = (days > 0).sum(2)
    outcomes = {
        "silent_1w": qualified[:, e + 1] == 0,
        "drop_days_50": 2 * active[:, future].sum(1) < active[:, past].sum(1),
        "drop_75": 4 * qualified[:, future].sum(1) < h,
    }
    return {k: pd.array(np.where(h < 20, np.nan, v), dtype="Int8") for k, v in outcomes.items()}


def features(data):
    """各列原值和仅在窗口内回看的四周均值、标准差、最大值。缺席期输出零。"""
    present = data[:, :, 0] > 0
    x = np.log1p(data)
    parts = [x]
    for fn in (np.mean, np.std, np.max):
        parts.append(
            np.stack([fn(x[:, max(0, i - 3) : i + 1], axis=1) for i in range(x.shape[1])], axis=1)
        )
    return np.concatenate(parts, axis=2) * present[:, :, None], present


def users_per_part(path, limit=4096):
    """不拆开用户。周表保留原始顺序，写出的不透明编号定长以维持字典序。"""
    pending = pd.DataFrame()
    last = -1
    for record in pq.ParquetFile(path).iter_batches(batch_size=65536):
        frame = pd.concat([pending, record.to_pandas()], ignore_index=True)
        if not frame.uid.is_monotonic_increasing or not frame.week.between(0, WEEKS - 1).all():
            raise ValueError("01 §6：用户顺序或周号错误")
        keys = frame.uid.unique()
        cut = ((len(keys) - 1) // limit) * limit
        for i in range(0, cut, limit):
            lo, hi = frame.uid.searchsorted([keys[i], keys[i + limit]])
            if keys[i] <= last:
                raise ValueError("01 §6：分片用户乱序")
            last = keys[i + limit - 1]
            yield frame.iloc[lo:hi]
        pending = frame.iloc[frame.uid.searchsorted(keys[cut]) :].copy()
    if not pending.empty:
        yield pending


def mask_monthly(raw, e):
    """每四周末发布整月事件总量并回填。三锚点统一剔除这列，避免跨窗列定义变化。"""
    weeks = np.arange(e - 11, e + 1)
    release = weeks // 4 * 4 + 3
    monthly = raw[:, :24, 0].reshape(len(raw), 6, 4).sum(2)
    source = np.concatenate([raw[:, weeks], monthly[:, weeks // 4, None]], axis=2)
    # 月中锚点所见的原始值确实含有未来事件。先剔除再做滚动统计。
    if np.any(release > e) and source.shape[2] != 19:
        raise ValueError("01 §3.1：金丝雀列位置与登记不一致")
    return np.delete(source, 18, axis=2)


def training_parts(path, clusters, extra):
    """保留原桶完整切分，额外两桶仅补充训练用户。只读到 B01 标签截止周。"""
    from adapters.vk import cohort

    if len(extra) != 2:
        raise ValueError("06 §3.2：扩样需要两个额外用户桶")
    blocks = []
    for bucket, (source, frozen) in enumerate([(path, clusters), *extra]):
        if frozen.read_bytes() != clusters.read_bytes():
            raise ValueError("01 §9：扩样时长簇不一致")
        for frame in users_per_part(source):
            ids = frame.uid.unique()
            if not cohort(ids, bucket).all():
                raise ValueError("06 §3.2：扩样周表混桶或顺序错误")
            kept = frame.loc[frame.week <= 15]
            if bucket:
                train = [i for i in ids if split_of(f"u{int(i):010}", "vk") == "train"]
                kept = kept.loc[kept.uid.isin(train)]
            if not kept.empty:
                blocks.append(kept)
    # 01 §6：哈希桶内有序不能保证全局有序。按用户分片，避免跨片切断历史。
    combined = pd.concat(blocks, ignore_index=True).sort_values(["uid", "week"])
    keys = combined.uid.unique()
    offsets = combined.uid.searchsorted(keys[::4096]).tolist() + [len(combined)]
    for start, end in zip(offsets, offsets[1:]):
        yield combined.iloc[start:end]



def build(path, root, scale, clusters=None, *, holdout=False, neural=False, extra=None,
          confirm=False, detail=None, joint=False, development=False):
    directions = detail == "taste"
    if directions and (scale != "5b" or not joint):
        raise ValueError("01 §3、§9：早期曲目须用首窗末冻结的 5b 联合面板")
    interval = detail == "interval" or directions
    profile = detail == "repertoire" or interval
    if development and not (profile and joint and scale in ("500m", "5b")):
        raise ValueError("01 §8：单独的训练侧留出视图仅用于早期三窗复听面板")
    if joint and (scale not in ("500m", "5b") or (detail not in ("session", "listens", "behavior") and not profile)):
        raise ValueError("01 §3：联合训练需要 Yambda 500m 或 5b 的日序列与会话周表")
    if scale == "5b" and not joint:
        raise ValueError("01 §3：5b 周表请用 --joint 导出已登记的多窗视图")
    if not joint and detail is not None and (
            scale != "500m" or detail not in ("daily", "session", "listens", "behavior")):
        raise ValueError("01 §3：周内细分仅支持 Yambda 500m 日序列、会话或收听事件")
    additional = DAILY if detail else ()
    if profile or detail in ("session", "listens", "behavior"):
        additional += SESSIONS
    if profile:
        # 日级复听需 28 天回看，时距只需要同一周。两部分的左边界不同。
        history = slice(len(additional), len(additional) + len(repertoire.FIELDS))
        additional += repertoire.FIELDS
        if interval:
            additional += repertoire.INTERVAL_FIELDS
    if detail == "behavior":
        additional += session.FIELDS
    enums = []
    if detail == "listens":
        additional += EVENTS
        enums = [dict(name=f"c_{i:03}", kind="enum", group="曲目", n_values=m)
                 for i, m in enumerate(CARDINALITIES, start=4 * WIDTH + len(additional))]
    # 曲目均值可为负，覆盖率也保留原值。其他周内明细仍统一按非负量取对数。
    logged = len(additional)
    if directions:
        additional += taste.FIELDS
    if confirm and (not holdout or neural or scale != "vk"):
        raise ValueError("01 §8：桶 3 确认只允许独立的 VK 复核视图")
    if extra is not None and (scale != "vk" or holdout or neural):
        raise ValueError("01 §8：扩样只用于 VK 训练开发")
    if neural and not holdout:
        raise ValueError("06 §3.2：纯网络独立用户只能生成复核视图")
    layout = LAYOUTS[scale]
    if holdout and layout != VK:
        raise ValueError("06 §3.2：当前独立用户复核仅登记 VK")
    anchors = {"B03": 21} if holdout else layout.anchors
    if joint:
        anchors = repertoire.WINDOWS if profile else JOINT_ANCHORS
    if extra is not None:
        anchors = {"B01": 11}
    fields, groups, weeks = FIELDS, GROUPS, repertoire.WEEKS if profile else WEEKS
    fitted = []
    if directions:
        from adapters.taste import check as check_taste, read_record

        ref, expected = read_record(path)
        fitted = [ref]
        played = np.zeros(weeks, dtype=np.int64)
    if layout == VK:
        from adapters.vk import FIELDS as vk_fields, cohort

        fields, weeks = vk_fields, 26
        groups = ["活跃"] * 3 + ["反馈"] * 6 + ["时长"] * 5 + [VK_CLUSTER_GROUP] * 4
        if clusters is None:
            raise ValueError("01 §9：需要冻结簇定义")
        info = json.loads(clusters.read_text())
        if info["max_period"] != 11 or len(info["centers"]) != 4:
            raise ValueError("01 §9：时长簇截止期或数量不符")
        fitted = [
            dict(
                name=VK_CLUSTERS,
                max_period=11,
                sha256=hashlib.sha256(clusters.read_bytes()).hexdigest(),
            )
        ]
    width = len(fields)
    root.mkdir(parents=True, exist_ok=False)
    columns = [f"c_{i:03}" for i in range(4 * width + len(additional))]
    labels = {a: [] for a in anchors}
    for a in anchors:
        (root / "full" / a / "features").mkdir(parents=True)
    parts = users_per_part(path) if extra is None else training_parts(path, clusters, extra)
    seen_weeks = set()
    for part, frame in enumerate(parts):
        if confirm or joint:
            seen_weeks.update(frame.week.unique())
        if frame.duplicated(["uid", "week"]).any():
            raise ValueError("01 §6：同一用户同一周重现")
        if not frame.week.between(0, weeks - 1).all():
            raise ValueError("01 §3：周号越界")
        idx, ids = pd.factorize(frame.uid, sort=True)
        bucket = 3 if confirm else (2 if neural else int(holdout))
        if layout == VK and extra is None and not cohort(np.asarray(ids), bucket).all():
            raise ValueError("06 §3.2：周表混入未登记的用户桶")
        users = [f"u{int(i):010}" for i in ids]
        raw = np.zeros((len(ids), weeks, width), dtype=np.float32)
        raw[idx, frame.week.to_numpy()] = frame[list(fields)].to_numpy()
        if additional:
            values = frame[list(additional)].to_numpy(dtype=np.float32)
            totals = values[:, :len(DAILY)].reshape(len(frame), 3, 7).sum(2)
            if (not np.isfinite(values).all() or (values[:, :logged] < 0).any()
                    or not np.allclose(totals, frame[["listens", "qualified", "seconds"]], rtol=1e-6)):
                raise ValueError("01 §3：周内明细非法或与周汇总不符")
            if profile:
                from adapters.repertoire import check

                past = frame.week.to_numpy() <= repertoire.LAST_FEATURE
                check(values[past, history], values[past, 7:14])
                if values[~past, history.start:].any():
                    raise ValueError("01 §3：标签期不能发布复听特征")
                if interval:
                    from adapters.interval import check as check_interval

                    check_interval(
                        values[past, history.stop:logged], frame.listens.to_numpy()[past],
                        frame.qualified.to_numpy()[past], frame.sessions.to_numpy()[past],
                        organic_qualified=values[past, history][:, 1::7].sum(1),
                    )
                if directions:
                    np.add.at(played, frame.week.to_numpy(), frame.listens.to_numpy().astype(np.int64))
                    check_taste(values[past, logged:], frame.week.to_numpy()[past],
                                frame.listens.to_numpy()[past], frame.qualified.to_numpy()[past])
            within = np.zeros((len(ids), weeks, len(additional)), dtype=np.float32)
            within[idx, frame.week.to_numpy()] = values
        if enums:
            items = np.empty((len(ids), weeks, len(enums)), dtype=np.int32)
            items[:] = CARDINALITIES
            items[idx, frame.week.to_numpy()] = checked_items(frame)
        for a, e in anchors.items():
            # 锚点之前从未出现的用户不能靠未来事件进入特征表。
            keep = raw[:, : e + 1, 0].sum(1) > 0
            u = np.asarray(users)[keep]
            y = target(raw[keep, :, 2], e)
            aux = {}
            if joint and (a in repertoire.TRAIN_ENDS if profile else e != layout.ends[2]):
                aux = auxiliary_targets(raw[keep, :, 2], within[keep, :, 7:14], e)
                if profile:
                    from adapters.ordinal import thresholds

                    aux.update(thresholds(raw[keep, :, 2], e))
            labels[a].append(
                pd.DataFrame(
                    dict(
                        user_id=u,
                        split=[split_of(i, "vk" if layout == VK else "yambda") for i in u],
                        drop_50=y,
                        **aux,
                    )
                )
            )
            f, present = features(
                mask_monthly(raw[keep], e) if layout == VK else raw[keep, e - 11 : e + 1]
            )
            if additional:
                # 和主干共用观察边界，保留原列位置及滚动统计定义。
                daily = within[keep, e - 11 : e + 1]
                np.log1p(daily[:, :, :logged], out=daily[:, :, :logged])
                if profile:
                    # 每个滑窗各自屏蔽前四周，避免 28 日回看跨过本窗的左边界。
                    daily[:, :4, history] = 0
                f = np.concatenate((f, daily), axis=2)
            if detail == "behavior":
                session.mask_lags(f[:, :, BASE:])
            x = pd.DataFrame(f.reshape(-1, len(columns)), columns=columns)
            if enums:
                tracks = items[keep, e - 11 : e + 1].reshape(-1, len(enums))
                x = pd.concat([x, pd.DataFrame(tracks, columns=[c["name"] for c in enums])], axis=1)
            x.insert(0, "present", present.ravel().astype("int8"))
            x.insert(0, "period", np.tile(np.arange(12, dtype="int16"), len(u)))
            x.insert(0, "user_id", np.repeat(u, 12))
            x.to_parquet(root / "full" / a / "features" / f"part-{part:05}.parquet", index=False)
    if (confirm or joint) and seen_weeks != set(range(weeks)):
        raise ValueError("01 §8：周表不完整，不能把未观察周当成无事件")
    summary = {}
    if directions and played[:len(expected)].tolist() != expected:
        raise ValueError("01 §9：周表首窗收听量与曲目冻结记录不符")
    for a, e in anchors.items():
        d = root / "full" / a
        lab = pd.concat(labels[a], ignore_index=True)
        lab.to_parquet(d / "labels.parquet", index=False)
        listed = lab.loc[(lab.split == "test") & lab[TASK].notna(), ["user_id"]]
        (d / "eval_users").mkdir()
        listed.to_parquet(d / "eval_users" / f"{TASK}.parquet", index=False)
        spec = dict(
            file=f"eval_users/{TASK}.parquet",
            source="all_test_labeled",
            n=len(listed),
            excluded=0,
            excluded_positives=0,
            sha256=canonical_user_digest(listed.user_id),
        )
        task = dict(
            name=TASK,
            label_start=e + 1,
            label_end=e + 4,
            available_at=e + 4,
            n_population=int(lab[TASK].count()),
            positive_rate=float(lab[TASK].mean()),
            eval_users=spec,
        )
        tasks = [task]
        for name in lab.columns.drop(["user_id", "split", TASK]):
            if not lab[name].notna().equals(lab[TASK].notna()):
                raise ValueError("01 §8：辅助任务与主任务人群不一致")
            # 每个任务单独登记应评清单。首周中断的标签在 e+1 就已知。
            file = f"eval_users/{name}.parquet"
            listed.to_parquet(d / file, index=False)
            end = e + (1 if name == "silent_1w" else 4)
            tasks.append(dict(task, name=name, label_end=end, available_at=end,
                              positive_rate=float(lab[name].mean()), eval_users=dict(spec, file=file)))
        meta = dict(
            contract_version="0.4",
            dataset=layout.dataset,
            anchor=a,
            period_unit="week",
            n_periods=12,
            feature_start=e - 11,
            feature_end=e,
            columns=[
                dict(
                    name=k,
                    kind="numeric",
                    group=taste.GROUP if directions and i >= repertoire.INTERVAL_WIDTH else
                    repertoire.INTERVAL_GROUP if interval and i >= repertoire.WIDTH else
                    repertoire.GROUP if profile and i >= BASE else
                    session_group(i) if detail == "behavior" and i >= BASE else groups[i % width] if i < 4 * width else (
                        "周内日序列" if i < 4 * width + len(DAILY) else ("会话" if i < BASE else "收听事件")
                    ),
                    transform="log1p" if i < width or 4 * width <= i < 4 * width + logged else "none",
                )
                for i, k in enumerate(columns)
            ] + enums,
            static=[],
            tasks=tasks,
            split_source="adapter",
            backfilled=[dict(source_index=18, action="dropped")] if layout == VK else [],
            fitted=fitted,
        )
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        training = a in repertoire.TRAIN_ENDS if profile else e != layout.ends[2]
        dest = root / ("train" if training else "inference") / a
        export_view(d, dest, training=training)
        if development and a == "A02":
            # 训练根目录仍然只有前三窗。单独的评估进程才可挂载含训练标签的 A02。
            export_view(d, root / "development" / a, training=True)
        summary[a] = dict(
            users=len(lab),
            within_bridge_user_range=within_bridge_user_range(len(lab)),
            eligible_train=int(lab.loc[lab.split == "train", TASK].count()),
            eval_users=len(listed),
            digest=spec["sha256"],
        )
        if e == layout.ends[0]:
            summary[a]["train_positive_rate"] = float(lab.loc[lab.split == "train", TASK].mean())
        print(a, summary[a], flush=True)
    (root / "build.json").write_text(
        json.dumps(dict(anchors=summary, files=manifest(root / "full")), indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weekly", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("scale", choices=tuple(LAYOUTS))
    p.add_argument("--clusters", type=Path)
    p.add_argument("--holdout", action="store_true", help="仅生成 VK 独立用户复核面板 B03")
    p.add_argument("--neural", action="store_true", help="仅接受纯网络复核桶")
    p.add_argument("--extra", nargs=2, type=Path, action="append", help="按桶 1、2 顺序各给一对周表与簇文件")
    p.add_argument("--confirm", action="store_true", help="仅生成 B03 桶 3 独立复核面板")
    p.add_argument("--detail", choices=("daily", "session", "listens", "behavior", "repertoire", "interval", "taste"))
    p.add_argument("--joint", action="store_true", help="使用多锚点训练和辅助标签")
    p.add_argument("--development", action="store_true", help="另导出 A02 的复听训练侧评估视图")
    args = p.parse_args()
    build(args.weekly, args.out, args.scale, args.clusters, holdout=args.holdout,
          neural=args.neural, extra=args.extra, confirm=args.confirm, detail=args.detail, joint=args.joint,
          development=args.development)
