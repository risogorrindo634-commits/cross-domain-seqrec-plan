"""神经网络和独立的树基线共用的三窗输入检查。这里不加载计算后端。"""

from model.errors import ModelError
from panel_io.repertoire import (
    BASE, GROUP, INTERVAL_GROUP, INTERVAL_WIDTH, TASKS, TRAIN_ENDS, WIDTH, WINDOWS,
)

INTERVAL_MODES = ("masked", "fine", "ties", "boundary", "count", "qualified")


def check_repertoire(meta, mode, direct="off"):
    if direct != "off" and (mode != "observed" or direct not in INTERVAL_MODES):
        raise ModelError("01 §3：播放时距需要已登记的复听分支")
    if mode == "off":
        return
    if (
        mode not in ("baseline", "observed")
        or meta.dataset not in ("yambda_5b", "yambda_500m")
        or WINDOWS.get(meta.anchor) != meta.feature_end
        or meta.feature_start != meta.feature_end - 11
        or meta.n_periods != 12
        or meta.period_unit != "week"
        or meta.static
        or meta.fitted
        or meta.backfilled
        or len(meta.columns) != (WIDTH if direct == "off" else INTERVAL_WIDTH)
    ):
        raise ModelError("01 §3、§8：复听仅使用登记的早期十二周 Yambda 面板")
    weekly = ("活跃",) * 5 + ("反馈",) * 4 + ("比例", "比例", "时长", "间隔", "比例")
    for i, c in enumerate(meta.columns):
        group = (
            weekly[i % 14]
            if i < 56
            else "周内日序列"
            if i < 77
            else "会话"
            if i < BASE
            else GROUP
            if i < WIDTH
            else INTERVAL_GROUP
        )
        transform = "none" if 14 <= i < 56 else "log1p"
        if (c.name, c.kind, c.transform, c.group) != (
            f"c_{i:03}",
            "numeric",
            transform,
            group,
        ):
            raise ModelError(f"01 §3：复听面板第 {i} 列的名称、类型、变换或分组错误")


def check_windows(metas):
    """四周任务和首周静默各自按真实观察长度登记。"""
    if [(m.anchor, m.feature_end) for m in metas] != list(TRAIN_ENDS.items()):
        raise ModelError("01 §8、§9：阈值训练只使用按时间排列的早期三窗")
    for meta in metas:
        for name in TASKS:
            start = meta.feature_end + 1
            end = start if name == "silent_1w" else start + 3
            spec = meta.tasks.get(name)
            if spec is None or (
                spec.label_start,
                spec.label_end,
                spec.available_at,
            ) != (start, end, end):
                raise ModelError("01 §8、§9：阈值任务的标签起止周或可用日期不一致")
