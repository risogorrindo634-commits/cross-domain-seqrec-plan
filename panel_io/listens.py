"""收听事件列的固定布局，训练和准备端共用，避免曲目编码错位。"""

from panel_io.bridge import YAMBDA_EVENTS

SLOTS = 12
BASE = 85
CHANNELS = 5
NUMERIC = BASE + CHANNELS * SLOTS
# 两个互素余数共同标识曲目。固定映射不使用未来曲目清单或频率。
MODULI = (65521, 65519)
CARDINALITIES = tuple(m for m in MODULI for _ in range(SLOTS))


def check_base_layout(meta):
    """基础八十五列的语义固定，树展开与神经网络都按列位置取数。"""
    if len(meta.columns) < BASE:
        raise ValueError("01 §3：缺少基础会话列")
    weekly = ("活跃",) * 5 + ("反馈",) * 4 + ("比例", "比例", "时长", "间隔", "比例")
    for i, col in enumerate(meta.columns[:BASE]):
        group = weekly[i % 14] if i < 56 else "周内日序列" if i < 77 else "会话"
        transform = "none" if 14 <= i < 56 else "log1p"
        if (col.name, col.kind, col.group, col.transform) != (f"c_{i:03}", "numeric", group, transform):
            scope = "逐日行为" if 56 <= i < 77 else "会话基础"
            raise ValueError(f"01 §3：{scope}列 {i} 的名称、类型、变换或分组错误")


def check_event_layout(meta, task):
    """校验训练和预测的布局，禁止误把普通枚举列解释成共享曲目编号。"""
    check_base_layout(meta)
    cols = meta.columns
    if (
        meta.dataset not in YAMBDA_EVENTS
        or task != "drop_50"
        or meta.period_unit != "week"
        or meta.n_periods != 12
        or len(cols) != NUMERIC + len(CARDINALITIES)
        or any(c.name != f"c_{i:03}" for i, c in enumerate(cols[BASE:], BASE))
        or any(
            (c.kind, c.group, c.transform) != ("numeric", "收听事件", "log1p")
            for c in cols[BASE:NUMERIC]
        )
        or any((c.kind, c.group) != ("enum", "曲目") for c in cols[NUMERIC:])
        or tuple(c.n_values for c in cols[NUMERIC:]) != CARDINALITIES
    ):
        raise ValueError("01 §3、§6：收听事件或曲目枚举布局不匹配")
