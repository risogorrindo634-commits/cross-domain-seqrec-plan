"""神经网络和独立的树基线共用的复听输入检查。可见锚点由受保护面板定义。"""

from model.errors import ModelError
from panel_io import taste as item_layout
from panel_io.bridge import YAMBDA_EVENTS
from panel_io.listens import check_base_layout
from panel_io.repertoire import (
    BASE, GROUP, INTERVAL_GROUP, INTERVAL_WIDTH, TASKS, TRAIN_ENDS, WIDTH, WINDOWS,
)

INTERVAL_MODES = ("masked", "fine", "ties", "boundary", "count", "qualified")
# 七天辅助监督是前缀计数的八个严格阈值。零次已由 silent_1w 表示，不重复登记。
WEEK_THRESHOLDS = tuple(f"partial_07_{k:02}" for k in range(1, 9))
WEEK_TASKS = TASKS + WEEK_THRESHOLDS
WEEK_MODES = ("auxiliary", "marginal", "conditional")
PROJECTIONS = (TASKS[:1], TASKS[:4], TASKS, WEEK_TASKS)
DEVELOPMENT_ENDS = tuple(item_layout.DEVELOPMENT["train"])


def label_weeks(name):
    """01 §9：只有第一周结束就可揭晓的任务记为一周。"""
    return 1 if name == "silent_1w" or name in WEEK_THRESHOLDS else 4


def check_week_order(reader):
    """01 §8：复用账本已打开的训练视图，先查嵌套，再查同一阈值下的跨期约束。"""
    reader.check_label_order((1, *range(len(TASKS), len(WEEK_TASKS))))
    # F7 ≤ F28。若四周总量仍小于 kH/16，首周也一定小于同一阈值。
    for k, name in ((2, "ratio_02"), (4, "drop_75"), (6, "ratio_06"), (7, "ratio_07"), (8, "drop_50")):
        reader.check_label_order((TASKS.index(name), len(TASKS) + k - 1))


def _check_development(meta, role):
    """01 §5、§9：按调用方给定的角色检查投影，不扩大旧适配器可读取的范围。"""
    if meta.backfilled:
        raise ModelError("01 §3：复听开发视图不能含回填列")
    try:
        item_layout.check_development(meta, role)
    except ValueError as exc:
        raise ModelError(str(exc)) from exc


def check_repertoire(meta, mode, direct="off", taste="off", *, role=None):
    if taste != "off" and (taste not in item_layout.MODES or direct != "fine"):
        raise ModelError("01 §3：早期曲目需要完整的播放时距和登记过的方向模式")
    if direct != "off" and (mode != "observed" or direct not in INTERVAL_MODES):
        raise ModelError("01 §3：播放时距需要已登记的复听分支")
    if mode == "off":
        return
    # 旧树入口不传角色，继续只认 WINDOWS。五窗开发投影的列、曲目冻结与时间边界
    # 均由准备端的同一份检查定义，不能用列数或锚点名称单独放行。
    if role is not None and taste != "off" and item_layout.is_development_layout(meta):
        _check_development(meta, role)
        return
    width = WIDTH if direct == "off" else INTERVAL_WIDTH
    if taste != "off":
        width = item_layout.WIDTH
    if (
        mode not in ("baseline", "observed")
        or meta.dataset not in YAMBDA_EVENTS
        or WINDOWS.get(meta.anchor) != meta.feature_end
        or meta.feature_start != meta.feature_end - 11
        or meta.n_periods != 12
        or meta.period_unit != "week"
        or meta.static
        or (taste == "off" and meta.fitted)
        or meta.backfilled
        or len(meta.columns) != width
    ):
        raise ModelError("01 §3、§8：复听仅使用登记的早期十二周 Yambda 面板")
    try:
        check_base_layout(meta)
        if taste != "off":
            item_layout.check_frozen(meta)
    except ValueError as exc:
        raise ModelError(str(exc)) from exc
    for i, c in enumerate(meta.columns[BASE:INTERVAL_WIDTH], BASE):
        group = GROUP if i < WIDTH else INTERVAL_GROUP
        if (c.name, c.kind, c.transform, c.group) != (
            f"c_{i:03}",
            "numeric",
            "log1p",
            group,
        ):
            raise ModelError(f"01 §3：复听面板第 {i} 列的名称、类型、变换或分组错误")


def check_windows(metas, *, tasks=TASKS, train_ends=()):
    """四周任务和首周静默各自按真实观察长度登记。"""
    if train_ends == DEVELOPMENT_ENDS:
        if tasks != TASKS[:1] or tuple(m.feature_end for m in metas) != train_ends:
            raise ModelError("01 §8、§9：五窗开发投影须按顺序提供全部训练窗和唯一主任务")
        for meta in metas:
            _check_development(meta, "train")
    elif train_ends:
        if (tuple(m.feature_end for m in metas) != train_ends or tasks not in PROJECTIONS
                or any(WINDOWS.get(m.anchor) != m.feature_end or set(m.tasks) != set(tasks) for m in metas)):
            raise ModelError("01 §8、§9：训练锚点或可见任务与登记不符，须由准备端投影实际监督列")
    elif tasks != TASKS or [(m.anchor, m.feature_end) for m in metas] != list(TRAIN_ENDS.items()):
        raise ModelError("01 §8、§9：阈值训练只使用按时间排列的早期三窗")
    for meta in metas:
        for name in tasks:
            start = meta.feature_end + 1
            end = meta.feature_end + label_weeks(name)
            spec = meta.tasks.get(name)
            if spec is None or (
                spec.label_start,
                spec.label_end,
                spec.available_at,
            ) != (start, end, end):
                raise ModelError("01 §8、§9：阈值任务的标签起止周或可用日期不一致")


def check_forecast(meta, tasks, train_ends, usage):
    """01 §9：逐一核对完整训练来源，不允许通过改写最大截止期匹配后续推理窗。"""
    if not train_ends or tasks not in PROJECTIONS or meta.feature_end < train_ends[-1] + 4:
        raise ModelError("01 §9：推理窗必须经登记且晚于训练窗，全部监督必须已揭晓")
    development = train_ends == DEVELOPMENT_ENDS
    if development:
        if tasks != TASKS[:1]:
            raise ModelError("01 §9：五窗开发投影只登记了主任务")
        _check_development(meta, "inference")
    elif WINDOWS.get(meta.anchor) != meta.feature_end:
        raise ModelError("01 §9：早期复听推理窗与登记不符")
    spec = meta.tasks.get(TASKS[0])
    if (spec is None or spec.label_start != meta.feature_end + 1 or spec.label_end != meta.feature_end + 4
            or spec.available_at < spec.label_end):
        raise ModelError("01 §8、§9：推理主任务须覆盖其后四周且可用期不得早于标签结束")
    if (not isinstance(usage, list)
            or not all(isinstance(row, dict) and type(row.get("cutoff")) is int for row in usage)):
        raise ModelError("01 §9：复听预测需要逐项登记的整数截止期")
    expected = []
    for end in train_ends:
        # 只从登记数据集中匹配窗口。不能将本期借名为旧窗，也不复用其他域的同名用户。
        if development:
            # 每期可以采用准备端登记的别名或 W 周号，但特征与监督必须指向同一物理面板。
            names = (*item_layout.DEVELOPMENT["train"][end], f"W{end}")
            anchors = [name for name in names if any(
                row.get("panel") == f"{meta.dataset}/{name}" for row in usage
            )]
        else:
            anchors = [anchor for anchor, week in WINDOWS.items() if week == end]
        if len(anchors) != 1:
            raise ModelError("01 §9：训练末周未登记或存在多个锚点，不能推断来源")
        source = dict(dataset=meta.dataset, panel=f"{meta.dataset}/{anchors[0]}")
        expected.append(dict(source, use="norm_stats", reads="features", cutoff=end))
        for name in tasks:
            available = end + label_weeks(name)
            expected.append(dict(source, use="finetune", reads=f"labels:{name}", cutoff=available, split="train"))
    if len(usage) != len(expected) or any(usage.count(item) != 1 for item in expected):
        raise ModelError("01 §9：复听预测的训练窗口、任务或截止期与登记不一致")
