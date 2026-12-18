"""01 §3、§9。旧复听面板与首轮开发投影分别校验窗口，共用首窗冻结的曲目坐标系。"""

from panel_io import repertoire
from panel_io.bridge import YAMBDA_LARGE
from panel_io.item_context import DIM
from panel_io.listens import BASE, check_base_layout
from panel_io.repertoire import INTERVAL_WIDTH, TRAIN_ENDS, WINDOWS

END = TRAIN_ENDS["A01"]
GROUP = "早期曲目"
FIELDS = (
    *(f"taste_{scope}_{i:02}" for scope in ("all", "qualified") for i in range(DIM)),
    "known_ratio", "qualified_known_ratio", "known_qualified_ratio",
)
WIDTH = INTERVAL_WIDTH + len(FIELDS)
MODES = ("masked", "quality", "all", "coverage")

# 01§2.1、02§5：独立服务只接受已登记的开发窗。不能扩展旧 WINDOWS，
# 它同时决定旧适配器可读取的最后一周。交付端不依赖宿主 rsi，由测试核对两侧排布。
DEVELOPMENT = {
    "train": {11: ("A01",), 13: ("R13",), 15: ("R15",), 17: ("R17",), 19: ("A02",)},
    "inference": {23: ("J1",), 27: ("J2", "A03")},
}


def is_development_layout(meta):
    """不能靠删除最后一组的分组名跳过坐标校验。"""
    return (meta.contract_version == "1.1" and meta.dataset == YAMBDA_LARGE
            and (len(meta.columns) == WIDTH or any(c.group == GROUP for c in meta.columns)))


def check_development(meta, role):
    """01§5、§9：角色由调用入口给定，不能由面板自报。单个视图不决定整轮排布。"""
    e = meta.feature_end
    aliases = DEVELOPMENT.get(role, {}).get(e)
    if (not aliases or meta.anchor not in (*aliases, f"W{e}") or meta.dataset != YAMBDA_LARGE
            or meta.contract_version != "1.1" or meta.schema_version != "panel-2"
            or meta.feature_start != e - 11 or meta.n_periods != 12 or meta.period_unit != "week"
            or meta.static or len(meta.columns) != WIDTH or set(meta.tasks) != {"drop_50"}):
        raise ValueError("01§3、§5、02§5：首轮开发视图的角色、时间窗、版本或列布局不符")
    task = meta.tasks["drop_50"]
    if (task.label_start != e + 1 or task.label_end != e + 4 or task.available_at < task.label_end
            or (role == "train" and task.available_at > min(DEVELOPMENT["inference"]))):
        raise ValueError("01§2.1、§9：首轮四周目标或监督可用期不符")
    check_base_layout(meta)
    for i, c in enumerate(meta.columns[BASE:INTERVAL_WIDTH], BASE):
        group = repertoire.GROUP if i < repertoire.WIDTH else repertoire.INTERVAL_GROUP
        if (c.name, c.kind, c.transform, c.group) != (f"c_{i:03}", "numeric", "log1p", group):
            raise ValueError(f"01§3、§5：首轮复听或时距布局第 {i} 列不符")
    if any(any(value is not None for value in (c.n_values, c.window, c.reveal_lag, c.negatives))
           for c in meta.columns):
        raise ValueError("01§5：首轮数值列不能携带枚举或历史标签定义")
    return _coordinates(meta)


def check_digest(value):
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError("01 §9：早期曲目需要冻结权重的十六进制 SHA-256 摘要")
    return value


def check_frozen(meta):
    """列名相同但方向不同的两套向量不能在多窗训练、推理或独立对照间替换。"""
    if meta.contract_version == "1.1":
        # 指纹只核对结构与坐标。实际挂载还要用请求的角色核对，不能用末周替代授权。
        role = "train" if meta.feature_end in DEVELOPMENT["train"] else "inference"
        return check_development(meta, role)
    if (
        meta.dataset != YAMBDA_LARGE or WINDOWS.get(meta.anchor) != meta.feature_end
        or meta.n_periods != 12 or meta.period_unit != "week"
        or meta.feature_start != meta.feature_end - 11
        or len(meta.columns) != WIDTH
    ):
        raise ValueError("01 §3、§9：早期曲目只用于同一首窗词表下的 5b 十二周面板")
    return _coordinates(meta)


def _coordinates(meta):
    if len(meta.fitted) != 1:
        raise ValueError("01 §9：早期曲目须有且仅有一份冻结向量")
    ref = meta.fitted[0]
    if ref.name != "item_context" or ref.max_period != END or ref.max_period > meta.feature_end:
        raise ValueError("01 §9：三窗和下一窗均须使用首窗末冻结的曲目向量")
    for i, c in enumerate(meta.columns[INTERVAL_WIDTH:], INTERVAL_WIDTH):
        if (c.name, c.kind, c.transform, c.group) != (f"c_{i:03}", "numeric", "none", GROUP):
            raise ValueError(f"01 §3：早期曲目第 {i} 列必须保留原方向或覆盖率")
    return check_digest(ref.sha256)
