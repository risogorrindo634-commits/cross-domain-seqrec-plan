"""M9 §5.3、06 §0。把经验与历史分析分开索引，供提议与校验读取。

经验只决定提案需要披露什么、优先复核什么。判定器的门槛和问题目标不读这张表。
没有数值的经验不推测大小，历史方向也不补签成可登记结论。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from rsi.schema import canonical, digest, fields, require, words


VERSION = "1.0"
NOISE_FLOOR = 0.004       # 06§1#1，跨期波动的经验量级，不能代替 02§6 的判定门槛。
CEILING_SAME_CLASS = 0.001  # 06§2#3，只对可见信息与表示不变的同类网络降低搜索顺序。


@dataclass(frozen=True)
class Prior:
    source: str
    topic: str
    note: str
    discouraged: bool = False
    magnitude: float | None = None


# 06 的编号在原文中稳定。第七节用主题区分无编号的四条，不给原文虚构编号。
PRIORS = (
    Prior("06§1#1", "period_noise", "跨期波动通常大于固定读序的种子噪声。", magnitude=NOISE_FLOOR),
    Prior("06§1#2", "internal", "内部增益须在多个时间外锚点复核。"),
    Prior("06§1#3", "saturation", "饱和任务只作健全性检查。"),
    Prior("06§1#4", "prevalence", "头部提升度同时报告正例率。"),
    Prior("06§2#1", "capacity", "强树用足训练行。仅加容量未必拉开差距。", True),
    Prior("06§2#2", "complementarity", "分数互补不能归为单网增益。"),
    Prior("06§2#3", "same_class", "对未改输入表示的同类方案降低优先级。", magnitude=CEILING_SAME_CLASS),
    Prior("06§3#1", "decay", "峰值学习率保持更久可能提前过拟合。"),
    Prior("06§3#2", "epoch", "测试集挑轮数会夸大收益。"),
    Prior("06§3#3", "regression", "单周期数值目标与多周期任务可能错位。", True),
    Prior("06§3#4", "pooling", "已试读出和池化微调没有稳定增益。", True),
    Prior("06§4#1", "shift", "预训练与微调人群偏移时复核输入统计量。"),
    Prior("06§4#2", "position", "全时段统一估计可能掩盖位置差异。"),
    Prior("06§4#3", "transform", "重复对数变换损失分辨率。"),
    Prior("06§5#1", "auxiliary", "分箱辅助监督曾在时间外失效，须拆分验证。"),
    Prior("06§5#2", "population", "核对特征和有标签人群的差异。"),
    Prior("06§5#3", "unknown", "历史未知与负例分开，单独消融其贡献。"),
    Prior("06§6#1", "calendar_leak", "按预测时点检查跨粒度字段的可用期。"),
    Prior("06§6#2", "repeated", "检查原始数据整期重复。"),
    Prior("06§6#3", "drift", "标记数据源定义变化。"),
    Prior("06§6#4", "seasonality", "检查日历位置造成的跨期波动。"),
    Prior("06§6#5", "enum", "排查数字编码枚举形成的尖峰。"),
    Prior("06§6#6", "wide", "宽表训练需要校验分块和峰值显存。"),
    Prior("06§7", "readout_only", "仅改读出、池化或批归一化。", True),
    Prior("06§7", "schedule_only", "仅延长训练或改学习率计划。", True),
    Prior("06§7", "internal_only", "只做内部验证的标签工程。", True),
    Prior("06§7", "next_value", "下一周期数值回归预训练。", True),
)


# 历史来源只放可定位的分析编号和方向。数字由 seed_history 依据输入快照另行核对。
REVIEW = "doc/2026-12-17阶段总结.md§4"
HISTORY = {
    "preserve": ("multiple_windows", "intervals", "item_quality", "batch_recipe"),
    "isolate": ("moe", "supervision", "ema", "seven_day"),
    "defer": ("adversarial_date", "masked_weeks", "feature_cross", "column_stack",
              "daily_item_pretrain", "pair_ranking", "daily_ssl", "relisten", "session_depth", "other_users"),
}


@dataclass(frozen=True)
class Focus:
    topics: tuple[str, ...]
    same_class: bool
    information: str
    justification: str | None = None


# 04§4：这些是已知提案的来源和消融动机。增加条目不会扩大配方白名单或授权执行。
PWM_FOCUS = {
    "pwm_bundle": Focus(("internal", "capacity", "wide", "unknown"), False,
                        "整体更换跨列和跨期表示，收益无法归因于某个部件。",
                        "逐列堆叠的旧负例仍有效。本次延迟组压缩，限制历史消息通道，同时登记容量差和单因素复核。"),
    "pwm_groups": Focus(("internal", "pooling", "wide"), False,
                        "保留相同语义嵌入和参数量，仅改变同期交互之前保留的组数。",
                        "既有池化负例针对读出。这里让多组进入同期交互并固定读出，单组胜出即不支持延迟压缩。"),
    "pwm_state": Focus(("internal", "same_class", "pooling"), True,
                       "原对照同时改变同期令牌集合、跨期消息来源和每期状态读出，最终任务头相同。",
                       "已有读出变体没有稳定收益。该对照只检验整体替换，不能将差值归因于跨期传递。"),
}
FOCUS = {
    **PWM_FOCUS,
    "use_shortcut": Focus(("internal", "same_class"), True, "关闭捷径，保持输入和任务不变。"),
    "n_bins": Focus(("internal", "position", "transform"), False, "改变数值分段表示，核对小幅变化的分辨率。"),
    "norm_shrink": Focus(("internal", "shift", "position"), False, "改变各历史位置对微调人群统计的收缩。"),
    "moe": Focus(("internal", "capacity", "same_class"), True, "固定主标签和输入，单独开关分群专家。",
                 "既有组合同时更换监督与路由，无法分离专家的贡献。固定监督后在两期分别复核路由。"),
    "supervision": Focus(("internal", "auxiliary", "population"), False,
                         "对齐同一主任务人群和可见历史，拆分单标签、多标签和阈值区间监督。"),
    "seven_day": Focus(("internal", "regression", "auxiliary"), False,
                       "保持主任务和历史输入，分开检验首周档位监督、边际化和条件损失。",
                       "首周是训练期的分类辅助目标，主头直接预测四周风险。单周期回归的负面证据仍保留。"),
    "ema": Focus(("internal", "epoch", "same_class"), True,
                 "固定训练步数与读序，只检验按样本平均的权重是否改善时间外结果。"),
    "item_quality": Focus(("internal", "population", "wide"), False,
                          "物理移除整组曲目方向和覆盖率，同时取消对应拟合产物，复核剩余输入的贡献。"),
}


def _sources(factor: str) -> tuple[Focus, tuple[Prior, ...]]:
    require(type(factor) is str and factor in FOCUS, "06§0：因素未绑定经验来源", "POLICY_BLOCKED")
    focus = FOCUS[factor]
    entries = tuple(p for p in PRIORS if p.topic in focus.topics)
    require(len(entries) == len(focus.topics) and {p.topic for p in entries} == set(focus.topics),
            "06§0：经验索引缺失或重复", "POLICY_BLOCKED")
    return focus, entries


def review(factor: str) -> dict:
    """只认可维护过的引用和解释，不采纳实验卡对先验冲突的自行声明。"""
    focus, entries = _sources(factor)
    refs = [f"{p.source}@{VERSION}" for p in entries]
    conflicts = [f"{p.source}@{VERSION}" for p in entries if p.discouraged]
    if factor in HISTORY["isolate"] or factor in HISTORY["preserve"] or factor in PWM_FOCUS:
        refs.append(REVIEW)
    if conflicts:
        require(type(focus.justification) is str and focus.justification.strip() and REVIEW in refs,
                "06§0、07§4.5：反向提案须说明差异并引用相关历史分析", "POLICY_BLOCKED")
    return dict(conflicts_with=conflicts, justification=focus.justification, cited_analyses=refs)


def validate(factor: str, value: dict) -> None:
    fields(value, "conflicts_with justification cited_analyses")
    words(value["conflicts_with"])
    words(value["cited_analyses"])
    if value["justification"] is not None:
        words([value["justification"]])
    expected = review(factor)
    require(value["conflicts_with"] == expected["conflicts_with"]
            and len(set(value["cited_analyses"])) == len(value["cited_analyses"])
            and set(value["cited_analyses"]) == set(expected["cited_analyses"])
            and value["justification"] == expected["justification"],
            "06§0、07§4.5：提案与因素对应的经验、冲突或引用不符", "POLICY_BLOCKED")


def profile(factor: str) -> dict:
    """相同输入下的优先次序仅供后续提案使用，不能据此取消已登记的对照。"""
    focus, entries = _sources(factor)
    return dict(factor=factor, information=focus.information, same_class=focus.same_class,
                priority="lower" if focus.same_class else "normal", priors_check=review(factor),
                evidence_sha256=digest([VERSION, [asdict(p) for p in entries]]))


def catalog() -> dict:
    return dict(schema_version="m9-priors-v1", version=VERSION, priors=[asdict(p) for p in PRIORS],
                historical_prior=dict(source=REVIEW, **{k: list(v) for k, v in HISTORY.items()}),
                proposals=[profile(k) for k in FOCUS], registrable=False, training_authorized=False)


if __name__ == "__main__":
    print(canonical(catalog()).decode())
