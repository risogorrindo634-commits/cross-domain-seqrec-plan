"""列的清单：模型要按列建参数，所以它得先知道有哪些列、每一列是什么。

M3 的 `PanelNet` 只要两个数（`n_numeric`、`n_periods`），因为它什么都不建模。M4 的输入层
按列建参数（分段线性嵌入一列一组、枚举列一列一张表、列 id 嵌入一列一行），所以要把
`PanelMeta` 里那部分信息摘出来，变成一份不依赖 `panel_io` 的小结构——`model/` 不该在
forward 里再去碰 meta。

`groups` 是跨域共享的语义组表（方案 要改的（二）：按语义组对齐，让主体在两个域里看到可比
的通道）。**这里按名字排序给组编号，只在同一个域里稳。** 两个域要真的对齐，需要一张固定
的全局组表，那是 M7 上 VK 适配器时的事；现在把组名原样写进 `config.json` 和
`train_report.json`，至少让「组表不一样」这件事看得见，而不是悄悄错位。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from model.errors import ModelError

#: 没有声明 `group` 的列归到这一组。空字符串不好读，所以给它一个名字。
NO_GROUP = "(无)"


@dataclass(frozen=True)
class ColumnPlan:
    """一个面板的列清单。字段顺序就是张量里列的顺序，和 `PanelBatch` 一致。

    三类周期列各自成列令牌（token），拼起来是模型的列轴：数值列在前、枚举列居中、
    历史标签列在后。这个顺序是输入契约的一部分，换了顺序权重就对不上，所以写在这里。
    """

    numeric: tuple[str, ...] = ()
    enum: tuple[str, ...] = ()
    enum_n_values: tuple[int, ...] = ()
    hist: tuple[str, ...] = ()
    #: 每类列各自的语义组 id，指向 `groups`
    numeric_group_ids: tuple[int, ...] = ()
    enum_group_ids: tuple[int, ...] = ()
    hist_group_ids: tuple[int, ...] = ()
    #: 组名表，id 就是下标
    groups: tuple[str, ...] = (NO_GROUP,)
    n_static_numeric: int = 0
    static_enum_n_values: tuple[int, ...] = ()
    n_periods: int = 0
    #: 01 §10：逐期状态需要揭晓时延。原先只做窗口末读出的模型不改变序列化格式。
    hist_reveal_lags: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if len(self.enum) != len(self.enum_n_values):
            raise ModelError("枚举列的 n_values 条数和列数对不上")
        for name, ids in (
            ("numeric", self.numeric_group_ids),
            ("enum", self.enum_group_ids),
            ("hist", self.hist_group_ids),
        ):
            cols = getattr(self, name)
            if len(ids) != len(cols):
                raise ModelError(f"{name} 列的组 id 条数（{len(ids)}）和列数（{len(cols)}）对不上")
            bad = [i for i in ids if not 0 <= i < len(self.groups)]
            if bad:
                raise ModelError(f"{name} 列里有越界的组 id {bad[:3]}；组表有 {len(self.groups)} 项")

    # ------------------------------------------------------------------ 形状

    @property
    def n_numeric(self) -> int:
        return len(self.numeric)

    @property
    def n_enum(self) -> int:
        return len(self.enum)

    @property
    def n_hist(self) -> int:
        return len(self.hist)

    @property
    def n_tokens(self) -> int:
        """列轴的长度：三类周期列各自成一个令牌。分块分的就是这根轴。"""
        return self.n_numeric + self.n_enum + self.n_hist

    @property
    def n_groups(self) -> int:
        return len(self.groups)

    @property
    def token_group_ids(self) -> tuple[int, ...]:
        return self.numeric_group_ids + self.enum_group_ids + self.hist_group_ids

    @property
    def token_names(self) -> tuple[str, ...]:
        return self.numeric + self.enum + self.hist

    # ------------------------------------------------------------- meta / json

    @classmethod
    def from_meta(cls, meta: Any, *, with_lags: bool = False) -> "ColumnPlan":
        """从 `PanelMeta` 摘出来。`model/` 只在建模型时碰 meta，forward 里不碰。"""
        numeric = meta.columns_of("numeric")
        enums = meta.columns_of("enum")
        hist = meta.columns_of("hist_label")
        names = sorted({c.group or NO_GROUP for c in (*numeric, *enums, *hist)} | {NO_GROUP})
        index = {name: i for i, name in enumerate(names)}
        static_num = tuple(s for s in meta.static if s.kind == "numeric")
        static_enum = tuple(s for s in meta.static if s.kind == "enum")
        return cls(
            numeric=tuple(c.name for c in numeric),
            enum=tuple(c.name for c in enums),
            enum_n_values=tuple(int(c.n_values or 0) for c in enums),
            hist=tuple(c.name for c in hist),
            numeric_group_ids=tuple(index[c.group or NO_GROUP] for c in numeric),
            enum_group_ids=tuple(index[c.group or NO_GROUP] for c in enums),
            hist_group_ids=tuple(index[c.group or NO_GROUP] for c in hist),
            groups=tuple(names),
            n_static_numeric=len(static_num),
            static_enum_n_values=tuple(int(s.n_values or 0) for s in static_enum),
            n_periods=int(meta.n_periods),
            hist_reveal_lags=tuple(c.reveal_lag for c in hist) if with_lags else (),
        )

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        if not self.hist_reveal_lags:
            out.pop("hist_reveal_lags")
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in out.items()}

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "ColumnPlan":
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(d) - known)
        if unknown:
            raise ModelError(f"列清单里有不认识的字段 {unknown}")
        payload = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()}
        return cls(**payload)  # type: ignore[arg-type]


def check_activity(meta, task, mode, daily_encoder=False):
    """两个桥数据适配器的有效次数都位于第三列，其他面板不能套用这一假设。"""
    if daily_encoder and (
        mode != "qualified" or meta.dataset != "yambda_500m"
        or len(meta.columns) != 85
        or any(
            (c.name, c.kind, c.transform, c.group)
            != (f"c_{i:03}", "numeric", "log1p", "周内日序列" if i < 77 else "会话")
            for i, c in enumerate(meta.columns[56:], start=56)
        )
    ):
        raise ModelError("01 §3：日序列编码器要求 Yambda 500m 周内日序列及会话列")
    if mode == "off":
        return
    if (
        mode not in ("qualified", "multi")
        or task != "drop_50"
        or meta.dataset not in ("vk_ur01_eighth", "yambda_500m", "yambda_50m", "yambda_5b")
        or meta.n_periods != 12
        or meta.period_unit != "week"
        or [(c.name, c.kind, c.transform) for c in meta.columns[:3]]
        != [(f"c_{i:03}", "numeric", "log1p") for i in range(3)]
    ):
        raise ModelError(
            "01 §3、§8：活动分支要求桥数据的十二周对数计数列和 drop_50 任务"
        )


__all__ = ["NO_GROUP", "ColumnPlan", "check_activity"]
