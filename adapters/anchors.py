"""锚点表：照抄面板格式实验方案「锚点排布与周期号」。

| 锚点 | feature_start | feature_end | label_end | 用途 |
| A01–A04 | Yambda | 0/8/16/27 | 11/19/27/38 | 15/23/31/42 | 训练、训练、时间外开发、锁定 |
| B01–B03 | VK | 0/5/10 | 11/16/21 | 15/20/25 | 训练、训练、时间外开发 |

标签窗口统一 4 个周期、不做延迟揭晓，所以 `available_at = label_end`。

**A04 是锁定锚点，全程不开**（03 §4.2）。这里照样能生成它，因为生成面板不等于看它的结果；
但 `build_panel` 生成 A04 时要显式给 `--allow-locked`，免得顺手生成、顺手拿去跑。

Yambda 的周数要等全量数据落地后才知道（方案：「实际时间跨度要在下载后第一件事核实」）。
`build_panel` 读中间表的 `n_weeks`，锚点排不下就报错，不静默截断。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

LABEL_WINDOW = 4

Role = Literal["train", "dev", "locked"]


@dataclass(frozen=True)
class AnchorSpec:
    dataset: str
    name: str
    feature_start: int
    feature_end: int
    role: Role

    @property
    def n_periods(self) -> int:
        return self.feature_end - self.feature_start + 1

    @property
    def label_start(self) -> int:
        return self.feature_end + 1

    @property
    def label_end(self) -> int:
        return self.feature_end + LABEL_WINDOW


ANCHORS: tuple[AnchorSpec, ...] = (
    AnchorSpec("yambda", "A01", 0, 11, "train"),
    AnchorSpec("yambda", "A02", 8, 19, "train"),
    AnchorSpec("yambda", "A03", 16, 27, "dev"),
    AnchorSpec("yambda", "A04", 27, 38, "locked"),
    AnchorSpec("vk_lsvd", "B01", 0, 11, "train"),
    AnchorSpec("vk_lsvd", "B02", 5, 16, "train"),
    AnchorSpec("vk_lsvd", "B03", 10, 21, "dev"),
)


def get_anchor(dataset: str, name: str) -> AnchorSpec:
    for a in ANCHORS:
        if a.dataset == dataset and a.name == name:
            return a
    known = [a.name for a in ANCHORS if a.dataset == dataset]
    raise KeyError(f"{dataset} 没有锚点 {name!r}；方案里有 {known}")
