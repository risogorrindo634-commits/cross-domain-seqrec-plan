"""drop_50 的历史活动分支。只使用输入窗口内的对数计数和出席掩码。"""

import torch
from torch import nn

from model.errors import ModelError


def check_activity(meta, task, mode):
    """两个桥数据适配器的有效次数都位于第三列，其他面板不能套用这一假设。"""
    if mode == "off":
        return
    if (
        mode not in ("qualified", "multi")
        or task != "drop_50"
        or meta.dataset not in ("vk_ur01_eighth", "yambda_500m", "yambda_50m")
        or meta.n_periods != 12
        or meta.period_unit != "week"
        or [(c.name, c.kind, c.transform) for c in meta.columns[:3]]
        != [(f"c_{i:03}", "numeric", "log1p") for i in range(3)]
    ):
        raise ModelError("01 §3、§8：活动分支要求桥数据的十二周对数计数列和 drop_50 任务")


class Activity(nn.Module):
    """同一损失学习历史规模、相对变化和周内分布的联合表示，送入原任务头。"""

    def __init__(self, mode, width, dropout):
        super().__init__()
        if mode not in ("qualified", "multi"):
            raise ModelError("03 §1：未知的活动分支")
        self.start = 2 if mode == "qualified" else 0
        self.project = nn.Sequential(
            nn.Linear(36 * (3 - self.start), width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )

    def features(self, numeric, present):
        # 先屏蔽缺席期再还原计数。四周总量必须先求和再取对数。
        logs = numeric[:, :, self.start:3] * present
        counts = torch.expm1(logs).reshape(logs.size(0), 3, 4, 3 - self.start)
        total = counts.sum(2)
        scale = torch.log1p(total)
        change = torch.cat((scale[:, 1:] - scale[:, :-1], scale[:, 2:] - scale[:, :1]), 1)
        # 加一平滑让整窗无事件时仍有定义。保留周序，使末周突降与首周突降可区分。
        share = counts / (1 + total.unsqueeze(2))
        relative = logs - torch.log1p(total[:, -1:] / 4)
        zeros = (counts == 0).float().mean(2)
        concentration = share.square().sum(2)
        parts = (scale, change, share, relative, zeros, concentration)
        return torch.cat([v.flatten(1) for v in parts], dim=1)

    def forward(self, numeric, present):
        return self.project(self.features(numeric, present))
