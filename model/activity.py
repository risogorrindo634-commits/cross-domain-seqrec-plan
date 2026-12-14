"""drop_50 的历史活动分支。只使用输入窗口内的对数计数和出席掩码。"""

import torch
from torch import nn

from model.errors import ModelError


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
        logs = numeric[:, :, self.start : 3] * present
        counts = torch.expm1(logs).reshape(logs.size(0), 3, 4, 3 - self.start)
        total = counts.sum(2)
        scale = torch.log1p(total)
        change = torch.cat(
            (scale[:, 1:] - scale[:, :-1], scale[:, 2:] - scale[:, :1]), 1
        )
        # 加一平滑让整窗无事件时仍有定义。保留周序，使末周突降与首周突降可区分。
        share = counts / (1 + total.unsqueeze(2))
        relative = logs - torch.log1p(total[:, -1:] / 4)
        zeros = (counts == 0).float().mean(2)
        concentration = share.square().sum(2)
        parts = (scale, change, share, relative, zeros, concentration)
        return torch.cat([v.flatten(1) for v in parts], dim=1)

    def forward(self, numeric, present):
        return self.project(self.features(numeric, present))


class WindowEncoder(nn.Module):
    """共享四周编码器。辅助头只看局部历史，不能看到主网络的全窗表示。"""

    def __init__(self, width):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(40, width), nn.GELU(), nn.Linear(width, width)
        )
        self.forecast = nn.Linear(width, 1)

    def encode(self, logs, present):
        # 每个窗口独立定标，不能让用于监督的后四周进入尺度估计。
        counts = torch.expm1(logs)
        total = counts.sum(dim=-2, keepdim=True)
        relative = logs - torch.log1p(total / 4)
        share = counts / (1 + total)
        features = torch.cat((logs, relative, share, present), dim=-1)
        return self.project(features.flatten(-2))

    def forward(self, numeric, present):
        mask = present[:, -4:]
        return self.encode(numeric[:, -4:, :3] * mask, mask)

    def historical(self, numeric, present):
        """五对历史窗口，输入起点为第 0 至 4 周，目标最晚到第 11 周。"""
        logs = numeric[:, :, :3] * present
        x = torch.stack([logs[:, i : i + 4] for i in range(5)], dim=1)
        mask = torch.stack([present[:, i : i + 4] for i in range(5)], dim=1)
        pred = self.forecast(self.encode(x, mask)).squeeze(-1)
        future = torch.stack([logs[:, i + 4 : i + 8, 2] for i in range(5)], dim=1)
        base = torch.expm1(x[..., 2]).sum(-1)
        target = torch.log1p(torch.expm1(future).sum(-1)) - torch.log1p(base)
        return pred, target.detach()
