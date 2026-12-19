"""drop_50 的历史活动分支。只使用输入窗口内的对数计数和出席掩码。"""

import torch
from torch import nn

from model.columns import check_activity
from model.errors import ModelError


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

    def _pairs(self, numeric, present):
        """五对历史窗口，输入起点为第 0 至 4 周，目标最晚到第 11 周。"""
        logs = numeric[:, :, :3] * present
        x = torch.stack([logs[:, i : i + 4] for i in range(5)], dim=1)
        mask = torch.stack([present[:, i : i + 4] for i in range(5)], dim=1)
        pred = self.forecast(self.encode(x, mask)).squeeze(-1)
        future = torch.stack([logs[:, i + 4 : i + 8, 2] for i in range(5)], dim=1)
        return pred, x[..., 2].detach(), future.detach()

    def historical(self, numeric, present):
        """保留原来的连续量回归和全部五个窗口，不改变旧配方的权重与尺度。"""
        pred, past, future = self._pairs(numeric, present)
        base = torch.expm1(past).sum(-1)
        target = torch.log1p(torch.expm1(future).sum(-1)) - torch.log1p(base)
        return pred, target

    def eligible_history(self, numeric, present):
        """01 §6、04 §2：只从历史特征构造辅助目标，不推断缺席周的行为。"""
        pred, past, future = self._pairs(numeric, present)
        # 桥数据的第三列是逐周合格次数的 log1p。先逐周还原整数，防止 2F = H
        # 附近的浮点误差把负例翻成正例。资格只影响辅助损失，不改主任务人群。
        h = torch.expm1(past).round().sum(-1)
        f = torch.expm1(future).round().sum(-1)
        observed = torch.stack([present[:, i : i + 8, 0].sum(-1) for i in range(5)], dim=1)
        return pred, h, f, (observed == 8) & (h >= 20)
