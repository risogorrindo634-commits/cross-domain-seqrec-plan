"""用同一组七日卷积核读取十二周内的收听轨迹。"""

import torch
from torch import nn


class DailyEncoder(nn.Module):
    """保持日序和空周位置，卷积窗口可以跨越周界。"""

    def __init__(self, width, dropout):
        super().__init__()
        self.filters = nn.Sequential(nn.Linear(21, 32), nn.GELU(), nn.Dropout(dropout))
        self.output = nn.Linear(4 * 32, width)

    @staticmethod
    def sequence(numeric, present):
        # 每周依次存放三个通道的七个日值。固定缩放使对数秒数和次数量级相近。
        logs = numeric[:, :, 56:77] * present
        days = logs.reshape(-1, 12, 3, 7).transpose(2, 3).reshape(-1, 84, 3)
        return torch.cat((days[:, :, :2] / 4, days[:, :, 2:] / 10), dim=-1)

    def forward(self, numeric, present):
        days = self.sequence(numeric, present)
        # 左侧补零，再逐日共享线性层，避免依赖设备上的一维卷积算子。
        padded = torch.cat((torch.zeros_like(days[:, :6]), days), dim=1)
        windows = torch.cat([padded[:, i : i + 84] for i in range(7)], dim=-1)
        h = self.filters(windows)
        pools = [h[:, -k:].mean(dim=1) for k in (1, 7, 28, 84)]
        return self.output(torch.cat(pools, dim=-1))
