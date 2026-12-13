"""冻结逐日曲目上下文与行为轨迹，经共享日编码、周注意力送入用户主干。"""

import torch
from torch import nn
from panel_io.item_context import BASE, DAYS, DIM
from model.intraweek import DailyEncoder


class WeeklyHierarchy(nn.Module):
    """按活跃日做可学习的加权汇总，保留日序和跨日行为变化。"""

    def __init__(self, width, dropout, with_items):
        super().__init__()
        self.behavior = nn.Linear(6, 32)
        self.order = nn.Parameter(torch.zeros(DAYS, 32))
        self.key = nn.Linear(32, 1)
        self.value = nn.Sequential(nn.GELU(), nn.Dropout(dropout), nn.Linear(32, width))
        self.context = nn.Linear(DIM, 32, bias=False) if with_items else None

    def forward(self, batch):
        days = DailyEncoder.sequence(batch.numeric, batch.present)
        prior = torch.cat((torch.zeros_like(days[:, :1]), days[:, :-1]), dim=1)
        x = torch.cat((days, days - prior), dim=-1).reshape(-1, DAYS, 6)
        active = (x[:, :, :1] > 0).to(x.dtype)
        h = self.behavior(x) + self.order
        if self.context is not None:
            h = h + self.context(batch.numeric[:, :, BASE:].reshape(-1, DAYS, DIM))
        # 无收听的整周也要得到严格的零，避免全掩码 softmax 的非数值。
        score = self.key(torch.tanh(h))
        weight = torch.softmax(score - (1 - active) * 1e4, dim=1) * active
        pooled = (self.value(h) * weight).sum(1)
        return pooled.reshape(batch.numeric.shape[0], 12, -1)
