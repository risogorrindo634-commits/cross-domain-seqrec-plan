"""按不同历史收听日数分解每日活跃，建模集中播放与持续活跃的差异。"""

import torch
from torch import nn

from model.errors import ModelError
from model.repertoire_layout import check_repertoire
from panel_io.repertoire import BASE, WIDTH


class Repertoire(nn.Module):
    def __init__(self, d_model, dropout):
        super().__init__()
        periods = torch.zeros(56, 4)
        periods[:28, 0] = 1
        periods[28:, 1] = 1
        periods[-7:, 2] = 1
        periods[-1, 3] = 1
        self.register_buffer("periods", periods, persistent=False)
        self.register_buffer("scale", periods.sum(0).view(1, 4, 1), persistent=False)
        self.enc = nn.Sequential(nn.Linear(13, 24), nn.GELU(), nn.Linear(24, 8))
        self.readout = nn.Sequential(
            nn.Linear(6 * 4 * 8, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, d_model),
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def inputs(self, numeric, present):
        if numeric.shape[1:] != (12, WIDTH) or present.shape != (len(numeric), 12, 1):
            raise ModelError("01 §3：曲库历史需要十二周、281 列和出席信息")
        # 前四周只作前置历史。当日曲目最大量不允许在组间直接累加。
        raw = numeric[:, 4:, BASE:] * present[:, 4:]
        x = torch.expm1(raw).round().reshape(-1, 56, 4, 7)

        def sum_days(t):
            return (t.transpose(1, 2) @ self.periods).transpose(1, 2)

        daily = x[:, :, :, 0]
        raw_sum = sum_days(x.flatten(2)).reshape(-1, 4, 4, 7)
        count, source, full, distinct, repeated, peak, seconds = raw_sum.unbind(3)
        active = sum_days((daily > 0).float())
        whole = count.sum(2, keepdim=True)

        def ratio(u):
            return u / (1 + count)

        # 集中度随日内循环数、有效日数和日间波动共同变化。不同观察时长保留可比的日均量。
        fields = (
            torch.log1p(count) / 6,
            torch.log1p(distinct) / 6,
            torch.log1p(seconds) / 10,
            torch.log1p(count / self.scale) / 4,
            ratio(source),
            ratio(full),
            ratio(distinct),
            ratio(repeated),
            ratio(peak),
            count / (1 + whole),
            active / self.scale,
            torch.log1p(count / (1 + active)) / 4,
            sum_days(daily.square()) / (1 + count).square(),
        )
        return torch.stack(fields, 3), (count > 0).float()

    def forward(self, numeric, present):
        x, seen = self.inputs(numeric, present)
        h = (self.enc(x) * seen.unsqueeze(-1)).flatten(2)
        early, now, week, last = h.unbind(1)
        return self.readout(
            torch.cat((early, now, week, last, now - early, week - now), 1)
        )
