"""只从当前用户的历史估计时距分布变化，首条和同秒记录单独建模。"""

import torch
from torch import nn

from model.errors import ModelError
from model.repertoire_layout import INTERVAL_MODES
from panel_io.repertoire import INTERVAL_BUCKETS, INTERVAL_COUNTS, INTERVAL_WIDTH, WIDTH


class Direct(nn.Module):
    """各档共用一个编码器，周内保留档位顺序。新增残差初始为零。"""

    def __init__(self, width, mode):
        super().__init__()
        if mode not in INTERVAL_MODES or mode == "masked":
            raise ModelError("01 §3：未登记的播放时距编码方式")
        self.mode = mode
        self.group = nn.Sequential(nn.Linear(12, 24), nn.GELU(), nn.Linear(24, 12))
        self.week = nn.Sequential(nn.Linear(12 * len(INTERVAL_BUCKETS), 32), nn.GELU())
        self.readout = nn.Sequential(nn.Linear(6 * 32, 64), nn.GELU(), nn.Linear(64, width))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def inputs(self, numeric, present):
        if numeric.shape[1:] != (12, INTERVAL_WIDTH) or present.shape != (len(numeric), 12, 1):
            raise ModelError("01 §3：播放时距要求十二周的完整复听、时距和出席信息")
        x = (numeric[:, :, WIDTH:] * present).expm1().round()
        x = x.reshape(-1, 12, len(INTERVAL_BUCKETS), len(INTERVAL_COUNTS))
        # 消融先合并原计数再计算比率，各组保留相同的参数量和起点。
        if self.mode in ("boundary", "ties"):
            k = 1 if self.mode == "boundary" else 2
            rest = x[:, :, k:]
            x = torch.cat((x[:, :, :k], rest.sum(2, keepdim=True), torch.zeros_like(rest[:, :, 1:])), 2)
        if self.mode in ("count", "qualified"):
            k = 1 if self.mode == "count" else 2
            x = torch.cat((x[..., :k], torch.zeros_like(x[..., k:])), -1)
        count, q, organic, full, short, previous = x.unbind(-1)

        def share(v):
            return v / (1 + v.sum(-1, keepdim=True))

        fields = (
            torch.log1p(count) / 6, torch.log1p(q) / 6,
            share(count), share(q), share(organic), share(short),
            q / (1 + count), organic / (1 + q), full / (1 + count),
            short / (1 + count), previous / (1 + count), (q - previous) / (1 + count),
        )
        return torch.stack(fields, -1), (count > 0).float()

    def forward(self, numeric, present):
        x, visible = self.inputs(numeric, present)
        w = self.week((self.group(x) * visible.unsqueeze(-1)).flatten(2)) * present
        early, mid, late = w.reshape(-1, 3, 4, 32).mean(2).unbind(1)
        end = w[:, -1]
        return self.readout(torch.cat([early, mid, late, end, late - mid, end - late], -1))
