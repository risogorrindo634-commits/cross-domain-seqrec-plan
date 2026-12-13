"""用户周内的兴趣变化、播放质量和会话序列。"""

import torch
from torch import nn

from panel_io.session import BASELINE, INTEREST, SUMMARY, SESSIONS, STEPS, CHANNELS


class BehaviorEncoder(nn.Module):
    """只对保留的事件建模。每场单独补零，卷积不跨场。"""

    def __init__(self, width, dropout, mode):
        super().__init__()
        self.mode = mode
        self.stop = BASELINE + INTEREST if mode == "interest" else SUMMARY
        self.trend = nn.Sequential(
            nn.Linear(2 * (self.stop - BASELINE), 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, width, bias=False),
        )
        if mode in ("bag", "ordered"):
            self.register_buffer("scale", torch.tensor([8.0, 5.0, 6.0, 1.0, 1.0]))
            self.kernel = nn.Linear(3 * CHANNELS, 12)
            self.session = nn.Sequential(
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(SESSIONS * 12, width, bias=False),
            )

    def encode_events(self, numeric, present):
        x = numeric[:, :, SUMMARY:].reshape(-1, STEPS, CHANNELS)
        valid = (x[:, :, :1] > 0).to(x.dtype)
        x = x * valid / self.scale
        if self.mode == "ordered":
            padded = torch.cat([torch.zeros_like(x[:, :2]), x], dim=1)
            windows = torch.cat([padded[:, i : i + STEPS] for i in range(3)], dim=-1)
        else:
            # 参数形状与顺序组一致。无序对照每次只看当前事件。
            windows = torch.cat([x, x, x], dim=-1)
        z = torch.tanh(self.kernel(windows)) * valid
        means = z.sum(1) / valid.sum(1).clamp_min(1)
        return self.session(means.reshape(numeric.shape[0], 12, -1)) * present

    def forward(self, batch):
        x = batch.numeric[:, :, BASELINE : self.stop] * batch.present
        # 对比此前四周，分母只统计有收听的周。没有前史时差分归零。
        active = (batch.numeric[:, :, 1:2] > 0).to(x.dtype) * batch.present
        joined = torch.cat([x * active, active], dim=-1)
        padded = torch.cat([torch.zeros_like(joined[:, :4]), joined], dim=1)
        hist = sum(padded[:, i : i + 12] for i in range(4))
        n = hist[:, :, -1:]
        change = (x - hist[:, :, :-1] / n.clamp_min(1)) * (n > 0).to(x.dtype)
        result = self.trend(torch.cat([x, change], dim=-1)) * active
        if self.mode in ("bag", "ordered"):
            result = result + self.encode_events(batch.numeric, batch.present)
        return result
