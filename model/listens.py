"""共享周内收听编码器，曲目向量与流失任务一起训练。"""

import torch
from torch import nn

from model.embed import EnumEmbedding
from model.errors import ModelError
from panel_io.listens import BASE, CHANNELS, MODULI, SLOTS, check_event_layout


def check_listens(meta, task, mode):
    """树和网络按同一套列约定验证。树进程不需导入模型后端。"""
    if mode != "off":
        try:
            check_event_layout(meta, task)
        except ValueError as exc:
            raise ModelError(str(exc)) from exc


class ListenEncoder(nn.Module):
    """每个位置读取本次及前两次收听，按有效事件池化后送入周主干。"""

    def __init__(self, width, dropout, mode):
        super().__init__()
        self.signal = nn.Linear(CHANNELS, 32)
        self.local = nn.Sequential(nn.Linear(96, 32), nn.GELU(), nn.Dropout(dropout))
        self.output = nn.Linear(64, width, bias=False)
        self.register_buffer("scale", torch.tensor([13.0, 5.0, 6.0, 1.0, 13.0]))
        # 两张表跨位置共享。拼接两个分量，保持两组余数的角色可区分。
        self.items = None
        self.compact = None
        if mode == "item":
            self.items = EnumEmbedding(MODULI, 16)
        elif mode == "compact":
            # 稀疏曲目容易记住单个用户。限制单曲容量，并降低身份信号相对行为的幅度。
            self.items = EnumEmbedding(MODULI, 2)
            self.compact = nn.Sequential(nn.Dropout(0.5), nn.Linear(4, 32, bias=False))

    def forward(self, batch):
        x = batch.numeric[:, :, BASE:].reshape(-1, CHANNELS, SLOTS).transpose(1, 2)
        mask = (x[:, :, :1] > 0).to(x.dtype) * batch.present.reshape(-1, 1, 1)
        h = self.signal(x / self.scale)
        if self.items is not None:
            codes = batch.enum.reshape(-1, len(MODULI), SLOTS).transpose(1, 2)
            tracks = self.items(codes).flatten(2)
            if self.compact is not None:
                tracks = self.compact(tracks) * 0.1
            h = h + tracks
        h = h * mask
        padded = torch.cat((torch.zeros_like(h[:, :2]), h), dim=1)
        windows = torch.cat([padded[:, i : i + SLOTS] for i in range(3)], dim=-1)
        z = self.local(windows) * mask
        pooled = z.sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return self.output(torch.cat((pooled, z[:, -1]), dim=-1)).reshape(
            -1, 12, self.output.out_features
        )
