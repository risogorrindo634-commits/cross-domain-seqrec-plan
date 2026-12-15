"""同域多锚点的确定性混批、用户分群残差专家和按样本掩码的联合监督。"""

import hashlib

import numpy as np
import torch
from torch import nn

from model.errors import ModelError


class AnchorBatches:
    """每窗先按用户洗牌，再按实际批数混排，避免整窗连续训练造成时间顺序偏置。"""

    def __init__(self, readers, seed):
        self.readers = tuple(readers)
        # 03 §3：跨窗顺序跟随种子，固定复用，与原单窗读取器的轮次语义一致。
        batches = np.repeat(np.arange(len(readers)), [len(r) for r in readers])
        self.order = np.random.default_rng(seed).permutation(batches)
        self.n_users = sum(r.n_users for r in readers)

    def __iter__(self):
        streams = [iter(reader) for reader in self.readers]
        for i in self.order:
            yield next(streams[i])

    def order_fingerprint(self):
        digest = hashlib.sha256(self.order.astype("<i8").tobytes())
        for reader in self.readers:
            digest.update(reader.order_fingerprint().encode())
        return digest.hexdigest()


class SegmentExperts(nn.Module):
    """以近四周的强度和规律性给出四个分群先验，再按历史变化学习软路由。"""

    def __init__(self, width, dropout):
        super().__init__()
        self.router = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 4))
        self.norm = nn.LayerNorm(width)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout),
                          nn.Linear(width, width))
            for _ in range(4)
        ])

    def weights(self, numeric, present):
        # 01 §3：桥数据适配器把有效播放数放在 c_002。训练与预测由 check_activity 核对前三列的名称、类型和变换。
        q = torch.expm1(numeric[:, :, 2] * present[:, :, 0])
        recent = q[:, -4:]
        count = recent.sum(1)
        share = recent / (1 + count[:, None])
        volume = torch.log1p(count)
        # 以约百次为平滑分界，四周均匀分布时集中度接近 1/4，集中于单周时接近 1。
        level = (volume - 4.6) * 0.5
        burst = 3 * (share.square().sum(1) - 0.42)
        prior = torch.stack((-level - burst, -level + burst, level - burst, level + burst), 1)
        context = torch.stack((
            level, burst, volume - torch.log1p(q[:, -8:-4].sum(1)),
            volume - torch.log1p(q[:, :4].sum(1)), share[:, -1],
            share[:, -2:].sum(1), (q > 0).float().mean(1), (recent > 0).float().mean(1),
        ), 1)
        return (prior + self.router(context)).softmax(dim=1)

    def forward(self, state, numeric, present):
        gates = self.weights(numeric, present)
        h = self.norm(state)
        experts = torch.stack([expert(h) for expert in self.experts], dim=1)
        return state + (experts * gates.unsqueeze(-1)).sum(1)


def joint_loss(logits, labels, pad_mask, aux_weight):
    """01 §8、§9：按人平均可用辅助项。读入时已将该人所属窗未发布的任务留空。"""
    if labels is None or labels.ndim != 2 or logits.shape != labels.shape or logits.size(1) < 2:
        raise ModelError("01 §8：联合监督需要主辅任务与标签逐列对齐")
    known = torch.isfinite(labels)
    primary = pad_mask * known[:, 0].float()
    valid = known.float() * primary[:, None]
    safe = torch.where(valid.bool(), labels, torch.zeros_like(labels))
    loss = nn.functional.binary_cross_entropy_with_logits(logits, safe, reduction="none") * valid
    aux = loss[:, 1:].sum(1) / valid[:, 1:].sum(1).clamp_min(1)
    n = primary.sum()
    return (loss[:, 0] + aux_weight * aux).sum() / n.clamp_min(1), float(n.item())
