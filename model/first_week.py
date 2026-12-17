"""M9 §10、04 §2：从历史学习首周播放量分布，再预测四周减半。

H 是最近四个完整周的合格播放量，F7 是未来第一周的合格播放量。十档依次为
零次、八个严格阈值间的区间、已达历史半量。档位只在训练损失中可见。
"""

import torch
from torch import nn
from torch.nn import functional as F

from model.errors import ModelError
from model.ordinal import objective as ordinal_loss
from model.repertoire_layout import WEEK_MODES, WEEK_TASKS
from panel_io.repertoire import TASKS


def marginal_logit(mass, conditional):
    """同时求正负两边的对数质量，避免极端分数下直接算 1-p 损失精度。"""
    if mass.ndim != 2 or mass.shape[1] != 10 or conditional.shape != (len(mass), 9):
        raise ModelError("01 §8：首周需要十档分布和未达半量的九档条件风险")
    # 最后一档满足 2F7 ≥ H，此后再无播放也不可能成为四周减半的正例。
    # 统一平移不会改变分布，先扣掉公共大偏置，避免两个大对数相减丢掉条件概率。
    mass = F.log_softmax(mass, dim=1)
    first = mass[:, :-1]
    pos = torch.logsumexp(first - F.softplus(-conditional), dim=1)
    neg = torch.logsumexp(torch.cat((first - F.softplus(conditional), mass[:, -1:]), dim=1), dim=1)
    return pos - neg


def threshold_logits(mass):
    """只用于显式请求所有任务的接口。按档位求累计概率，不再训练八个独立二元头。"""
    mass = F.log_softmax(mass, dim=1)
    return torch.stack([torch.logsumexp(mass[:, :i], dim=1) - torch.logsumexp(mass[:, i:], dim=1)
                        for i in range(2, 10)], dim=1)


class FirstWeek(nn.Module):
    """auxiliary 只加档位监督。marginal 改主输出。conditional 再加档内条件损失。"""

    def __init__(self, width, mode):
        super().__init__()
        if mode not in WEEK_MODES:
            raise ModelError("01 §8：未登记的首周风险分支")
        self.mass = nn.Linear(width, 10)
        self.delta = None
        if mode != "auxiliary":
            self.delta = nn.Linear(width, 8)
            nn.init.zeros_(self.delta.weight)
            nn.init.zeros_(self.delta.bias)

    def forward(self, state, center):
        """前向只接收历史表示和原始主头分数。单调条件风险是可验证的建模假设。"""
        mass = self.mass(state)
        if self.delta is None:
            return center, (mass, None)
        gap = 0.6 * F.softplus(self.delta(state))
        steps = torch.cat((torch.zeros_like(gap[:, :1]), gap.cumsum(1)), dim=1)
        conditional = center[:, None] + steps[:, 4:5] - steps
        return marginal_logit(mass, conditional), (mass, conditional)


def objective(scores, terms, labels, pad, mode, aux_weight):
    """旧十一项的权重保持不变。未知和补位行不得影响分母或训练梯度。"""
    mass, conditional = terms
    if (mode not in WEEK_MODES or labels is None or labels.ndim != 2 or labels.shape[1] != len(WEEK_TASKS)
            or scores.shape != (len(labels), len(TASKS)) or pad.shape != (len(labels),)
            or mass.shape != (len(labels), 10)
            or (mode == "auxiliary") != (conditional is None)
            or (conditional is not None and conditional.shape != (len(labels), 9))):
        raise ModelError("01 §8、03 §1：原阈值分布、首周分支、辅助监督或补位形状不匹配")
    base, n = ordinal_loss(scores, labels[:, :len(TASKS)].contiguous(), pad, "mass", aux_weight)
    # 真实首周档位仅在此处选损失项。主输出与验证、预测的边际分数完全相同。
    obs = torch.cat((labels[:, 1:2], labels[:, len(TASKS):]), dim=1)
    keep = pad.bool() & torch.isfinite(labels[:, 0]) & torch.isfinite(obs).all(1)
    safe = torch.where(keep[:, None], obs, torch.zeros_like(obs))
    target = torch.cat((safe[:, :1], safe[:, 1:] - safe[:, :-1], 1 - safe[:, -1:]), dim=1)
    logits = torch.where(keep[:, None], mass, torch.zeros_like(mass))
    loss = -(target * F.log_softmax(logits, dim=1)).sum(1)
    if mode == "conditional":
        usable = torch.where(keep[:, None], conditional, torch.zeros_like(conditional))
        main = torch.where(keep[:, None], labels[:, :1], torch.zeros_like(labels[:, :1]))
        risk = F.binary_cross_entropy_with_logits(usable, main.expand_as(usable), reduction="none")
        # 条件损失按相同主任务人群归一化。最后一档没有条件参数，损失恒为零。
        loss = loss + (target[:, :-1] * risk).sum(1)
    weight = keep.float()
    return base + 0.2 * (loss * weight).sum() / weight.sum().clamp_min(1.0), n
