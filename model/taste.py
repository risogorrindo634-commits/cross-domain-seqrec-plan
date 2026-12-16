"""从每周曲目方向和覆盖率学习个人兴趣变化，单独区分有效收听。"""

import torch
from torch import nn

from model.errors import ModelError
from panel_io.item_context import DIM
from panel_io.repertoire import INTERVAL_WIDTH
from panel_io.taste import WIDTH


def _norm(z):
    return (z.square().sum(-1, keepdim=True) + 1e-8).sqrt()


def _dot(a, b):
    return (a * b).sum(-1, keepdim=True)


class Taste(nn.Module):
    """使用同一投影宽度比较全部收听、有效收听和仅覆盖率。"""

    def __init__(self, width, mode):
        super().__init__()
        if mode not in ("quality", "coverage", "all"):
            raise ModelError("01 §3：未登记的早期曲目分支")
        self.mode = mode
        # 两个方向、三项覆盖率、两个模长和五项余弦相似度。
        self.local = nn.Sequential(nn.Linear(2 * DIM + 10, 32), nn.GELU(), nn.Linear(32, 24))
        self.merge = nn.Sequential(nn.Linear(24 * 6, 48), nn.GELU(), nn.Linear(48, width))
        # 首步和关闭分支的网络同分，更新后才允许走这条残差。
        nn.init.zeros_(self.merge[-1].weight)
        nn.init.zeros_(self.merge[-1].bias)
        self.register_buffer("earlier", torch.tril(torch.ones(12, 12), -1), persistent=False)
        self.register_buffer("adjacent", torch.diag(torch.ones(11), -1), persistent=False)

    def _history(self, unit):
        # 只与上周及历史方向比较。缺席周用零方向，不补上次结果。
        previous = self.adjacent @ unit
        prior = self.earlier @ unit
        return _dot(unit, previous), _dot(unit, prior / _norm(prior))

    def inputs(self, numeric, present):
        if numeric.shape[1:] != (12, WIDTH) or present.shape != (len(numeric), 12, 1):
            raise ModelError("01 §3：早期曲目需要完整的十二周方向、覆盖率及出席列")
        raw = numeric[:, :, INTERVAL_WIDTH:] * present
        all_plays, qualified, coverage = raw.split((DIM, DIM, 3), dim=-1)
        if self.mode == "all":
            qualified = all_plays
        elif self.mode == "coverage":
            all_plays, qualified = torch.zeros_like(all_plays), torch.zeros_like(qualified)
        a, b = _norm(all_plays), _norm(qualified)
        u, v = all_plays / a, qualified / b
        return torch.cat([
            all_plays, qualified - all_plays, coverage, a, b, _dot(u, v),
            *self._history(u), *self._history(v),
        ], dim=-1) * present

    def forward(self, numeric, present):
        x = self.local(self.inputs(numeric, present)) * present
        a, b, c = x.reshape(-1, 3, 4, 24).mean(2).unbind(1)
        return self.merge(torch.cat([a, b, c, x[:, -1], c - b, x[:, -1] - c], dim=-1))
