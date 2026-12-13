"""表格读出层消融。保持序列主干与单个预测头，所有交互只依赖当前用户。"""

import torch
from torch import nn

from model.errors import ModelError


class ResidualBlock(nn.Module):
    """先归一化再更新残差。门控与普通路径共用相同的隐藏宽度。"""

    def __init__(self, width: int, dropout: float, gated: bool):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, 2 * width)
        self.gate = nn.Linear(width, 2 * width) if gated else None
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.down = nn.Linear(2 * width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.norm(x)
        hidden = self.act(self.up(z))
        if self.gate is not None:
            hidden = hidden * self.gate(z)
        return x + self.down(self.dropout(hidden))


class HingeProjection(nn.Module):
    """按列学习三个固定折点的斜率变化，直线部分沿用原投影。"""

    def __init__(self, columns: int, width: int):
        super().__init__()
        if columns <= 0:
            raise ModelError("01 §3：分段投影需要数值列")
        self.project = nn.Linear(3 * columns, width, bias=False)

    def forward(self, x: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        # 负折点会使零输入产生正激活，因此必须在非线性映射之后掩掉缺席周。
        basis = torch.cat([torch.relu(x + 1), torch.relu(x), torch.relu(x - 1)], dim=-1)
        return self.project(basis * present)
