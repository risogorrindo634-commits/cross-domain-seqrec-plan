"""M3 的 `PanelNet`：骨架，不是模型。

**这里刻意什么都不建模。** M3 要交付的是「`train` / `predict` 骨架」，M4 才是
「`model` 实装：分段线性数值嵌入 + 按列时间编码 + 跨列混合 + 线性捷径」。把真模型提前
写进 M3，会在没有昇腾卡、没有真实数据的时候把 M4 的三条验收（1e-4 复现、单卡冒烟、
700 列显存）全部变成猜测。

所以 M3 的网是三步：按位置归一化 → 按 `present` 加权的均值池化 → 线性头。它的用处是
把整条路跑通并验到两件事：梯度真的在流（合成数据上 loss 下降），特征真的接到了头上
（带信号的合成面板上验证 AUC 明显高于 0.5）。接线错了，这两条里至少有一条会掉下来。

对外的三样东西按技术实现方案钉死，M4 只换内部实现：

- `PanelNet.forward(batch) -> (B,) logit`；
- `PARAM_GROUPS` 的前缀（`enc.` `mix.` `body.` `readout.` `head.` `skip.`），所以这个
  骨架也按这些名字给子模块命名，`--init` 按组继承从 M3 起就是真的在工作；
- `load_init(model, init_dir, groups) -> InheritedUsage`。

权重用 safetensors 存，不用 pickle（03 §1）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch import nn

from model.batch import TensorBatch, masked_mean
from model.config import NEVER_INHERITED, PARAM_GROUPS, WEIGHTS_FILE, ModelConfig


class ModelError(RuntimeError):
    """模型建不起来或权重装不进去。"""


@dataclass
class InheritedUsage:
    """`--init` 继承的结果（技术实现方案 `load_init` 的返回值）。

    `skipped` 里是刻意没继承的；`missing` 和 `unexpected` 是形状或名字对不上的，
    两者都进 `train_report.json`，因为「以为继承了其实没继承」是最难查的一类错。
    """

    init_dir: str
    groups: tuple[str, ...]
    loaded: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    unexpected: tuple[str, ...] = ()
    shape_mismatch: tuple[str, ...] = field(default_factory=tuple)

    def to_json(self) -> dict:
        return {
            "init_dir": self.init_dir,
            "groups": list(self.groups),
            "n_loaded": len(self.loaded),
            "loaded": list(self.loaded),
            "skipped": list(self.skipped),
            "missing": list(self.missing),
            "unexpected": list(self.unexpected),
            "shape_mismatch": list(self.shape_mismatch),
        }


class PerPositionNormalizer(nn.Module):
    """按窗口内位置 0…P−1 拟合，**不**按数据集周期号；向合并估计收缩 `shrink`。

    按位置而不按周期号是方案 要改的（三）里专门点出来的：按周期号拟合的统计量，换个锚点
    就对不上，而且它的截止期是那个周期号，不是面板的 `feature_end`。按位置拟合的统计量
    跨锚点可比，截止期就是面板自己的 `feature_end`。

    `shrink` 是向"所有位置合并起来"的那个估计收缩：靠后的位置样本少（用户缺席、历史标签
    按可用期遮掉），单独估的方差大。

    统计量和分段线性嵌入的分段点是同一类东西，都算 `norm_stats`，走同一条登记
    （`UsageLedger.open_features(..., use='norm_stats')`），所以不增加新的泄漏通道。
    """

    def __init__(self, n_cols: int, n_periods: int, shrink: float = 0.5) -> None:
        super().__init__()
        if not 0.0 <= shrink <= 1.0:
            raise ModelError(f"shrink 必须在 0…1，得到 {shrink}")
        self.n_cols = n_cols
        self.n_periods = n_periods
        self.shrink = shrink
        self.register_buffer("mean", torch.zeros(n_periods, n_cols))
        self.register_buffer("std", torch.ones(n_periods, n_cols))
        self.register_buffer("fitted", torch.zeros(1))

    @torch.no_grad()
    def fit_from_batches(self, batches) -> None:
        """单遍 Welford，流式。`batches` 是 `TensorBatch` 的可迭代对象。

        只统计 `present = 1` 且 `pad_mask = 1` 的格子：缺席期的 0 和补位行都不是观测。
        """
        if self.n_cols == 0:
            self.fitted.fill_(1.0)
            return
        count = torch.zeros(self.n_periods, self.n_cols)
        total = torch.zeros(self.n_periods, self.n_cols)
        total_sq = torch.zeros(self.n_periods, self.n_cols)
        for batch in batches:
            x = batch.numeric  # (B, P, C)
            w = batch.present * batch.pad_mask.view(-1, 1, 1)  # (B, P, 1)
            count += w.sum(dim=0)
            total += (x * w).sum(dim=0)
            total_sq += (x * x * w).sum(dim=0)
        n = count.clamp_min(1.0)
        mean = total / n
        var = (total_sq / n - mean * mean).clamp_min(0.0)

        pooled_n = count.sum(dim=0).clamp_min(1.0)
        pooled_mean = total.sum(dim=0) / pooled_n
        pooled_var = (total_sq.sum(dim=0) / pooled_n - pooled_mean * pooled_mean).clamp_min(0.0)

        # 样本越少、收得越狠：w = n / (n + shrink * P)，shrink = 0 时不收缩
        strength = self.shrink * float(self.n_periods)
        weight = count / (count + strength) if strength > 0 else torch.ones_like(count)
        mean = weight * mean + (1.0 - weight) * pooled_mean.unsqueeze(0)
        var = weight * var + (1.0 - weight) * pooled_var.unsqueeze(0)
        # 一个位置上一个观测都没有时，退回合并估计
        empty = count <= 0
        mean = torch.where(empty, pooled_mean.unsqueeze(0).expand_as(mean), mean)
        var = torch.where(empty, pooled_var.unsqueeze(0).expand_as(var), var)

        self.mean.copy_(mean)
        self.std.copy_(var.sqrt().clamp_min(1e-6))
        self.fitted.fill_(1.0)

    @property
    def is_fitted(self) -> bool:
        return bool(self.fitted.item() > 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_cols == 0:
            return x
        return (x - self.mean.unsqueeze(0)) / self.std.unsqueeze(0)


class PanelNet(nn.Module):
    """M3 的骨架网。子模块按 `PARAM_GROUPS` 的前缀命名。

    `meta_fingerprint` 记进 `config.json`：一份权重是按某一组列、某个窗口长度训出来的，
    拿到列定义不同的面板上装回去，形状对得上也不该用。
    """

    def __init__(self, cfg: ModelConfig, meta_fingerprint: str, *, n_numeric: int, n_periods: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.meta_fingerprint = meta_fingerprint
        self.n_numeric = n_numeric
        self.n_periods = n_periods

        # norm.*：永远重拟合，不继承
        self.norm = PerPositionNormalizer(n_numeric, n_periods, shrink=cfg.norm_shrink)

        # enc.* / mix.*：按域。M4 换成按列时间编码 + 跨列混合
        d_in = n_numeric + 1  # 数值列加 present（审视（三）：present 必须进输入）
        self.enc = nn.Identity()
        self.mix = nn.Linear(d_in, cfg.d_model)

        # body.* / readout.*：共享。M4 换成 P 步上的 Transformer
        self.body = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
        )
        self.readout = nn.Identity()

        # head.* / skip.*：按任务，skip 是线性捷径
        self.head = nn.Linear(cfg.d_model, 1)
        self.skip = nn.Linear(d_in, 1)

    def features(self, batch: TensorBatch) -> torch.Tensor:
        """(B, P, Cn+1)：归一化后的数值列，拼上 `present`。

        `present` 一定进输入（审视（三））：缺席期上数值列是 0，模型分不清"这一期真的
        是 0"和"这一期没有记录"，除非把 `present` 本身喂进去。
        """
        x = self.norm(batch.numeric)
        x = x * batch.present  # 缺席期归零，免得归一化把 0 推成一个有意义的值
        return torch.cat([x, batch.present], dim=-1)

    def forward(self, batch: TensorBatch) -> torch.Tensor:
        """(B,) logit。"""
        x = self.features(batch)
        pooled = masked_mean(x, batch.present, dim=1)  # (B, Cn+1)
        h = self.body(self.mix(self.enc(pooled)))
        return (self.head(self.readout(h)) + self.skip(pooled)).squeeze(-1)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def group_of(name: str) -> str | None:
    """参数名属于哪个组（`PARAM_GROUPS`）。认不出来的返回 None。"""
    for group, prefixes in PARAM_GROUPS.items():
        if any(name.startswith(p) for p in prefixes):
            return group
    return None


def save_model(model: PanelNet, out_dir: Path) -> Path:
    """存权重。safetensors，不用 pickle（03 §1：不得用 pickle 保存代码对象）。"""
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / WEIGHTS_FILE
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(path), metadata={"meta_fingerprint": model.meta_fingerprint})
    return path


def load_weights(model: PanelNet, model_dir: Path) -> None:
    """把 `--model` 目录里的权重全部装回去（`predict` 用）。一处对不上就报错。"""
    from safetensors.torch import load_file

    path = Path(model_dir) / WEIGHTS_FILE
    if not path.is_file():
        raise ModelError(f"03 §1：{path} 不存在")
    state = load_file(str(path))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ModelError(
            f"{path} 和当前结构对不上：缺 {sorted(missing)}、多 {sorted(unexpected)}。"
            " config.json 和权重要是同一次 train 的产物"
        )


def load_init(
    model: PanelNet,
    init_dir: Path,
    groups: Sequence[str] = (),
) -> InheritedUsage:
    """按组从 `--init` 继承权重（技术实现方案 `PARAM_GROUPS` 一节）。

    `groups` 为空表示继承除 `norm` 以外的全部组。A1（重置主体）和 A2（重置投影）两个
    消融因此只是 recipe 里的一个字段，不用改代码——Agent 层的搜索空间必须全是配置字段。

    形状对不上的参数**不装**，记进 `shape_mismatch`，而不是悄悄跳过：换了列数的面板上
    继承投影层，正是「以为继承了其实没继承」的典型。
    """
    from safetensors.torch import load_file

    init_dir = Path(init_dir)
    path = init_dir / WEIGHTS_FILE
    if not path.is_file():
        raise ModelError(f"03 §1：--init 指向的 {init_dir} 里没有 {WEIGHTS_FILE}")

    wanted = tuple(groups) if groups else tuple(g for g in PARAM_GROUPS if g not in NEVER_INHERITED)
    bad = [g for g in wanted if g not in PARAM_GROUPS]
    if bad:
        raise ModelError(f"不存在的参数组 {bad}；有的是 {sorted(PARAM_GROUPS)}")
    never = [g for g in wanted if g in NEVER_INHERITED]
    if never:
        raise ModelError(f"{never} 永远重拟合，不继承（见 model/config.py 的 NEVER_INHERITED）")

    incoming: Mapping[str, torch.Tensor] = load_file(str(path))
    own = model.state_dict()
    loaded: list[str] = []
    skipped: list[str] = []
    missing: list[str] = []
    mismatch: list[str] = []

    for name, tensor in own.items():
        group = group_of(name)
        if group not in wanted:
            skipped.append(name)
            continue
        if name not in incoming:
            missing.append(name)
            continue
        if tuple(incoming[name].shape) != tuple(tensor.shape):
            mismatch.append(
                f"{name}: 继承来的是 {tuple(incoming[name].shape)}，当前是 {tuple(tensor.shape)}"
            )
            continue
        own[name] = incoming[name].clone()
        loaded.append(name)

    model.load_state_dict(own, strict=True)
    unexpected = [n for n in incoming if n not in own]
    return InheritedUsage(
        init_dir=str(init_dir),
        groups=wanted,
        loaded=tuple(loaded),
        skipped=tuple(skipped),
        missing=tuple(missing),
        unexpected=tuple(unexpected),
        shape_mismatch=tuple(mismatch),
    )
