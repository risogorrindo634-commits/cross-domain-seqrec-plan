"""训练与推理循环，以及报告里那几个数（契约 03 §1、§3）。

三处和「随手写一个训练循环」不一样，都是契约或方案要求的：

- **补位行和标签未知的样本不贡献梯度。** `pad_mask` 是为昇腾定形补出来的；标签为空表示
  这个用户不在该任务人群内（01 §8 规则 3）。两者都按样本掩掉，不是按批次掩掉——方案
  专门点了 `joint_loss` 的 `usable` 是最容易写错的一处。
- **没有早停。** 固定训满 `epochs`、取最后的权重（审视（二））。所以这里没有「记住最好
  的那个 epoch」这段代码：它会悄悄把内部口径的选模塞回来。
- **同种子两次要在 1e-4 以内**（03 §3）。所以种子、读取顺序、dropout 都由种子决定，
  读取顺序的指纹进报告。

指标直接用 `evaluator.metrics`，不在这里再写一份 AUC。两边各写一份，迟早算出两个数，
而 02 §8 的评测器对齐就是为了防这件事。
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator

import numpy as np
import torch
from torch import nn

from evaluator.metrics import weighted_ap, weighted_auc
from model.errors import TrainError
from model.batch import TensorBatch, to_tensors
from model.config import TrainConfig
from model.joint import AnchorBatches, joint_loss
from model.first_week import objective as first_week_loss
from model.ordinal import objective as ordinal_loss
from model.net import PanelNet
from panel_io.meta import meta_fingerprint
from panel_io.reader import PanelReader


def _npu_available() -> bool:
    """03 §2：优先使用自动注册的后端，仅在未注册时尝试显式加载。"""
    npu = getattr(torch, "npu", None)
    if npu is None:
        if importlib.util.find_spec("torch_npu") is None:
            return False
        # 已安装但依赖库缺失时，静默回退会掩盖环境损坏。
        try:
            importlib.import_module("torch_npu")
        except (ImportError, OSError, RuntimeError) as exc:
            raise TrainError(f"03 §2：torch_npu 加载失败，请核对版本与 CANN 依赖：{exc}") from exc
        npu = getattr(torch, "npu", None)
    if not callable(getattr(npu, "is_available", None)):
        raise TrainError("03 §2：昇腾后端未正确注册 torch.npu.is_available")
    return npu.is_available()


def resolve_device(devices: int) -> torch.device:
    """M3 只支持单进程。多卡（`torch.distributed`、HCCL 后端）是 M4 的事。"""
    if devices != 1:
        raise TrainError(
            f"--devices {devices}：还是只跑单卡。M4 的验收是「昇腾单卡冒烟」，多卡没有写："
            " 方案 昇腾四件实事（三）要求 HCCL 下归约用 fp32、计算用 bf16 配 fp32 主权重，"
            " 才可能达到 03 §3 的 1e-4，而这件事在没有卡的机器上写出来只能是猜测。"
            " 多卡随主矩阵（M8）在昇腾机器上做"
        )
    if _npu_available():
        return torch.device("npu:0")
    if torch.cuda.is_available():
        # 03 §2：不用 CUDA 专属算子。能跑是因为写的都是通用算子，但内网是 NPU，
        # 所以这里只在没有 NPU 时才用它，而且报告里记下来。
        return torch.device("cuda:0")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    """种子。读取顺序、初始化、dropout 都由它决定（03 §3）。"""
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def peak_memory(device: torch.device) -> dict[str, Any]:
    """单卡显存峰值（03 §1 要求报告里有这一项）。

    CPU 上没有这个数。**不编一个数字**：填 null 并写明设备，读报告的人一看就知道这一行
    为什么是空的，而不是以为峰值真的是 0。03 §4.1 的上限本来也是待填。
    """
    npu = getattr(torch, "npu", None)
    if device.type == "npu" and npu is not None:
        return {"device": str(device), "peak_bytes": int(npu.max_memory_allocated(device))}
    if device.type == "cuda":
        return {"device": str(device), "peak_bytes": int(torch.cuda.max_memory_allocated(device))}
    return {
        "device": str(device),
        "peak_bytes": None,
        "note": "CPU 上没有单卡显存峰值这个数；03 §4.1 的上限要在昇腾卡上测（M4）",
    }


@dataclass
class EpochMetrics:
    """一个 epoch 的训练与验证指标（03 §1）。"""

    epoch: int
    train_loss: float
    train_main_bce: float
    n_train: int
    val_loss: float | None = None
    val_auc: float | None = None
    val_ap: float | None = None
    n_val: int = 0
    seconds: float = 0.0
    ema_updates: int = 0
    history_pairs: int | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "train_loss": round(self.train_loss, 6),
            "train_main_bce": round(self.train_main_bce, 6),
            "n_train": self.n_train,
            "val_loss": None if self.val_loss is None else round(self.val_loss, 6),
            "val_auc": None if self.val_auc is None else round(self.val_auc, 6),
            "val_ap": None if self.val_ap is None else round(self.val_ap, 6),
            "n_val": self.n_val,
            "seconds": round(self.seconds, 3),
            **({"ema_updates": self.ema_updates} if self.ema_updates else {}),
            **({"history_pairs": self.history_pairs} if self.history_pairs is not None else {}),
        }


@dataclass
class Scores:
    """一批打分的结果。`user_id` 和 `score` 一一对应，补位行已经剔掉。"""

    user_id: list[str] = field(default_factory=list)
    score: list[float] = field(default_factory=list)
    label: list[float] = field(default_factory=list)

    def append_batch(self, batch: TensorBatch, logit: torch.Tensor) -> None:
        """02 §1：预测和验证使用同一种分数和补位规则，验证复用本批算损失的前向。"""
        prob = torch.sigmoid(logit).detach().cpu().numpy()
        keep = batch.pad_mask.detach().cpu().numpy() > 0
        labels = None
        if batch.label is not None:
            labels = batch.label.detach().cpu().numpy()
        for i, use in enumerate(keep):
            if not use:
                continue
            self.user_id.append(str(batch.user_id[i]))
            self.score.append(float(prob[i]))
            if labels is not None:
                self.label.append(float(labels[i]))

    @property
    def has_labels(self) -> bool:
        return len(self.label) == len(self.score) and bool(self.label)


class CachedBatches:
    """03 §1、§4.1。仅在当前训练进程中按读取器的固定顺序保留张量。"""

    def __init__(
        self, reader: PanelReader | AnchorBatches, device: torch.device, *,
        available_bytes: int, validation: bool,
    ) -> None:
        readers = reader.readers if isinstance(reader, AnchorBatches) else (reader,)
        if not readers or (validation and isinstance(reader, AnchorBatches)):
            raise TrainError("01 §8：训练至少需要一窗，验证只能使用最后一窗")
        for part in readers:
            selection = part.user_filter
            if (
                part.split != "train" or part.task is None
                or selection is None or selection.purpose != "val_split"
                or selection.complement == validation
                or (validation and (part.shuffle or part.auxiliary))
            ):
                raise TrainError("01 §8：缓存只允许已分开的训练用户和未洗牌的主任务验证用户")
        self.device = device
        self.tensor_bytes = 0
        batches = []
        rows = 0
        for batch in reader:
            # 先按训练规定的 dtype 计算大小，预算不足时不能先拷到卡上再检查。
            host = to_tensors(batch)
            if host.label is None:
                raise TrainError("01 §8：监督批次缺少标签")
            size = sum(t.numel() * t.element_size() for t in host if torch.is_tensor(t))
            if self.tensor_bytes + size > available_bytes:
                raise TrainError("03 §4.1：训练与验证的张量合计超出设备缓存预算，可将 --device-cache-mib 设为 0")
            # 主机数组可能是原始分片的视图。CPU 也要独立拷贝，避免持有整片的底层存储。
            values = (
                t.to(device=device, copy=True) if torch.is_tensor(t) else t.copy()
                for t in host
            )
            batches.append(TensorBatch(*values))
            self.tensor_bytes += size
            rows += batch.n_real
        if not batches or len(batches) != sum(map(len, readers)) or rows != reader.n_users:
            raise TrainError("03 §3：设备缓存的批数或真实样本数与读取器不符")
        self.batches = tuple(batches)

    def summary(self) -> dict[str, int]:
        return {"batches": len(self.batches), "tensor_bytes": self.tensor_bytes}


def iter_tensor_batches(
    reader: PanelReader | AnchorBatches | CachedBatches, device: torch.device
) -> Iterator[TensorBatch]:
    if isinstance(reader, CachedBatches):
        if reader.device != device:
            raise TrainError("03 §4.1：缓存张量与训练设备不一致")
        yield from reader.batches
        return
    for batch in reader:
        yield to_tensors(batch, device=device)


def usable_mask(batch: TensorBatch) -> torch.Tensor:
    """(B,) 0/1：这条样本该不该贡献梯度。

    两件事一起掩：补位行（`pad_mask = 0`）和标签未知（01 §8 规则 3，不在该任务人群内）。
    这里只检查主任务。辅助任务是否已经发布由各锚点的读取器逐一决定。
    """
    if batch.label is None:
        return torch.zeros_like(batch.pad_mask)
    label = batch.label[:, 0] if batch.label.ndim == 2 else batch.label
    known = torch.isfinite(label).float()
    return batch.pad_mask * known


def masked_bce(logit: torch.Tensor, batch: TensorBatch) -> tuple[torch.Tensor, float]:
    """按 `usable` 掩码的 BCE。返回 (loss, 参与的样本数)。

    一批里一个样本都用不上时返回 0 和 0：这一批不贡献梯度，但也不该让 loss 变成 nan。
    """
    mask = usable_mask(batch)
    n = float(mask.sum().item())
    if n <= 0:
        return logit.sum() * 0.0, 0.0
    target = batch.label[:, 0] if batch.label.ndim == 2 else batch.label
    label = torch.nan_to_num(target, nan=0.0)
    per_sample = nn.functional.binary_cross_entropy_with_logits(logit, label, reduction="none")
    return (per_sample * mask).sum() / n, n


def historical_loss(model: PanelNet, batch: TensorBatch) -> torch.Tensor:
    """每个用户的五个窗口等权。补位和主任务标签未知者均不提供监督。"""
    if model.window is None:
        raise TrainError("03 §1：历史预测缺少四周编码器")
    pred, target = model.window.historical(batch.numeric, batch.present)
    per_user = nn.functional.smooth_l1_loss(pred, target, reduction="none").mean(dim=1)
    mask = usable_mask(batch)
    return (per_user * mask).sum() / mask.sum().clamp_min(1)


def eligible_history_loss(model: PanelNet, batch: TensorBatch, target: str) -> tuple[torch.Tensor, torch.Tensor]:
    """04 §2、§3：两种辅助目标使用相同的历史片段、主任务训练行和权重。"""
    if model.window is None:
        raise TrainError("03 §1：历史预测缺少四周编码器")
    pred, h, f, valid = model.window.eligible_history(batch.numeric, batch.present)
    if target == "eligible_change":
        change = torch.log1p(f) - torch.log1p(h)
        loss = nn.functional.smooth_l1_loss(pred, change, reduction="none")
    elif target == "eligible_drop_50":
        loss = nn.functional.binary_cross_entropy_with_logits(pred, (2 * f < h).float(), reduction="none")
    else:
        raise TrainError("04 §2：未登记的历史衰减对照")
    # 同一行有多对相邻窗口时先在行内平均，避免对活跃期更长的人重复加权。
    # 没有有效历史对的行只参与原主损失，全空批保留可微的零辅助损失。
    mask = valid.float() * usable_mask(batch)[:, None]
    count = mask.sum(dim=1)
    per_row = (loss * mask).sum(dim=1) / count.clamp_min(1)
    return per_row.sum() / (count > 0).float().sum().clamp_min(1), count.sum()


def fit_normalizer(
    model: PanelNet, readers: Iterable[PanelReader], device: torch.device
) -> dict[str, int]:
    """拟合按位置的归一化统计量，以及分段线性嵌入的分段点。返回每一遍读了多少批。

    统计量算的是特征，所以这条路由 `UsageLedger.open_features(..., use='norm_stats')`
    给出读取器——`cutoff` 因此一定是面板的 `feature_end`（01 §9）。

    **要读两遍。** 第一遍双精度累加 出均值方差，第二遍把归一化后的值灌进直方图取分段点
    （见 `model/norm.py`：分段点取的是归一化之后的尺度）。两遍走的是同一批读取器、同一个
    用途、同一个截止期，所以 `data_usage` 还是一条——`UsageLedger` 在构造读取器时就记过
    账，重新迭代一遍不改变「读了哪些数据、截止期是多少」。
    """
    readers = list(readers)
    counts = {"norm_stats": 0, "bins": 0}

    def batches(key: str) -> Iterator[TensorBatch]:
        for reader in readers:
            for batch in iter_tensor_batches(reader, torch.device('cpu')):
                counts[key] += 1
                yield batch._replace(numeric=model.numeric_columns(batch.numeric))

    model.norm.fit_from_batches(batches("norm_stats"))
    if model.norm.bins.enabled:
        model.norm.fit_bins_from_batches(batches("bins"))
    else:
        model.norm.bins.finalize()
    return counts


@torch.no_grad()
def score_reader(model: PanelNet, reader: PanelReader, device: torch.device) -> Scores:
    """在一个读取器上打分。补位行剔掉，分数是 sigmoid 后的 [0, 1]（02 §1）。"""
    model.eval()
    out = Scores()
    for batch in iter_tensor_batches(reader, device):
        logit = model(batch._replace(label=None))
        out.append_batch(batch, logit)
    return out


@torch.no_grad()
def evaluate(
    model: PanelNet, reader: PanelReader | CachedBatches, device: torch.device
) -> tuple[float | None, float | None, float | None, int]:
    """验证集上的 (loss, auc, ap, 样本数)。只有一类标签时 auc / ap 给 None。"""
    model.eval()
    total, n_total = 0.0, 0.0
    scores = Scores()
    for batch in iter_tensor_batches(reader, device):
        logit = model(batch._replace(label=None))
        scores.append_batch(batch, logit)
        loss, n = masked_bce(logit, batch)
        total += float(loss.item()) * n
        n_total += n
    if not scores.has_labels or len(set(scores.label)) < 2:
        return (total / n_total if n_total else None), None, None, int(n_total)
    y = np.asarray(scores.label, dtype=np.float64)
    s = np.asarray(scores.score, dtype=np.float64)
    return (
        total / n_total if n_total else None,
        float(weighted_auc(y, s)),
        float(weighted_ap(y, s)),
        int(n_total),
    )


def epoch_lr(cfg: TrainConfig, epoch: int) -> float:
    """固定轮次退火。首轮取原学习率，末轮取十分之一，不依赖验证表现。"""
    if not cfg.cosine_decay or cfg.epochs == 1:
        return cfg.lr
    phase = math.pi * (epoch - 1) / (cfg.epochs - 1)
    return cfg.lr * (0.55 + 0.45 * math.cos(phase))


class _ParameterEMA:
    """按主任务有效样本数平滑可训练参数。冻结参数和归一化统计量保持原值。"""

    def __init__(self, model: nn.Module, samples: int):
        self.samples = samples
        self.params = [(p, p.detach().clone()) for p in model.parameters() if p.requires_grad]
        self.updates = 0
        self.finished = False

    @torch.no_grad()
    def record(self, n: float) -> None:
        if self.finished or not (n > 0 and float(n).is_integer()):
            raise TrainError("01 §8、03 §3：每次参数平均必须对应一次非空的有效更新")
        # 尾批、补位和未知标签都影响实际样本数。按样本计时，改变批大小仍能解释衰减尺度。
        alpha = -math.expm1(-n / self.samples)
        for p, avg in self.params:
            avg.mul_(1.0 - alpha).add_(p, alpha=alpha)
        self.updates += 1

    @torch.no_grad()
    def finish(self) -> None:
        if self.finished or not self.updates:
            raise TrainError("03 §3：只有完成过更新的参数平均可以在训练结束时结算一次")
        for p, avg in self.params:
            p.copy_(avg)
        self.finished = True


def train_epochs(
    model: PanelNet,
    *,
    train_reader: PanelReader | AnchorBatches | CachedBatches,
    val_reader: PanelReader | CachedBatches | None,
    cfg: TrainConfig,
    device: torch.device,
) -> list[EpochMetrics]:
    """训满 `cfg.epochs` 个 epoch，取最后的权重。

    没有「挑最好的 epoch」这一步：验证集来自同一个锚点的 train 用户，按它挑 epoch 就是
    内部口径的选模（审视（二）、06§3#2）。
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    ema = _ParameterEMA(model, cfg.ema_samples) if cfg.ema_samples else None
    history: list[EpochMetrics] = []
    for epoch in range(1, cfg.epochs + 1):
        for group in optimizer.param_groups:
            group["lr"] = epoch_lr(cfg, epoch)
        started = time.perf_counter()
        model.train()
        prior_updates = ema.updates if ema is not None else 0
        total, main_total, n_total = 0.0, 0.0, 0.0
        history_pairs = None
        for batch in iter_tensor_batches(train_reader, device):
            optimizer.zero_grad(set_to_none=True)
            if cfg.aux_weight:
                history_only = batch._replace(label=None)
                if model.cfg.first_week != "off":
                    logits, terms = model(history_only, all_tasks=True, week_terms=True)
                    loss, n = first_week_loss(logits, terms, batch.label, batch.pad_mask,
                                              model.cfg.first_week, cfg.aux_weight)
                else:
                    logits = model(history_only, all_tasks=True)
                    if model.cfg.ordinal != "off":
                        loss, n = ordinal_loss(logits, batch.label, batch.pad_mask,
                                               model.cfg.ordinal, cfg.aux_weight)
                    else:
                        loss, n = joint_loss(logits, batch.label, batch.pad_mask, cfg.aux_weight)
                # 沿用同一次前向的主头，不改变梯度和随机数序列。总目标还可能包含区间监督。
                main, n_main = masked_bce(logits[:, 0].detach(), batch)
                if n_main != n:
                    raise TrainError("01 §8：联合监督与主任务损失的有效人数不同")
            else:
                # 与联合训练保持一致，当前标签只交给损失函数（01 §8）。
                loss, n = masked_bce(model(batch._replace(label=None)), batch)
                main = loss.detach()
            if n > 0:
                if cfg.forecast_weight:
                    if cfg.forecast_target == "log_change":
                        extra = historical_loss(model, batch)
                    else:
                        extra, pairs = eligible_history_loss(model, batch, cfg.forecast_target)
                        # 只在轮末同步，避免为统计有效对数而在每个批次阻塞设备。
                        pairs = pairs.long()
                        history_pairs = pairs if history_pairs is None else history_pairs + pairs
                    loss = loss + cfg.forecast_weight * extra
                loss.backward()
                optimizer.step()
                if ema is not None:
                    ema.record(n)
            total += float(loss.item()) * n
            main_total += float(main.item()) * n
            n_total += n
        if n_total <= 0:
            raise TrainError(
                "训练集里没有一个可用样本：检查 --panel 的 labels 表里 split = 'train'"
                " 的人群是不是空的，或者 val_fraction 是不是把人全切到验证集去了"
            )
        # 只在最后一轮验证前写回，后续路由统计、保存和独立推理因此使用同一份权重。
        if ema is not None and epoch == cfg.epochs:
            ema.finish()
        row = EpochMetrics(
            epoch=epoch, train_loss=total / n_total,
            ema_updates=ema.updates - prior_updates if ema is not None else 0,
            history_pairs=int(history_pairs.item()) if history_pairs is not None else None,
            train_main_bce=main_total / n_total, n_train=int(n_total),
        )
        if val_reader is not None:
            row.val_loss, row.val_auc, row.val_ap, row.n_val = evaluate(model, val_reader, device)
        row.seconds = time.perf_counter() - started
        history.append(row)
    return history
