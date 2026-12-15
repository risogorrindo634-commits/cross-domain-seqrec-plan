"""多阈值监督。各分数以主风险 logit 为中心，只有主头会在推理时运行。"""

import torch
from torch.nn import functional as F

from model.errors import ModelError
from model.joint import joint_loss
from panel_io.repertoire import TASKS, TRAIN_ENDS

# 阈值依次为 2、4、6、7、8、9、10、12、14 个十六分之一。
# 4 和 8 分别沿用 drop_75 和主任务，避免重复监督。
POSITIONS = (4, 3, 5, 6, 0, 7, 8, 9, 10)


def check_windows(metas):
    """四周任务和首周静默各自按真实观察长度登记。"""
    if [(m.anchor, m.feature_end) for m in metas] != list(TRAIN_ENDS.items()):
        raise ModelError("01 §8、§9：阈值训练只使用按时间排列的早期三窗")
    for meta in metas:
        for name in TASKS:
            start = meta.feature_end + 1
            end = start if name == "silent_1w" else start + 3
            spec = meta.tasks.get(name)
            if spec is None or (
                spec.label_start,
                spec.label_end,
                spec.available_at,
            ) != (start, end, end):
                raise ModelError("01 §8、§9：阈值任务的标签起止周或可用日期不一致")


def ordered(raw):
    """将九个阈值的概率参数化为单调上升。主头不受其他头反向重算。"""
    if raw.ndim != 2 or raw.size(1) != len(TASKS):
        raise ModelError("01 §8：阈值输出宽度与任务顺序不符")
    center = raw[:, 0]

    # 中心两侧较窄的档间距小。无论参数如何变化都保留正间隔。
    def step(j, scale):
        return scale * (F.softplus(raw[:, j]) + 0.0001)

    b7 = center - step(6, 0.4)
    b6 = b7 - step(5, 0.4)
    b4 = b6 - step(3, 0.8)
    b2 = b4 - step(4, 0.8)
    b9 = center + step(7, 0.4)
    b10 = b9 + step(8, 0.4)
    b12 = b10 + step(9, 0.8)
    b14 = b12 + step(10, 0.8)
    return torch.stack(
        (center, raw[:, 1], raw[:, 2], b4, b2, b6, b7, b9, b10, b12, b14), 1
    )


def ordered_columns(tensor):
    return torch.stack([tensor[:, i] for i in POSITIONS], 1)


def log_mass(ordered_values):
    """十个区间各自的对数概率。两端使用尾概率，中间避免直接相减饱和的 sigmoid。"""
    z = ordered_columns(ordered_values)
    lo, hi = z[:, :-1], z[:, 1:]
    gap = (hi - lo).clamp_min(1e-7)
    middle = -F.softplus(-hi) - F.softplus(lo) + torch.log(-torch.expm1(-gap))
    return torch.cat((-F.softplus(-z[:, :1]), middle, -F.softplus(z[:, -1:])), dim=1)


def objective(logits, labels, pad_mask, mode, aux_weight):
    if (
        mode not in ("control", "mass")
        or labels is None
        or logits.shape != labels.shape
        or logits.ndim != 2
        or logits.size(1) != len(TASKS)
        or pad_mask.shape != (len(labels),)
    ):
        raise ModelError("01 §8、03 §1：阈值分布训练的分组、任务或补位不合法")
    original, n = joint_loss(
        logits[:, :4].contiguous(), labels[:, :4].contiguous(), pad_mask, aux_weight
    )
    if mode == "control":
        return original, n
    usable = pad_mask.bool() & torch.isfinite(labels[:, 0])
    y = ordered_columns(labels)
    complete = usable & torch.isfinite(y).all(1)
    safe = torch.where(complete[:, None], y, torch.zeros_like(y))
    # 严格小于阈值的标记只允许由 0 变 1。输入视图另有逐行检查。
    positions = torch.cat(
        (safe[:, :1], safe[:, 1:] - safe[:, :-1], 1 - safe[:, -1:]), dim=1
    )
    loss = -(positions * log_mass(logits)).sum(1)
    weight = complete.float()
    return original + 0.25 * (loss * weight).sum() / weight.sum().clamp_min(1.0), n
