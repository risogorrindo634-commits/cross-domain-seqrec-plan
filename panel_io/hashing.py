"""确定性哈希。**三套用途各用各的盐，不共用一个函数。**

这一条是技术实现方案里专门点出来的坑（审视（三））。本仓有三处要按 `user_id` 做确定性
划分：

1. 低资源阶梯的子采样（1% / 10% / 100%）；
2. 01 §8 规则 2 允许的、在 `train` 里再切一份验证集；
3. 评测侧的分组（如果以后要按人群分层看结果）。

三者共用一个哈希的后果很具体：10% 阶梯取到的那批用户，正好就是验证集里的那批，
于是"小数据上也有提升"这个结论里混进了一个选择效应，而且从指标上看不出来。所以这里
把用途写进盐，并且不提供"不带用途的哈希"这种入口。

哈希用 blake2b，不用内置 `hash()`：后者按进程随机化，换一次进程结果就变。
"""

from __future__ import annotations

import hashlib
from typing import Final, Literal

Purpose = Literal["ladder", "val_split", "eval_group"]

#: 每个用途一个固定盐。改动任何一个都会让此前所有的划分失效，所以不要改。
SALTS: Final[dict[str, str]] = {
    "ladder": "panel-lab/ladder/v1",
    "val_split": "panel-lab/val-split/v1",
    "eval_group": "panel-lab/eval-group/v1",
}

#: 分桶数。取 10000 是为了 1% 这一档也有足够分辨率。
BUCKETS: Final[int] = 10_000


def bucket(user_id: str, purpose: Purpose, *, extra_salt: str = "") -> int:
    """把一个 `user_id` 映射到 0…BUCKETS−1。同一用途下结果永远一样。"""
    if purpose not in SALTS:
        raise ValueError(f"用途必须是 {tuple(SALTS)} 之一，得到 {purpose!r}")
    payload = f"{SALTS[purpose]}|{extra_salt}|{user_id}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big") % BUCKETS


def keep_fraction(user_id: str, fraction: float, purpose: Purpose, *, extra_salt: str = "") -> bool:
    """这个用户是否落在 `fraction` 这一档里。

    嵌套性是刻意的：1% 的用户一定也在 10% 里，10% 的一定也在 100% 里。低资源阶梯要
    的就是这个——否则阶梯之间的差异里混着换人群的影响。
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction 必须在 0…1，得到 {fraction}")
    if fraction >= 1.0:
        return True
    return bucket(user_id, purpose, extra_salt=extra_salt) < fraction * BUCKETS
