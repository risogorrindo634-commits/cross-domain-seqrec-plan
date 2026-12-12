"""桥数据集的 train / test 切分（01 §8 规则 1 在外网做不到，方案「split 和应评用户清单」）。

两个数据集都只给为 next-item 设计的全局时间切分，没有按用户的 `split` 列，所以由适配器造：
按 `user_id` 的确定性哈希，20% 记 test，同一个用户在同一数据集的所有锚点上归属相同。meta
里 `split_source` 填 `adapter`（问题说明 3）。

**为什么不用 `panel_io.hashing`。** 那里的三套盐（阶梯、验证集、评测分组）是模型侧的用途，
`panel_io/hashing.py` 说得很清楚：共用盐会让两种划分撞在同一批人身上。test 切分是第四种
用途，而且在数据方那一侧，所以单独一个盐、单独一个模块，不往那三套里加；
`tests/test_adapters.py` 查它和那三套都不同。
"""

from __future__ import annotations

import hashlib
from typing import Final, Iterable

import numpy as np

from panel_io.hashing import BUCKETS, SALTS

#: 改动它会让此前所有桥面板的 test 人群变掉，不要改。
SPLIT_SALT: Final[str] = "panel-lab/bridge-split/v1"
TEST_SHARE: Final[float] = 0.20

assert SPLIT_SALT not in SALTS.values()


def split_bucket(user_id: str, dataset: str) -> int:
    """用户 → 0…BUCKETS−1。数据集名也进盐：两个数据集的同号用户不该落进同一边。"""
    payload = f"{SPLIT_SALT}|{dataset}|{user_id}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big") % BUCKETS


def assign(user_ids: Iterable[str], dataset: str, *, test_share: float = TEST_SHARE) -> np.ndarray:
    """返回和 `user_ids` 等长的 `'train'` / `'test'` 数组。"""
    cut = test_share * BUCKETS
    return np.array(
        ["test" if split_bucket(str(u), dataset) < cut else "train" for u in user_ids], dtype=object
    )
