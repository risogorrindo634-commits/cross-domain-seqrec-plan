"""按两个数据集文档里写的 schema 造小样本原始文件，用来跑通和测试整条链路。

为什么有这个文件：沙箱连不上数据集的下载源（代理挡住了），所以真实样本一个字节都没拿到。
链路要能证明自己跑得通，就得有一份「字段名、类型、取值范围、排序方式」都照文档复刻的
假原始数据。所以这里造的样本：

* Yambda：一张 `multi_event.parquet`，字段 uid / item_id / timestamp(uint32) / is_organic(uint8)
  / event_type(字符串枚举) / played_ratio_pct / track_length_seconds，按 (uid, timestamp) 排序，
  timestamp 是相对第一条事件的秒数且都是 5 的整数倍（数据集卡片写的 5 秒分箱）。
* VK-LSVD：每周一个 `week_NN.parquet`，字段 user_id / item_id / timespent / like / dislike /
  share / bookmark / click_on_author / open_comments / place / platform / agent，外加 `metadata/items_metadata.parquet`
  （item_id / author_id / duration）。没有时间戳字段，周只由文件名决定。

造出来的数字是随机的，不代表真实分布，所以任何正例率、列的方差都不能拿这份样本下结论。
它只用来验证「格式对得上、算得出来、校验能过」。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from adapters.weekly import SECONDS_PER_WEEK

def _schedule(u: int, n_weeks: int) -> tuple[int, int]:
    """给第 u 个用户定「哪周起不再活跃」和「哪周起开始点赞」。

    按序号铺开而不是随机抽：churn_4w 的正例是在标签窗口里停下来的人，like_onset 的正例是
    在标签窗口里才第一次点赞的人。随机抽的话某个锚点的窗口里可能一个都不落，面板就过不了
    「train 和 test 都要有正负例」这一条。
    """
    span = max(n_weeks - 4, 1)
    stop = n_weeks if u % 2 else 4 + (u // 2) % span
    like = n_weeks + 99 if u % 3 == 0 else (u // 3) % n_weeks
    return stop, like


YAMBDA_EVENTS = ("listen", "like", "dislike", "unlike", "undislike")
VK_WEEK_FILE = "week_{:02d}.parquet"


def yambda_sample(
    out_dir: Path, *, n_users: int = 400, n_weeks: int = 45, n_items: int = 500, seed: int = 0
) -> Path:
    """写 `<out_dir>/yambda/flat/500m/multi_event.parquet`。每人每周 0–12 条事件。"""
    rng = np.random.default_rng(seed)
    rows: list[pd.DataFrame] = []
    for u in range(n_users):
        # 每人一个活跃度和一个流失周，让 churn_4w 和 drop_50 两个任务都有正有负。强度量级
        # 照真实数据估：5 亿事件 / 10 万用户 / 约 43 周 ≈ 每人每周 100 多条。
        # 三分之一的人只是偶尔来一次。真实数据里这类人不少，而且 churn_4w 的正例主要
        # 就来自他们：连着四周没动静，之后又回来。全是重度用户的话，正例只剩「正好在标签
        # 窗口第一周彻底停掉」这一种，少到 test 一侧凑不出正例。
        rate = rng.uniform(0.05, 0.8) if u % 3 == 1 else rng.uniform(1.0, 120.0)
        # 流失周和开始点赞的周按用户序号均匀铺开，不靠随机：每个锚点的标签窗口里都得有
        # 流失的人和刚开始点赞的人，否则 train/test 两边凑不齐正负例，面板校验就过不了。
        stop_week, like_start = _schedule(u, n_weeks)
        for w in range(min(stop_week, n_weeks)):
            k = int(rng.poisson(rate))
            if not k:
                continue
            # 5 秒精度：先取 5 秒格子，再乘回秒
            slots = rng.integers(0, SECONDS_PER_WEEK // 5, size=k) + w * (SECONDS_PER_WEEK // 5)
            ts = np.sort(slots.astype(np.int64) * 5)
            p = (
                [0.88, 0.06, 0.03, 0.02, 0.01]
                if w >= like_start
                else [0.94, 0.0, 0.03, 0.02, 0.01]
            )
            et = rng.choice(YAMBDA_EVENTS, size=k, p=p)
            rows.append(
                pd.DataFrame(
                    {
                        "uid": np.full(k, u, dtype=np.uint32),
                        "item_id": rng.integers(0, n_items, size=k).astype(np.uint32),
                        "timestamp": ts.astype(np.uint32),
                        "is_organic": rng.integers(0, 2, size=k).astype(np.uint8),
                        "event_type": et,
                        "played_ratio_pct": np.where(
                            et == "listen", rng.integers(0, 120, size=k), 0
                        ).astype(np.uint16),
                        "track_length_seconds": rng.integers(60, 400, size=k).astype(np.uint16),
                    }
                )
            )
    frame = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    frame = frame.sort_values(["uid", "timestamp"], kind="stable").reset_index(drop=True)
    target = Path(out_dir) / "yambda" / "flat" / "500m"
    target.mkdir(parents=True, exist_ok=True)
    path = target / "multi_event.parquet"
    frame.to_parquet(path, index=False, row_group_size=50_000)
    return path


def vk_sample(
    out_dir: Path, *, n_users: int = 400, n_weeks: int = 26, n_items: int = 8000, seed: int = 0
) -> Path:
    """写 `<out_dir>/vk_lsvd/ur0.01/` 下的周文件和 `metadata/items_metadata.parquet`。

    一个用户看过的视频在整份数据里只出现一次（数据集论文说的「只留首次交互」），所以这里
    也按 (user, item) 去重，不让同一对跨周重复。
    """
    rng = np.random.default_rng(seed + 1)
    root = Path(out_dir) / "vk_lsvd"
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    authors = rng.integers(0, max(n_items // 8, 1), size=n_items)
    pd.DataFrame(
        {
            "item_id": np.arange(n_items, dtype=np.uint32),
            "author_id": authors.astype(np.uint32),
            "duration": rng.integers(5, 255, size=n_items).astype(np.uint8),
        }
    ).to_parquet(root / "metadata" / "items_metadata.parquet", index=False)

    seen: dict[int, set[int]] = {u: set() for u in range(n_users)}
    rates = np.where(
        np.arange(n_users) % 3 == 1, rng.uniform(0.05, 0.8, size=n_users), rng.uniform(1.0, 100.0, size=n_users)
    )
    sched = [_schedule(u, n_weeks) for u in range(n_users)]
    stops = np.array([s for s, _ in sched])
    like_start = np.array([l for _, l in sched])
    first = root
    for w in range(n_weeks):
        parts: list[pd.DataFrame] = []
        for u in range(n_users):
            if w >= stops[u]:
                continue
            k = int(rng.poisson(rates[u]))
            if not k:
                continue
            cand = rng.integers(0, n_items, size=k * 3)
            items = [int(i) for i in cand if int(i) not in seen[u]][:k]
            if not items:
                continue
            seen[u].update(items)
            n = len(items)
            parts.append(
                pd.DataFrame(
                    {
                        "user_id": np.full(n, u, dtype=np.uint32),
                        "item_id": np.array(items, dtype=np.uint32),
                        "timespent": rng.integers(0, 256, size=n).astype(np.uint8),
                        "like": (rng.random(n) < (0.06 if w >= like_start[u] else 0.0)).astype(np.uint8),
                        "dislike": (rng.random(n) < 0.02).astype(np.uint8),
                        "share": (rng.random(n) < (0.02 if w >= like_start[u] else 0.0)).astype(np.uint8),
                        "bookmark": (rng.random(n) < (0.03 if w >= like_start[u] else 0.0)).astype(np.uint8),
                        "click_on_author": (rng.random(n) < 0.04).astype(np.uint8),
                        "open_comments": (rng.random(n) < 0.05).astype(np.uint8),
                        "place": rng.integers(0, 24, size=n).astype(np.uint8),
                        "platform": rng.integers(0, 11, size=n).astype(np.uint8),
                        "agent": rng.integers(0, 29, size=n).astype(np.uint8),
                    }
                )
            )
        frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        sub = root / "subsamples" / "ur0.01" / ("validation" if w == n_weeks - 1 else "train")
        sub.mkdir(parents=True, exist_ok=True)
        path = sub / VK_WEEK_FILE.format(w)
        frame.to_parquet(path, index=False)
        if w == 0:
            first = path
    return first


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python3 -m adapters.sample",
        description="造文档 schema 的小样本原始文件（不是真实数据，只用来跑通链路）",
    )
    ap.add_argument("dataset", choices=["yambda", "vk_lsvd", "both"])
    ap.add_argument("--out", required=True, help="原始目录，和 adapters.download --out 同一个位置")
    ap.add_argument("--users", type=int, default=400)
    ap.add_argument("--weeks", type=int, default=0, help="0 = 各数据集的默认周数")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if args.dataset in ("yambda", "both"):
        p = yambda_sample(out, n_users=args.users, n_weeks=args.weeks or 45, seed=args.seed)
        print(f"写好 {p}")
    if args.dataset in ("vk_lsvd", "both"):
        p = vk_sample(out, n_users=args.users, n_weeks=args.weeks or 26, seed=args.seed)
        print(f"写好 {p.parent.parent} 下的周文件")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
