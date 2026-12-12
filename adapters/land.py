"""`python3 -m adapters.land`：原始文件 → 周表中间表。

落地分成两步而不是一步到面板，是因为一份原始数据要喂七个锚点（方案「锚点设计」）。周表
扫一遍原始文件就固定下来，之后每个锚点只是在周表上切窗口；一步到底的话，七个锚点就得把
几 GB 的原始数据扫七遍，而且每次扫出来的数都得自己再对一遍是不是同一份。

中间表落在 `<out>/<dataset>/`，里面是 weekly.parquet 加 weekly_meta.json。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from adapters.weekly import WeeklyError


def land(dataset: str, raw_dir: Path, out_dir: Path, **kwargs: Any) -> dict[str, Any]:
    """`out_dir` 是中间表的根目录，这个数据集的表落在 `<out_dir>/<dataset>/`。"""
    out_dir = Path(out_dir) / dataset
    if dataset == "yambda":
        from adapters.yambda.land import land as _land

        return _land(raw_dir, out_dir, **kwargs)
    if dataset == "vk_lsvd":
        from adapters.vk_lsvd.land import land as _land

        allowed = {k: v for k, v in kwargs.items() if k in ("max_rows_per_week", "log")}
        unused = sorted(set(kwargs) - set(allowed))
        if unused:
            raise WeeklyError(f"vk_lsvd 不认这些参数：{unused}（没有时间戳，见 adapters.vk_lsvd）")
        return _land(raw_dir, out_dir, **allowed)
    raise WeeklyError(f"不认识的数据集 {dataset!r}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m adapters.land", description="原始文件 → 周表中间表")
    ap.add_argument("dataset", choices=["yambda", "vk_lsvd"])
    ap.add_argument("--raw", required=True, help="adapters.download --out 下那个数据集的目录")
    ap.add_argument("--out", required=True, help="中间表根目录，会写到 <out>/<dataset>/")
    ap.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="yambda：最多读多少行就停（样本跑通用）；vk_lsvd 下是每周最多读多少行",
    )
    ap.add_argument("--batch-rows", type=int, default=5_000_000, help="yambda：一次读多少行")
    ap.add_argument(
        "--timestamp-unit",
        choices=["auto", "seconds", "5s"],
        default="auto",
        help="yambda：timestamp 一格是 1 秒（seconds）还是 5 秒（5s）。auto 按跨度判，见 adapters.yambda",
    )
    ap.add_argument(
        "--week-offset-seconds",
        type=int,
        default=0,
        help="yambda：把周边界整体挪几秒。时间戳是相对首事件的，没有自然周一，见 adapters.yambda",
    )
    args = ap.parse_args(argv)
    kwargs: dict[str, Any] = {}
    if args.dataset == "yambda":
        kwargs = {
            "batch_rows": args.batch_rows,
            "max_rows": args.max_rows,
            "timestamp_unit": args.timestamp_unit,
            "week_offset_seconds": args.week_offset_seconds,
        }
    else:
        kwargs = {"max_rows_per_week": args.max_rows}
    checks = land(args.dataset, Path(args.raw), Path(args.out), **kwargs)
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
