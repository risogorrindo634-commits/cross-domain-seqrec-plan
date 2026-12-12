"""`python3 -m adapters.build_panel`：周表中间表 → 一个或多个锚点面板。

面板写完就过 `panel_io.validate`，再经 `UsageLedger` 读回一遍（见 adapters.panel）。锁箱锚点
A04 要显式加 `--allow-locked`：方案规定它只在定稿那一次解锁，手滑把它跟其他锚点一起生成，
后面所有在它上面调过的东西都不算数了。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from adapters.anchors import ANCHORS, get_anchor
from adapters.panel import PanelBuildError, SHARD_USERS, build_panel, ensure_weekly


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m adapters.build_panel", description="周表 → 锚点面板")
    ap.add_argument("dataset", choices=sorted({a.dataset for a in ANCHORS}))
    ap.add_argument("--weekly", required=True, help="adapters.land --out 下那个数据集的目录")
    ap.add_argument("--out", required=True, help="面板根目录，会写到 <out>/<dataset>/<anchor>/")
    ap.add_argument(
        "--anchor",
        action="append",
        default=None,
        help="锚点名，可以给多次；不给就生成这个数据集除锁箱锚点以外的全部",
    )
    ap.add_argument("--overwrite", action="store_true", help="覆盖已有的面板目录")
    ap.add_argument("--allow-locked", action="store_true", help="允许生成锁箱锚点（方案：只在定稿时解锁）")
    ap.add_argument("--shard-users", type=int, default=SHARD_USERS)
    args = ap.parse_args(argv)

    if args.anchor:
        specs = [get_anchor(args.dataset, name) for name in args.anchor]
    else:
        specs = [a for a in ANCHORS if a.dataset == args.dataset and a.role != "locked"]
    locked = [s.name for s in specs if s.role == "locked"]
    if locked and not args.allow_locked:
        raise SystemExit(f"锚点 {locked} 是锁箱锚点，要生成就显式加 --allow-locked")

    store_dir = Path(args.weekly)
    out = []
    for spec in specs:
        # 每个锚点开一份新的 store，读取登记才不会混在一起
        store = ensure_weekly(store_dir)
        try:
            out.append(
                build_panel(
                    store,
                    spec,
                    Path(args.out),
                    overwrite=args.overwrite,
                    shard_users=args.shard_users,
                    log=lambda _s: None,
                )
            )
        except PanelBuildError as exc:
            raise SystemExit(f"{spec.dataset}/{spec.name} 没生成出来：{exc}") from exc
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
