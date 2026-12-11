"""`panel-io` 命令行：`validate`、`describe`、`synth`。

`validate` 的退出码就是契约 03 §5 那句"遇到不符合 01 的输入直接报错"：有违规就非零。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from panel_io.meta import MetaError, PanelMeta
from panel_io.synth import SynthConfig, make_panel
from panel_io.tables import PanelIOError, open_panel
from panel_io.validate import validate_source


def _cmd_validate(args: argparse.Namespace) -> int:
    meta, source = open_panel(args.anchor_dir)
    violations = validate_source(meta, source)
    if args.json:
        print(
            json.dumps(
                {
                    "panel": meta.panel_id,
                    "ok": not violations,
                    "violations": [
                        {"rule_id": v.rule_id, "rule": v.rule, "detail": v.detail} for v in violations
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(f"面板 {meta.panel_id}（{source.describe()}）")
        for v in violations:
            print(f"✗ {v.rule}\n    {v.detail}")
        print("通过：没有违规" if not violations else f"未通过：{len(violations)} 条违规")
    return 1 if violations else 0


def _cmd_describe(args: argparse.Namespace) -> int:
    meta = PanelMeta.load(args.anchor_dir)
    kinds = {k: len(meta.columns_of(k)) for k in ("numeric", "enum", "hist_label")}  # type: ignore[arg-type]
    print(f"{meta.panel_id}  契约 {meta.contract_version}")
    print(f"  周期：{meta.period_unit} × {meta.n_periods}（{meta.feature_start}…{meta.feature_end}），锚点 e = {meta.anchor_period}")
    print(f"  列：数值 {kinds['numeric']}、枚举 {kinds['enum']}、历史标签 {kinds['hist_label']}、静态 {len(meta.static)}")
    print(f"  split 来源：{meta.split_source}")
    for name, task in meta.tasks.items():
        print(
            f"  任务 {name}：标签 {task.label_start}…{task.label_end}，可用期 {task.available_at}，"
            f"应评 {task.eval_users.n} 人（{task.eval_users.source}）"
        )
    for art in meta.fitted:
        print(f"  拟合产物 {art.name}：最晚用到周期 {art.max_period}")
    return 0


def _cmd_synth(args: argparse.Namespace) -> int:
    panel = make_panel(SynthConfig(n_users=args.users, n_periods=args.periods, seed=args.seed))
    panel.write(args.out)
    print(f"写出合成面板到 {args.out}（{args.users} 用户 × {args.periods} 周期）")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="panel-io", description="面板读写与校验（契约 01）")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_validate = sub.add_parser("validate", help="按 01 §10 逐条检查一个锚点目录")
    p_validate.add_argument("anchor_dir", type=Path)
    p_validate.add_argument("--json", action="store_true")
    p_validate.set_defaults(fn=_cmd_validate)

    p_describe = sub.add_parser("describe", help="打印 meta.json 的摘要")
    p_describe.add_argument("anchor_dir", type=Path)
    p_describe.set_defaults(fn=_cmd_describe)

    p_synth = sub.add_parser("synth", help="造一个合法的小面板（给 selftest 用）")
    p_synth.add_argument("out", type=Path)
    p_synth.add_argument("--users", type=int, default=200)
    p_synth.add_argument("--periods", type=int, default=12)
    p_synth.add_argument("--seed", type=int, default=0)
    p_synth.set_defaults(fn=_cmd_synth)

    args = parser.parse_args(argv)
    try:
        return int(args.fn(args))
    except (PanelIOError, MetaError) as exc:
        # 少一个按需依赖、或者 meta.json 结构不对，都不该让人去读 traceback。
        print(f"panel-io: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
