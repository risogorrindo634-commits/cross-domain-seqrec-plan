"""启动器命令行（03§1.1）。

    python -m launcher train   --key <密钥文件> --registry <登记目录> [--question-id <id>] [--formal]
                               --panel <训练视图> [...] --task <name> --out <dir> --seed <int>
                               [--pretrain-panel <推理视图> ...] [--init <model_dir>]
                               [--devices <n>] [--recipe <file>] [-- <原样转发给入口的参数>]
    python -m launcher predict --key <密钥文件> --registry <登记目录> [--question-id <id>] [--formal]
                               --model <dir> --panel <推理视图> --task <name> --out <dir>
                               [-- <原样转发给入口的参数>]

`--` 之后的参数原样转发给 `train.py` / `predict.py`，例如 `--quiet`。转发的参数也写进读取记录。
退出码与子进程一致；启动前的检查不过返回 2。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from launcher.core import LaunchError, LaunchRequest, launch


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--key", type=Path, required=True, help="签名密钥文件，权限 0600")
    p.add_argument("--registry", type=Path, required=True, help="受保护的登记目录")
    p.add_argument("--question-id", default=None, help="已登记问题的 ID（02§6）")
    p.add_argument("--formal", action="store_true", help="正式运行：缺任一哈希清单或 ENV_LOCK 即拒绝")
    p.add_argument("--task", required=True)
    p.add_argument("--out", type=Path, required=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="launcher", description="受保护的启动器（03§1.1）")
    sub = parser.add_subparsers(dest="role", required=True)
    tr = sub.add_parser("train")
    _common(tr)
    tr.add_argument("--panel", type=Path, action="append", required=True)
    tr.add_argument("--pretrain-panel", type=Path, action="append", default=[])
    tr.add_argument("--seed", type=int, required=True)
    tr.add_argument("--init", type=Path, default=None)
    tr.add_argument("--devices", type=int, default=1)
    tr.add_argument("--recipe", type=Path, default=None)
    pr = sub.add_parser("predict")
    _common(pr)
    pr.add_argument("--model", type=Path, required=True)
    pr.add_argument("--panel", type=Path, action="append", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1 :]
    a = build_parser().parse_args(argv)
    req = LaunchRequest(
        role=a.role, out=a.out, key=a.key, registry=a.registry, task=a.task, panels=a.panel,
        seed=getattr(a, "seed", None), pretrain_panels=getattr(a, "pretrain_panel", []),
        init=getattr(a, "init", None), model=getattr(a, "model", None), recipe=getattr(a, "recipe", None),
        devices=getattr(a, "devices", 1), question_id=a.question_id, formal=a.formal, extra_args=extra,
    )
    try:
        log = launch(req)
    except LaunchError as exc:
        print(f"launcher：{exc}", file=sys.stderr)
        return 2
    print(f"launcher：{log['role']} run_id={log['run_id']} exit={log['exit_code']} 卡时={log['card_hours']}")
    if log["self_report"].get("undeclared"):
        print(f"launcher：自报 data_usage 未申报的挂载 {log['self_report']['undeclared']}", file=sys.stderr)
    return int(log["exit_code"])
