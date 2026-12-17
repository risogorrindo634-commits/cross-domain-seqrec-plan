"""`panel-eval` 命令行。

两个子命令：

- `samples`：把 02 §8 的七个判定样例和三个前提样例跑一遍，打印结论对不对。这是评测器
  的自检，不需要任何数据，CI 和 `tools/selftest` 都从这里起。
- `compare`：正式比较，产出 `comparison.json`。

每次启动先按 00§5.1 核对两份哈希清单（`panel_io.integrity`）。清单存在但不一致就拒绝运行；
清单缺失时照常运行，`comparison.json` 的 `integrity.status` 记为 `development`，只作开发用途。
`compare --formal` 缺清单也拒绝。

`compare` 还按 02§6 前提 2 核对候选与对照的读取记录 `access_log.json`（见 `evaluator/access.py`）。
签名密钥和登记目录只从 `--key` / `--registry` 显式参数来（03§1）。两者缺一时：清单齐全或
`--formal` 就拒绝判定，开发阶段只记 note 并把 `registrable` 压成 False。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluator.access import check_access_logs
from evaluator.compare import compare
from evaluator.premise import RunDir, parse_data_usage
from evaluator.samples import load_judgement_samples, load_premise_samples
from evaluator.verdict import DEFAULT_DELTA, Expect, direction, question_verdict
from panel_io import integrity
from panel_io.tables import open_panel


def _cmd_samples(args: argparse.Namespace) -> int:
    bad = 0
    for s in load_judgement_samples():
        got_dir = direction(s.pairs, s.sigma0, n_seeds_cand=s.n_seeds_candidate, n_seeds_ref=s.n_seeds_reference)
        got_hi = question_verdict(
            Expect("更高"), s.pairs, s.sigma0, n_seeds_cand=s.n_seeds_candidate, n_seeds_ref=s.n_seeds_reference
        )
        got_nl = question_verdict(
            Expect("不低于", delta=s.delta),
            s.pairs,
            s.sigma0,
            n_seeds_cand=s.n_seeds_candidate,
            n_seeds_ref=s.n_seeds_reference,
        )
        ok = (got_dir, got_hi, got_nl) == (s.direction, s.expect_higher, s.expect_not_lower)
        bad += 0 if ok else 1
        mark = "✓" if ok else "✗"
        print(f"{mark} 样例 {s.id}：方向 {got_dir}（期望 {s.direction}）、更高 {got_hi}、不低于 {got_nl}")
        if not ok:
            print(f"    期望：{s.direction} / {s.expect_higher} / {s.expect_not_lower}")
    print()
    for case in load_premise_samples():
        print(f"- 前提样例 {case['id']}（{case['situation']}）→ mode = {case['mode']}：{case['expect']}")
    print()
    print("02 §8 判定样例：全部复现" if not bad else f"02 §8 判定样例：{bad} 个不符")
    return 1 if bad else 0


def _run_dir(root: Path, name: str) -> RunDir:
    """按约定读一个配置的多个种子：`<root>/seed_<i>/{train_report.json,result_*.csv}`。"""
    seed_dirs = sorted(p for p in root.glob("seed_*") if p.is_dir())
    if not seed_dirs:
        raise SystemExit(f"{root} 下没有 seed_<i> 目录")
    seeds: list[int] = []
    usage = []
    paths = []
    reports = []
    for d in seed_dirs:
        seeds.append(int(d.name.split("_", 1)[1]))
        report_path = d / "train_report.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
        reports.append(report)
        usage.extend(parse_data_usage(report.get("data_usage", [])))
        paths.append(d)
    return RunDir(
        name=name,
        seeds=tuple(seeds),
        usage=tuple(usage),
        prediction_paths=tuple(paths),
        reports=tuple(reports),
    )


def _parse_source_cutoffs(items: list[str] | None) -> dict[str, int]:
    """解析受保护命令行传入的跨域源域上限 `<dataset>=<period>`（01§9）。"""
    out: dict[str, int] = {}
    for raw in items or []:
        name, sep, val = raw.partition("=")
        name = name.strip()
        if not sep or not name:
            raise SystemExit(f"01§9：--source-cutoff 格式应为 <dataset>=<int>，收到 {raw!r}")
        try:
            period = int(val)
        except ValueError as exc:
            raise SystemExit(f"01§9：--source-cutoff 周期号必须是整数，收到 {raw!r}") from exc
        if name in out:
            raise SystemExit(f"01§9：--source-cutoff 重复声明源域 {name!r}")
        out[name] = period
    return out


def _cmd_compare(args: argparse.Namespace) -> int:
    meta, source = open_panel(args.panel)
    cand = _run_dir(args.candidate, "candidate")
    ref = _run_dir(args.reference, "reference")
    expect = Expect(args.expect, delta=args.delta)
    source_cutoffs = _parse_source_cutoffs(args.source_cutoff)
    # 02§6 前提 2：清单齐全（不是开发档）或显式 --formal，缺记录或含开发态产物就拒判；否则降为参考。
    strict = args.formal or args.integrity.status != "development"
    access = [
        check_access_logs(
            run,
            meta,
            side=side,
            view=args.view,
            key_path=args.key,
            registry=args.registry,
            strict=strict,
            task=args.task,
            require_verified_integrity=strict,
            expected_env_id=args.integrity.env.env_id if strict else None,
            source_cutoffs=source_cutoffs,
        )
        for run, side in ((cand, "candidate"), (ref, "reference"))
    ]
    comp = compare(
        meta,
        source,
        cand,
        ref,
        task=args.task,
        expect=expect,
        view=args.view,
        n_boot=args.n_boot,
        seed=args.seed,
        diagnostic=args.diagnostic,
        access=access,
        integrity_status=args.integrity.status,
    )
    payload = comp.to_json()
    payload["integrity"] = args.integrity.to_json()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "comparison.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"{comp.panel} / {comp.task} / {comp.view}  mode = {comp.mode}")
        print(f"  · 00§5.1 哈希核对：{args.integrity.status}")
        for r in comp.access:
            print(f"  · 02§6 前提 2 读取记录（{r.side}）：{r.status}")
        for note in comp.notes:
            print(f"  · {note}")
        for f in comp.premise_failures:
            print(f"  ✗ [{f.side}] {f.detail}")
        print(comp.summary())
    return 0 if comp.mode in ("judged", "diagnostic", "reference_only") else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="panel-eval", description="评测器（契约 02）")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_samples = sub.add_parser("samples", help="跑 02 §8 的固定验收样例")
    p_samples.set_defaults(fn=_cmd_samples)

    p_cmp = sub.add_parser("compare", help="正式比较，产出 comparison.json")
    p_cmp.add_argument("--panel", type=Path, required=True, help="评测锚点目录")
    p_cmp.add_argument("--task", required=True)
    p_cmp.add_argument("--candidate", type=Path, required=True, help="候选的 run 根目录")
    p_cmp.add_argument("--reference", type=Path, required=True, help="对照的 run 根目录")
    p_cmp.add_argument("--expect", choices=["更高", "不低于", "只报方向"], default="更高")
    p_cmp.add_argument("--delta", type=float, default=DEFAULT_DELTA, help="不低于问题的退化幅度 δ")
    p_cmp.add_argument("--view", choices=["oot", "internal"], default="oot")
    p_cmp.add_argument("--n-boot", dest="n_boot", type=int, default=1000)
    p_cmp.add_argument("--seed", type=int, default=0)
    p_cmp.add_argument("--diagnostic", action="store_true", help="02 §2.3 排障口径，不登记")
    p_cmp.add_argument("--out", type=Path, default=None)
    p_cmp.add_argument("--json", action="store_true")
    p_cmp.add_argument(
        "--key", type=Path, default=None, help="启动器签名密钥文件（03§1.1 第 3 条），核对读取记录用"
    )
    p_cmp.add_argument(
        "--registry", type=Path, default=None, help="启动器的登记目录，里面有读取记录副本"
    )
    p_cmp.add_argument(
        "--source-cutoff",
        action="append",
        default=[],
        metavar="DATASET=PERIOD",
        help="01§9：预登记的跨域源域开发锚点截止期（只从受保护参数来，不采信自报）",
    )
    p_cmp.add_argument(
        "--formal", action="store_true", help="正式运行：缺少 00§5.1 的任一哈希清单即拒绝"
    )
    p_cmp.set_defaults(fn=_cmd_compare)

    args = parser.parse_args(argv)
    args.integrity = integrity.require("panel-eval", formal=getattr(args, "formal", False))
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
