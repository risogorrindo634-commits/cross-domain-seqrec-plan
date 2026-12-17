"""改完代码后的一键自检：把 AGENTS.md 第五节的四条命令按顺序跑完，最后汇总。

    python3 -m tools.check            # doctor、pytest、selftest、判定样例，四条都跑
    python3 -m tools.check --quick    # 只跑 doctor、判定样例和守红线的那几组测试，几分钟内出结果
    python3 -m tools.check --full     # 四条都跑，pytest 加 --require-full-suite（完整验收）

每一步都是独立子进程，退出码原样记下；任何一步失败，总退出码为 1。它不替代任何一条命令，
只是省得逐条敲、逐条看。昇腾上的 `tools.ascend_check` 要传卡容量，不在这里跑。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

#: --quick 跑的测试：三条红线和判定前提的反例，加本仓的完整性核对与预算账本。
QUICK_TESTS: tuple[str, ...] = (
    "tests/test_usage_ledger.py", "tests/test_integrity.py", "tests/test_premise.py",
    "tests/test_access_log.py", "tests/test_verdict_samples.py", "tests/test_doctor.py",
    "tests/test_publish.py", "tests/test_m9_ledger.py",
    "tests/test_drill.py", "tests/test_m9_bundle.py", "tests/test_m9_publication.py", "tests/test_m9_windows.py",
)


def steps(quick: bool, full: bool) -> list[tuple[str, list[str]]]:
    py = sys.executable
    plan = [("doctor", [py, "-m", "tools.doctor"])]
    if quick:
        plan.append(("pytest（红线子集）", [py, "-m", "pytest", "-q", *QUICK_TESTS]))
    else:
        extra = ["--require-full-suite"] if full else []
        plan += [("pytest", [py, "-m", "pytest", "-q", "-rs", "tests/", *extra]),
                 ("selftest", [py, "-m", "tools.selftest"])]
    plan.append(("判定样例", [py, "-m", "evaluator.cli", "samples"]))
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    args = parser.parse_args(argv)
    results = []
    for name, cmd in steps(args.quick, args.full):
        print(f"== {name}: {' '.join(cmd[1:])}", flush=True)
        start = time.monotonic()
        code = subprocess.run(cmd).returncode
        results.append((name, code, time.monotonic() - start))
    print("\n== 汇总")
    for name, code, secs in results:
        print(f"{'✓' if code == 0 else '✗'} {name}（退出码 {code}，{secs:.0f} 秒）")
    return 0 if all(code == 0 for _, code, _ in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
