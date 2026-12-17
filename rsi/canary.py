"""M9§7：验证已有评测器的行为。输入全部为开发区生成的合成数据。"""

from pathlib import Path
import subprocess
import tempfile

from rsi.artifact_check import check_usage, premise
from rsi.guard import argv, SOURCE
from rsi.schema import Blocked, decode, digest, read


def _call(code: Path, module: str, *args, status=0, slot=None):
    proc = subprocess.run(argv(module, *args, slot=slot), cwd=code, capture_output=True, timeout=300)
    premise(proc.returncode == status, f"合成演练命令异常 {module}")
    return proc.stdout


def _reject_unsafe():
    entry = {"use": "finetune", "reads": "labels:churn", "split": "train", "cutoff": 15}
    allowed = {"ledger": {"unsafe_read": []}, "data_usage": [entry]}
    check_usage(allowed)
    for override in ({"unsafe_read": False}, {"ledger": {"unsafe_read": [{"use": "finetune"}]}},
                     {"data_usage": [dict(entry, split="test")]}):
        try:
            check_usage({**allowed, **override})
        except Blocked as exc:
            if exc.code == "PREMISE_FAILED":
                continue
        raise Blocked("01§8：越权报告未被拦截", "PREMISE_FAILED")


def examples(code: Path, tmp: Path) -> dict:
    """纯合成反例可独立执行。它们不能代替训练复现检查或签发启动许可。"""
    root = tmp / "canary"
    _call(SOURCE, "tools.m9_fixture", "--check-cpu")
    _call(SOURCE, "tools.m9_fixture", "--out", root, "--canary")
    _call(code, "evaluator.cli", "samples")
    invalid = decode(_call(code, "panel_io.cli", "validate", root / "missing-backfill", "--json", status=1))
    premise(not invalid["ok"] and any(v["rule_id"] == "backfilled_declared" for v in invalid["violations"]),
            "回填声明缺失未拦截")
    cases = {}
    for tag, cand, ref in [("gain", "strong", "flat"), ("future", "future", "flat"),
                           ("noise", "strong", "noisy")]:
        _call(code, "evaluator.cli", "compare", "--panel", root / "panel", "--candidate", root / cand,
              "--reference", root / ref, "--task", "churn", "--view", "oot", "--expect", "更高",
              "--seed", 0, "--n-boot", 1000, "--out", root / tag, status=int(tag == "future"))
        result = read(root / tag / "comparison.json")
        premise(result["registrable"] is False and result["integrity"]["status"] == "development",
                "未签名合成反例不能登记")
        if tag == "future":
            premise(result["mode"] == "refused" and result["judgement"] is None and any(
                f["kind"] == "out_of_bounds" and f["side"] == "candidate" for f in result["premise_failures"]),
                "候选可用期越界未拒绝")
        else:
            expect = ("更高", "通过") if tag == "gain" else ("证据不足", "证据不足")
            j = result["judgement"]
            premise(result["mode"] == "judged" and (j["direction"], j["verdict"]) == expect,
                    "合成样例未得到预期的评测器结论")
        cases[tag] = result["mode"] if tag == "future" else result["judgement"]["verdict"]
    _reject_unsafe()
    return {**cases, "unsafe": "refused", "backfill": "refused"}


def scenarios(code: Path, tmp: Path, *, slot=None) -> dict:
    cases = examples(code, tmp)
    # 调用现有八项自检，其中包含同种子双跑，不解读或重算任何验证指标。
    checks = decode(_call(code, "tools.selftest", "--json", slot=slot))
    premise(checks["ok"] and len(checks["checks"]) >= 8 and all(c["ok"] for c in checks["checks"])
            and any("同种子" in c["name"] for c in checks["checks"]), "同种子复现或基础自检失败")
    return {**cases, "reproducibility": "passed"}


def run(runtime, journal) -> dict:
    rows = journal.snapshot()
    journal.ready(rows)
    slot = next(iter(journal.policy["slots"]), None)
    runtime.work.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=runtime.work) as tmp:
            results = scenarios(runtime.code, Path(tmp), slot=slot)
    except Exception as exc:
        journal.log("canary", ok=False, code="PREMISE_FAILED")
        raise Blocked("00§2#7：金丝雀未通过，已阻断本轮", "PREMISE_FAILED") from exc
    return journal.log("canary", ok=True, code="DONE", checks=results, checks_sha256=digest(results))
