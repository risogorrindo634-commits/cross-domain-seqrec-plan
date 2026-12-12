"""`selftest`：在合成面板上把 `train` / `predict` 整条路跑一遍（M3 的第一条验收）。

它不需要真实数据，也不需要昇腾卡。查八件事：

1. **跑通**：造一个合法合成面板 → `train` → `predict` → 读回产物，一路不报错。
2. **评测器读得进 `predict` 的输出**：`predict` 存在的理由就是喂给 M2 的评测器，所以
   这一条把两个里程碑接起来验一次（02 §1、§2.2）。
3. **特征真的接到了预测头上**：面板带标签信号（`SynthConfig.label_signal`），验证 AUC
   应当明显高于 0.5。标签完全随机的面板上这一条验不到——AUC 恒在 0.5 附近，接线断了也
   看不出来。
4. **梯度真的在流**：最后一个 epoch 的训练 loss 低于第一个。
5. **`data_usage` 与实际读取一致**（M3 的第二条验收）：报告里登记的 (面板, 用途, 读什么)
   集合，和账本记下的每一次实际读取对得上，一条不多一条不少。
6. **读 test 标签抛错**（M3 的第三条验收）：`UsageLedger.open_labels(split='test')` 抛错。
7. **可复现**（03 §3）：同种子两次 `train`，验证指标差在 1e-4 以内。
8. **预测覆盖**（03 §1）：清单上每个用户都有分数；清单里加一个不存在的用户之后，
   `predict` 报错退出且**不写出**部分结果。

跑：`python -m tools.selftest`，或者 `panel-selftest`。失败的那一项会写清是哪一条。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

#: 带信号的合成面板上，验证 AUC 至少要到这个数。
#: 0.60 是留给小面板的余量，不是对模型的要求：自检查的是接线，不是精度。
MIN_VAL_AUC = 0.60

#: 03 §3：同一硬件、同一种子、同一面板，两次 train 的验证指标差异要在 1e-4 以内。
REPRO_TOLERANCE = 1e-4

#: 自检默认用的 recipe。内置缺省值（epochs 6、lr 1e-3）是按真实规模定的，在小合成面板上
#: 只有几十个梯度步，学不动——于是"特征接到了预测头上"那一条会以一个和接线无关的理由
#: 失败。自检要查接线，所以用一份专为小面板调过的配方。
#:
#: M4 把模型从骨架换成了真模型，这份配方跟着改过两处，理由都是「和接线无关的失败」：
#: 学习率从 0.05 降到 0.003（骨架是个线性模型，0.05 扛得住；两条轴加主干的 Transformer
#: 在 0.05 上直接发散，验证 AUC 掉到 0.5 以下），轮数从 6 提到 12。同时把自检面板的
#: 用户数从 240 提到 1200：M4 的网有几千个参数，180 个训练用户上它会把训练集背下来，
#: 而 60 个验证用户上的 AUC 本身的抖动就有 ±0.15，于是这一条会随机失败。
DEFAULT_RECIPE = "smoke.json"


def default_recipe() -> Path | None:
    """`recipes/smoke.json` 的位置，按本文件的位置推（03 §1：不写死任何目录）。"""
    path = Path(__file__).resolve().parent.parent / "recipes" / DEFAULT_RECIPE
    return path if path.is_file() else None


@dataclass
class Result:
    name: str
    ok: bool
    detail: str
    items: list[str] = field(default_factory=list)


@dataclass
class _Run:
    """一次 train 的产物路径与读回来的报告。"""

    out: Path
    report: dict[str, Any]


def _synth_panel(root: Path, *, seed: int = 0, n_users: int = 1200) -> Path:
    """造一个带标签信号的合法合成面板，落到磁盘（01 §4）。"""
    from panel_io.synth import SynthConfig, make_panel
    from panel_io.validate import validate_panel

    cfg = SynthConfig(
        n_users=n_users,
        n_periods=8,
        n_numeric=3,
        tasks=("churn",),
        positive_rate=0.3,
        label_signal=0.85,
        seed=seed,
    )
    panel = make_panel(cfg)
    anchor_dir = root / "panel" / cfg.anchor
    panel.write(anchor_dir)
    violations = validate_panel(anchor_dir)
    if violations:
        raise AssertionError(
            "合成面板自己就不合法，先修 M1："
            + "；".join(f"{v.rule}：{v.detail}" for v in violations[:3])
        )
    return anchor_dir


def _train(panel: Path, out: Path, *, seed: int, recipe: Path | None) -> _Run:
    import train as train_entry
    from model.config import TRAIN_REPORT_FILE

    argv = [
        "--panel",
        str(panel),
        "--task",
        "churn",
        "--out",
        str(out),
        "--seed",
        str(seed),
        "--quiet",
    ]
    if recipe is not None:
        argv += ["--recipe", str(recipe)]
    code = train_entry.main(argv)
    if code != 0:
        raise AssertionError(f"train 退出码 {code}")
    report = json.loads((out / TRAIN_REPORT_FILE).read_text(encoding="utf-8"))
    return _Run(out=out, report=report)


def _predict(model_dir: Path, panel: Path, out: Path) -> dict[str, Any]:
    import predict as predict_entry
    from model.config import PREDICT_REPORT_FILE

    code = predict_entry.main(
        ["--model", str(model_dir), "--panel", str(panel), "--task", "churn", "--out", str(out), "--quiet"]
    )
    if code != 0:
        raise AssertionError(f"predict 退出码 {code}")
    return json.loads((out / PREDICT_REPORT_FILE).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ 七项检查


def _check_runs(run: _Run, predict_report: dict[str, Any]) -> Result:
    from model.config import CONFIG_FILE, RESULT_FILE, TRAIN_REPORT_FILE, WEIGHTS_FILE

    produced = [WEIGHTS_FILE, CONFIG_FILE, TRAIN_REPORT_FILE]
    missing = [name for name in produced if not (run.out / name).is_file()]
    if missing:
        return Result("整条路跑通", False, f"train 没产出 {missing}")
    n = predict_report.get("n_users", 0)
    return Result(
        "整条路跑通",
        True,
        f"train 产出 {len(produced)} 个文件，predict 给 {n} 个应评用户打了分",
        [f"- {RESULT_FILE}：{n} 行"],
    )


def _check_signal(run: _Run) -> Result:
    auc = run.report["metrics"]["val_auc"]
    if auc is None:
        return Result("特征接到了预测头上", False, "报告里没有验证 AUC")
    if auc < MIN_VAL_AUC:
        return Result(
            "特征接到了预测头上",
            False,
            f"带信号的面板上验证 AUC 只有 {auc:.4f}，低于 {MIN_VAL_AUC}。"
            " 要么特征没进到头上，要么归一化把信号抹了",
        )
    return Result("特征接到了预测头上", True, f"验证 AUC {auc:.4f}（信号面板，门槛 {MIN_VAL_AUC}）")


def _check_gradients(run: _Run) -> Result:
    epochs = run.report["epochs"]
    if len(epochs) < 2:
        return Result("梯度在流", False, f"只有 {len(epochs)} 个 epoch，看不出 loss 走势")
    first, last = epochs[0]["train_loss"], epochs[-1]["train_loss"]
    if not last < first:
        return Result(
            "梯度在流",
            False,
            f"训练 loss 没降：第 1 个 epoch {first:.6f}，第 {len(epochs)} 个 {last:.6f}",
        )
    return Result("梯度在流", True, f"训练 loss 从 {first:.6f} 降到 {last:.6f}")


def _check_data_usage(run: _Run) -> Result:
    """M3 的第二条验收：`data_usage` 字段与实际读取一致。"""
    usage = run.report["data_usage"]
    reads = run.report["ledger"]["reads"]
    logged = {(u["panel"], u["use"], u["reads"], u.get("split")) for u in usage if "panel" in u}
    actual = {(r["panel"], r["use"], r["reads"], r.get("split")) for r in reads}
    only_logged = sorted(logged - actual)
    only_actual = sorted(actual - logged)
    if only_logged or only_actual:
        return Result(
            "data_usage 与实际读取一致",
            False,
            "对不上",
            [f"- 登记了但没读：{only_logged}", f"- 读了但没登记：{only_actual}"],
        )
    cutoffs = {u["use"]: u["cutoff"] for u in usage if "panel" in u}
    return Result(
        "data_usage 与实际读取一致",
        True,
        f"{len(logged)} 条用途、{len(reads)} 次读取，一一对上",
        [f"- {use}：截止期 {cut}" for use, cut in sorted(cutoffs.items())],
    )


def _check_test_label_gate(panel: Path) -> Result:
    """M3 的第三条验收：`split == 'test'` 读标签抛错（01 §8 规则 2）。"""
    from ledger.usage import LedgerError, UsageLedger

    ledger = UsageLedger()
    meta = ledger.register(panel, role="--panel")
    try:
        ledger.open_labels(meta, task="churn", use="finetune", split="test")
    except LedgerError as exc:
        if "01 §8" not in str(exc):
            return Result("读 test 标签抛错", False, f"抛了，但错误文本里没有契约节号：{exc}")
        return Result("读 test 标签抛错", True, "open_labels(split='test') 抛了 LedgerError")
    return Result(
        "读 test 标签抛错",
        False,
        "open_labels(split='test') 没抛错。这是 01 §8 规则 2 的闸门，必须拦住",
    )


def _check_reproducible(a: _Run, b: _Run) -> Result:
    """03 §3：同种子两次 train 的验证指标差异要在 1e-4 以内。"""
    items: list[str] = []
    worst = 0.0
    for key in ("val_auc", "val_ap", "val_loss"):
        x, y = a.report["metrics"][key], b.report["metrics"][key]
        if x is None or y is None:
            continue
        diff = abs(float(x) - float(y))
        worst = max(worst, diff)
        items.append(f"- {key}：{x:.6f} / {y:.6f}，差 {diff:.2e}")
    same_order = a.report["order_fingerprint"] == b.report["order_fingerprint"]
    items.append(f"- 读取顺序指纹{'一致' if same_order else '不一致'}")
    ok = worst <= REPRO_TOLERANCE and same_order
    return Result(
        "同种子可复现（03 §3）",
        ok,
        f"最大差 {worst:.2e}，门槛 {REPRO_TOLERANCE:.0e}" if ok else f"最大差 {worst:.2e} 超了门槛",
        items,
    )


def _check_coverage(model_dir: Path, panel: Path, root: Path) -> Result:
    """03 §1：缺任何一个应评用户就报错退出，不写出部分结果。"""
    import pandas as pd

    from model.config import RESULT_FILE
    from panel_io.meta import EVAL_USERS_DIR

    broken_panel = root / "panel_missing_user"
    if broken_panel.exists():
        shutil.rmtree(broken_panel)
    shutil.copytree(panel, broken_panel)
    listed = broken_panel / EVAL_USERS_DIR / "churn.parquet"
    frame = pd.read_parquet(listed)
    ghost = "u999999"
    frame = pd.concat(
        [frame, pd.DataFrame({"user_id": pd.Series([ghost], dtype=object)})], ignore_index=True
    )
    frame.to_parquet(listed, index=False)
    # meta 里的 sha256 跟着改，否则拦住 predict 的会是 02 §2.2 的清单核对，验不到覆盖这条
    from panel_io.meta import META_FILE
    from panel_io.tables import canonical_user_digest

    meta_path = broken_panel / META_FILE
    meta_json = json.loads(meta_path.read_text(encoding="utf-8"))
    for task in meta_json["tasks"]:
        if task["name"] == "churn":
            task["eval_users"]["n"] = int(len(frame))
            task["eval_users"]["sha256"] = canonical_user_digest(frame["user_id"])
    meta_path.write_text(json.dumps(meta_json, ensure_ascii=False, indent=2), encoding="utf-8")

    out = root / "predict_missing"
    import predict as predict_entry

    try:
        predict_entry.main(
            [
                "--model",
                str(model_dir),
                "--panel",
                str(broken_panel),
                "--task",
                "churn",
                "--out",
                str(out),
                "--quiet",
            ]
        )
    except predict_entry.PredictError as exc:
        if (out / RESULT_FILE).exists():
            return Result(
                "缺人就报错，不写部分结果",
                False,
                f"报错了，但还是写出了 {RESULT_FILE}。写了半份比不写更害人",
            )
        return Result("缺人就报错，不写部分结果", True, f"拦住了，而且没写出文件（{str(exc)[:60]}…）")
    return Result(
        "缺人就报错，不写部分结果",
        False,
        f"清单里加了一个不存在的用户 {ghost}，predict 却没报错",
    )


def _check_evaluator_reads_the_output(panel: Path, predict_out: Path) -> Result:
    """`predict` 的输出要能被 M2 的评测器原样读进去。

    `predict` 存在的理由就是喂给评测器。两边各写一份读入规矩，迟早在小数位数、ID 去空白
    或者重复行上对不上，而那种不一致发现得最晚（02 §8 的评测器对齐就是防这件事）。
    """
    from evaluator.predictions import load_eval_users, load_predictions
    from panel_io.tables import open_panel

    meta, source = open_panel(panel)
    predictions = load_predictions(predict_out, "churn")
    listed = load_eval_users(meta, source, "churn")
    missing = [u for u in listed if u not in predictions.users]
    if missing:
        return Result(
            "评测器读得进 predict 的输出",
            False,
            f"评测器读到的分数缺 {len(missing)} 个应评用户，第一个是 {missing[0]}",
        )
    scores = predictions.take(listed)
    if not ((scores >= 0.0) & (scores <= 1.0)).all():
        return Result("评测器读得进 predict 的输出", False, "02 §1：分数必须在 [0, 1] 内")
    return Result(
        "评测器读得进 predict 的输出",
        True,
        f"{len(listed)} 个应评用户的分数，评测器按 02 §1、§2.2 读进去了",
        [f"- 重复行 {predictions.n_duplicate_rows}、空 ID {predictions.n_empty_ids}"],
    )


def run_selftest(root: Path, *, recipe: Path | None = None) -> list[Result]:
    """全部检查。`root` 是可写的临时目录，所有产物都落在里面。"""
    recipe = recipe if recipe is not None else default_recipe()
    results: list[Result] = []

    def guarded(fn: Callable[[], Result], name: str) -> Result:
        try:
            return fn()
        except Exception as exc:  # 一项炸了不该拖掉其余的
            return Result(name, False, f"{exc.__class__.__name__}: {exc}")

    panel = _synth_panel(root)
    run_a = _train(panel, root / "run_a", seed=7, recipe=recipe)
    predict_report = _predict(run_a.out, panel, root / "predict_a")

    results.append(guarded(lambda: _check_runs(run_a, predict_report), "整条路跑通"))
    results.append(
        guarded(
            lambda: _check_evaluator_reads_the_output(panel, root / "predict_a"),
            "评测器读得进 predict 的输出",
        )
    )
    results.append(guarded(lambda: _check_signal(run_a), "特征接到了预测头上"))
    results.append(guarded(lambda: _check_gradients(run_a), "梯度在流"))
    results.append(guarded(lambda: _check_data_usage(run_a), "data_usage 与实际读取一致"))
    results.append(guarded(lambda: _check_test_label_gate(panel), "读 test 标签抛错"))

    run_b = _train(panel, root / "run_b", seed=7, recipe=recipe)
    results.append(guarded(lambda: _check_reproducible(run_a, run_b), "同种子可复现（03 §3）"))
    results.append(
        guarded(lambda: _check_coverage(run_a.out, panel, root), "缺人就报错，不写部分结果")
    )
    return results


_MARK = {True: "✓", False: "✗"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="train / predict 自检（M3）")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="产物目录；默认用临时目录，跑完就删",
    )
    parser.add_argument(
        "--recipe", type=Path, default=None, help=f"用这份 recipe，默认用 recipes/{DEFAULT_RECIPE}"
    )
    parser.add_argument("--json", action="store_true", help="机器可读输出")
    args = parser.parse_args(argv)

    if args.out is not None:
        root = Path(args.out)
        root.mkdir(parents=True, exist_ok=True)
        results = run_selftest(root, recipe=args.recipe)
    else:
        with tempfile.TemporaryDirectory(prefix="panel-selftest-") as tmp:
            results = run_selftest(Path(tmp), recipe=args.recipe)

    failed = [r for r in results if not r.ok]
    if args.json:
        payload = {
            "ok": not failed,
            "checks": [
                {"name": r.name, "ok": r.ok, "detail": r.detail, "items": r.items} for r in results
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for r in results:
            print(f"{_MARK[r.ok]} {r.name}: {r.detail}")
            for item in r.items:
                print(f"    {item}")
        print()
        print("selftest: 全部通过" if not failed else f"selftest: {len(failed)} 项没过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
