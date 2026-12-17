"""`ascend-check`：M4 的三条验收，在昇腾机器上跑（技术实现方案 里程碑表 M4 行）。

    | M4 | model 实装 | 昇腾单卡冒烟；同种子两次 1e-4 以内（03 §3）；700 列下按列轴分块后显存在卡内 |

这三条在没有卡的机器上都验不了，所以写成一个脚本，内网上跑一条命令：

    python -m tools.ascend_check --limit-gb <单卡显存容量，单位 GiB>

查四件事：

1. **单卡冒烟**：700 列的合成宽面板上 `train` → `predict` 一路跑通，设备是 `npu:0`。
2. **同种子两次 1e-4**（03 §3）：同一份面板、同一个种子跑两次 `train`，验证指标的差异
   要在 1e-4 以内；读取顺序指纹也要一致。
3. **宽表显存**：按列轴分块之后的峰值不得超过单卡容量的 90%（03 §4.1 的默认上限）。
   `--limit-gb` 是这张卡的显存容量，上限由脚本乘 `MEMORY_CAP_FRACTION` 得出；不给就只报数——
   卡的容量只有在卡上才知道，编一个数字去判等于把验收做成假的。
4. **不分块的对照**（风险 2）：分块可能把 `torch_npu` 的某条融合路径打断，反过来变慢。
   所以同一批数据再跑一遍不分块的，把两边的耗时都报出来。**这一条不判定对错**，它的
   产出是那两个数。

脚本在 CPU 上也跑得动（CI 里就是这么跑的），只是第 3、4 条量的是主机内存而不是显存，
报告里会写清楚。这样设计是因为一个只能在内网跑、从没跑过的脚本，第一次跑十有八九是
脚本自己的错，而不是模型的。

算子落回主机的检查不在这里，在 `python -m tools.doctor`：那份报告里的「昇腾环境」一节
会逐个探 `NPU_OPS_TO_PROBE` 里的算子。两条命令都要跑，顺序是 doctor 在前。
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: 03 §3：同一硬件、同一种子、同一面板，两次 train 的验证指标差异要在 1e-4 以内。
REPRO_TOLERANCE = 1e-4

#: 宽面板的形状。700 列按 650 数值 + 40 枚举 + 10 历史标签摊开，P = 26 跟方案第 101 行
#: 那个算例一致（批 512、P = 26、C = 700、d_col = 8）。
WIDE_NUMERIC = 650
WIDE_ENUM = 40
WIDE_HIST = 10
WIDE_PERIODS = 26

#: 冒烟用的用户数。小一点，这一条查的是跑通和显存，不是精度。
WIDE_USERS = 2000

DEFAULT_RECIPE = "wide700.json"


def default_recipe() -> Path | None:
    path = Path(__file__).resolve().parent.parent / "recipes" / DEFAULT_RECIPE
    return path if path.is_file() else None


@dataclass
class Result:
    name: str
    passed: bool | None  # None = 只报数，不判定
    detail: str
    lines: tuple[str, ...] = ()

    @property
    def mark(self) -> str:
        return "✓" if self.passed else ("✗" if self.passed is False else "-")


def _reset_host_peak() -> bool:
    """把本进程的内存高水位清零（Linux：往 `clear_refs` 写 5）。

    `ru_maxrss` 和 `VmHWM` 都是整个进程生命期的高水位，而量之前已经读过一遍面板、
    建过模型，水位早被抬上去了——不清零的话测出来恒为 0。清不掉就返回 False，报告里
    那一行填空，不编数字。
    """
    try:
        Path("/proc/self/clear_refs").write_text("5\n")
    except OSError:
        return False
    return True


def _host_peak_bytes() -> int | None:
    """本进程的内存高水位（`VmHWM`），字节。读不到就返回 None。"""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def _device() -> Any:
    from model.loop import resolve_device

    return resolve_device(1)


def _wide_panel(root: Path, *, seed: int = 0, users: int = WIDE_USERS) -> Path:
    """造一个 700 列的合法合成宽面板。"""
    from panel_io.synth import SynthConfig, make_panel
    from panel_io.validate import validate_panel

    cfg = SynthConfig(
        n_users=users,
        n_periods=WIDE_PERIODS,
        n_numeric=WIDE_NUMERIC,
        n_enum=WIDE_ENUM,
        n_hist=WIDE_HIST,
        n_static_numeric=8,
        n_static_enum=2,
        tasks=("churn",),
        positive_rate=0.3,
        label_signal=0.6,
        seed=seed,
    )
    anchor_dir = root / "panel" / cfg.anchor
    make_panel(cfg).write(anchor_dir)
    violations = validate_panel(anchor_dir)
    if violations:
        raise AssertionError(
            "合成宽面板自己就不合法，先修 M1："
            + "；".join(f"{v.rule}：{v.detail}" for v in violations[:3])
        )
    return anchor_dir


def _train(panel: Path, out: Path, *, seed: int, recipe: Path | None) -> dict[str, Any]:
    import train as train_entry
    from model.config import TRAIN_REPORT_FILE

    argv = ["--panel", str(panel), "--task", "churn", "--out", str(out), "--seed", str(seed), "--quiet"]
    if recipe is not None:
        argv += ["--recipe", str(recipe)]
    code = train_entry.main(argv)
    if code != 0:
        raise AssertionError(f"train 退出码 {code}")
    return json.loads((out / TRAIN_REPORT_FILE).read_text(encoding="utf-8"))


def _predict(model_dir: Path, panel: Path, out: Path) -> dict[str, Any]:
    import predict as predict_entry
    from model.config import PREDICT_REPORT_FILE

    code = predict_entry.main(
        ["--model", str(model_dir), "--panel", str(panel), "--task", "churn", "--out", str(out), "--quiet"]
    )
    if code != 0:
        raise AssertionError(f"predict 退出码 {code}")
    return json.loads((out / PREDICT_REPORT_FILE).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ 四项检查


def _check_smoke(report: dict[str, Any], predict_report: dict[str, Any]) -> Result:
    """第一条：单卡冒烟。"""
    device = str(report.get("device", "?"))
    model = report.get("model", {})
    n_tokens = model.get("n_tokens")
    on_card = device.startswith("npu")
    lines = (
        f"设备 {device}",
        f"列令牌 {n_tokens}、参数 {model.get('n_params')}、分组 {model.get('params_by_group')}",
        f"验证 AUC {report['metrics'].get('val_auc')}、预测 {predict_report.get('n_users')} 人"
        "（这一条不判指标：冒烟查的是跑通和设备，接线由 selftest 查）",
    )
    if not on_card:
        return Result(
            "昇腾单卡冒烟",
            None,
            f"跑通了，但设备是 {device}，不是 npu:0——这一条只有在昇腾机器上才算验过",
            lines,
        )
    return Result("昇腾单卡冒烟", True, f"700 列宽面板上 train → predict 跑通，设备 {device}", lines)


def _check_reproducible(a: dict[str, Any], b: dict[str, Any]) -> Result:
    """第二条：同种子两次 1e-4（03 §3）。和 selftest 查的是同一件事，换成宽面板、在卡上。"""
    lines = []
    worst = 0.0
    for key in ("val_auc", "val_ap", "val_loss"):
        x, y = a["metrics"].get(key), b["metrics"].get(key)
        if x is None or y is None:
            continue
        diff = abs(float(x) - float(y))
        worst = max(worst, diff)
        lines.append(f"{key}：{float(x):.6f} / {float(y):.6f}，差 {diff:.2e}")
    same_order = a["order_fingerprint"] == b["order_fingerprint"]
    lines.append("读取顺序指纹一致" if same_order else "读取顺序指纹不一致")
    ok = worst <= REPRO_TOLERANCE and same_order
    return Result(
        "同种子两次 1e-4（03 §3）",
        ok,
        f"最大差 {worst:.2e}，门槛 {REPRO_TOLERANCE:.0e}",
        tuple(lines),
    )


def _measure(panel: Path, *, chunks: int, recompute: bool, batch_size: int) -> dict[str, Any]:
    """一个前向 + 反向的峰值和耗时，**在子进程里**量。

    为什么另起一个进程：`ru_maxrss` 是整个进程生命期的高水位，同一个进程里量第二档会恒为
    0（第一档已经把水位抬上去了）。卡上的计数器可以 reset，主机内存的不能。另起进程顺带
    把分配器的状态也隔开，三档之间互不影响。
    """
    import subprocess

    argv = [
        sys.executable,
        "-m",
        "tools.ascend_check",
        "--measure-only",
        "--panel",
        str(panel),
        "--chunks",
        str(chunks),
        "--batch-size",
        str(batch_size),
    ]
    if recompute:
        argv.append("--recompute")
    done = subprocess.run(
        argv, capture_output=True, text=True, cwd=str(Path(__file__).resolve().parent.parent)
    )
    if done.returncode != 0:
        raise AssertionError(f"量显存的子进程退出码 {done.returncode}：{done.stderr.strip()[-800:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def measure_once(panel: Path, *, chunks: int, recompute: bool, batch_size: int) -> dict[str, Any]:
    """真正量的那一遍，在子进程里跑（`--measure-only`）。"""
    import torch

    from ledger.usage import UsageLedger

    from model.batch import to_tensors
    from model.columns import ColumnPlan
    from model.config import ModelConfig
    from model.loop import peak_memory, resolve_device
    from model.net import PanelNet

    device = resolve_device(1)
    # 走账本，因为它是唯一读路径（M3）。这一遍登记成 norm_stats：量显存读的就是特征。
    ledger = UsageLedger()
    meta = ledger.register(panel, role="--panel")
    plan = ColumnPlan.from_meta(meta)
    cfg = ModelConfig(
        d_model=128,
        d_col=8,
        n_layers=2,
        enc_layers=2,
        n_heads=8,
        n_bins=8,
        column_chunks=chunks,
        recompute_chunks=recompute,
    )
    torch.manual_seed(0)
    net = PanelNet(cfg, "0" * 64, plan=plan).to(device)
    reader = ledger.open_features(
        meta, "norm_stats", batch_size=batch_size, column_chunks=chunks
    )
    batches = []
    for raw in reader:
        batches.append(to_tensors(raw, device=device))
        break
    if not batches:
        raise AssertionError("面板里一个批都没有")
    batch = batches[0]
    net.norm.fit_from_batches(iter(batches))
    net.norm.fit_bins_from_batches(iter(batches))

    # 面板读完了就放掉，它不属于这一遍要量的东西
    del reader, batches
    gc.collect()

    npu = getattr(torch, "npu", None)
    if device.type == "npu" and npu is not None:
        npu.reset_peak_memory_stats(device)
    elif device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    host_reset = _reset_host_peak()

    # 标签在这一遍里拿不到，也不需要：这条读路径登记的是 norm_stats（只读特征），要读标签
    # 得走 open_labels。量的是峰值和耗时，损失函数只决定梯度的数值，不决定留多少中间量。
    target = (torch.arange(batch.batch_size, device=device) % 2).to(torch.float32)
    t0 = time.perf_counter()
    logit = net(batch)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, target)
    loss.backward()
    if device.type == "npu" and npu is not None:
        npu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t0

    peak = peak_memory(device)
    return {
        "column_chunks": chunks,
        "recompute_chunks": recompute,
        "batch_size": batch_size,
        "device": str(device),
        "seconds": seconds,
        "peak_bytes": peak.get("peak_bytes"),
        "host_peak_bytes": _host_peak_bytes() if host_reset else None,
        "estimate": net.memory_estimate(batch_size),
    }


def _gb(n: int | None) -> str:
    return "—" if n is None else f"{n / 2**30:.2f} GiB"


#: 03 §4.1：单卡显存峰值的上限是所用 NPU 单卡显存容量的 90%（契约 1.0 给的默认值）。
#: `--limit-gb` 传的是容量，不是上限；二者分开，免得填的人自己先打一个折。
MEMORY_CAP_FRACTION = 0.9


def _capacity_gib(value: str) -> float:
    """03 §4.1：阻止无效容量在训练结束后才触发换算错误。"""
    capacity = float(value)
    if not math.isfinite(capacity * 2**30) or capacity <= 0:
        raise argparse.ArgumentTypeError("03 §4.1 要求单卡显存容量为有限正数，单位 GiB")
    return capacity


def _check_memory(runs: list[dict[str, Any]], limit_gb: float | None) -> Result:
    """第三条：700 列下按列轴分块后显存在卡内。"""
    lines = []
    for r in runs:
        tag = f"{r['column_chunks']} 块" + ("、反向重算" if r["recompute_chunks"] else "")
        lines.append(
            f"{tag}：显存峰值 {_gb(r['peak_bytes'])}、主机内存峰值 {_gb(r['host_peak_bytes'])}、"
            f"{r['seconds'] * 1000:.0f} ms"
        )
    chunked = [r for r in runs if r["column_chunks"] > 1]
    if not chunked or any(str(r["device"]).split(":")[0] != "npu" for r in chunked):
        return Result(
            "700 列下分块后显存在卡内", None,
            "03 §4.1 需要昇腾单卡分块实测，其他设备只报告数据", tuple(lines),
        )
    best = min(chunked, key=lambda r: r["peak_bytes"] or r["host_peak_bytes"] or 0)
    peak = best["peak_bytes"]
    if peak is None:
        return Result(
            "700 列下分块后显存在卡内",
            None,
            f"{best['device']} 上没有显存计数器，量的是主机内存"
            f"（最省的一档 {_gb(best['host_peak_bytes'])}）——这一条要在昇腾卡上判",
            tuple(lines),
        )
    if limit_gb is None:
        return Result(
            "700 列下分块后显存在卡内",
            None,
            f"最省的一档峰值 {_gb(peak)}。没给 --limit-gb，不判定："
            " 03 §4.1 的上限是单卡容量的 90%，照卡上的实际显存容量填",
            tuple(lines),
        )
    limit = int(limit_gb * 2**30 * MEMORY_CAP_FRACTION)
    ok = peak <= limit
    return Result(
        "700 列下分块后显存在卡内",
        ok,
        f"最省的一档峰值 {_gb(peak)}，上限 {_gb(limit)}（卡容量 {limit_gb:g} GiB 的 90%，03 §4.1）"
        + ("" if ok else "——放不下。先加 column_chunks，再开 recompute_chunks，最后降 batch_size"),
        tuple(lines),
    )


def _check_chunking_cost(runs: list[dict[str, Any]]) -> Result:
    """风险 2 的那个对照：分块会不会反过来变慢。只报数，不判定。"""
    whole = next((r for r in runs if r["column_chunks"] == 1 and not r["recompute_chunks"]), None)
    chunked = next((r for r in runs if r["column_chunks"] > 1 and not r["recompute_chunks"]), None)
    if whole is None or chunked is None:
        return Result("分块的代价（风险 2）", None, "少跑了一档，没法比")
    ratio = chunked["seconds"] / max(whole["seconds"], 1e-9)
    verdict = "分块更快" if ratio < 0.98 else ("基本持平" if ratio < 1.1 else "分块更慢")
    return Result(
        "分块的代价（风险 2）",
        None,
        f"不分块 {whole['seconds'] * 1000:.0f} ms、{chunked['column_chunks']} 块"
        f" {chunked['seconds'] * 1000:.0f} ms（{ratio:.2f}×，{verdict}）",
        (
            "比的是同一批数据的一次前向加反向，不是两个模型：两条路数学上是同一个函数",
            "慢了就说明列轴分块打断了融合路径——那是风险 2 要的那个数，记进报告",
        ),
    )


# ------------------------------------------------------------------ 入口


def run_checks(
    root: Path,
    *,
    panel: Path | None = None,
    recipe: Path | None = None,
    limit_gb: float | None = None,
    batch_size: int = 64,
    chunks: int = 8,
    users: int = WIDE_USERS,
) -> list[Result]:
    results: list[Result] = []
    panel_dir = panel or _wide_panel(root, users=users)

    first = _train(panel_dir, root / "run_a", seed=20251212, recipe=recipe)
    pred = _predict(root / "run_a", panel_dir, root / "pred_a")
    results.append(_check_smoke(first, pred))

    second = _train(panel_dir, root / "run_b", seed=20251212, recipe=recipe)
    results.append(_check_reproducible(first, second))

    runs = [
        _measure(panel_dir, chunks=1, recompute=False, batch_size=batch_size),
        _measure(panel_dir, chunks=chunks, recompute=False, batch_size=batch_size),
        _measure(panel_dir, chunks=chunks, recompute=True, batch_size=batch_size),
    ]
    results.append(_check_memory(runs, limit_gb))
    results.append(_check_chunking_cost(runs))
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M4 的三条验收（昇腾机器上跑）")
    ap.add_argument("--panel", type=Path, default=None, help="锚点目录；不给就造一个 700 列合成宽面板")
    ap.add_argument("--recipe", type=Path, default=None, help=f"默认 recipes/{DEFAULT_RECIPE}")
    ap.add_argument("--limit-gb", type=_capacity_gib, default=None,
                    help="单卡显存容量（字节数除以 2**30，单位 GiB），第三条按其 90%% 判（03 §4.1）")
    ap.add_argument("--batch-size", type=int, default=64, help="量显存用的批大小；卡上调到真实值")
    ap.add_argument("--chunks", type=int, default=8, help="列轴分几块")
    ap.add_argument("--users", type=int, default=WIDE_USERS, help="合成宽面板的用户数")
    ap.add_argument("--keep", type=Path, default=None, help="把产物留在这个目录，不用临时目录")
    ap.add_argument("--json", action="store_true", help="把结果按 JSON 打到标准输出")
    ap.add_argument(
        "--measure-only",
        action="store_true",
        help="内部用：只量一档显存和耗时，按 JSON 打一行出来（见 _measure）",
    )
    ap.add_argument("--recompute", action="store_true", help="内部用：这一档开 recompute_chunks")
    args = ap.parse_args(argv)
    # 不分块的子进程必须保留 chunks=1，以便与分块的峰值和耗时对照。
    if args.chunks < (1 if args.measure_only else 2):
        ap.error("03 §4.1 的验收需要至少分为 2 块，单档测量允许 1 块")

    if args.measure_only:
        if args.panel is None:
            ap.error("--measure-only 要配 --panel")
        print(
            json.dumps(
                measure_once(
                    args.panel,
                    chunks=args.chunks,
                    recompute=args.recompute,
                    batch_size=args.batch_size,
                ),
                ensure_ascii=False,
            )
        )
        return 0

    recipe = args.recipe if args.recipe is not None else default_recipe()
    if args.keep is not None:
        args.keep.mkdir(parents=True, exist_ok=True)
        results = run_checks(
            args.keep,
            panel=args.panel,
            recipe=recipe,
            limit_gb=args.limit_gb,
            batch_size=args.batch_size,
            chunks=args.chunks,
            users=args.users,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="ascend-check-") as tmp:
            results = run_checks(
                Path(tmp),
                panel=args.panel,
                recipe=recipe,
                limit_gb=args.limit_gb,
                batch_size=args.batch_size,
                chunks=args.chunks,
                users=args.users,
            )

    if args.json:
        print(
            json.dumps(
                [{"name": r.name, "passed": r.passed, "detail": r.detail, "lines": list(r.lines)} for r in results],
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        for r in results:
            print(f"{r.mark} {r.name}: {r.detail}")
            for line in r.lines:
                print(f"    - {line}")
        failed = [r for r in results if r.passed is False]
        undecided = [r for r in results if r.passed is None]
        print()
        if failed:
            print(f"ascend-check: {len(failed)} 项没过：" + "、".join(r.name for r in failed))
        elif undecided:
            print(f"ascend-check: 判定的几项都过了，{len(undecided)} 项只报了数（上面写了为什么）")
        else:
            print("ascend-check: 全部通过")
    return 1 if any(r.passed is False for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
