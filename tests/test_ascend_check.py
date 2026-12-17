"""`tools/ascend_check.py`：M4 三条验收那一条命令。

它真正要跑的地方在内网的昇腾机器上，这里查的是**脚本自己不出错**：量显存那一遍走的是
真的账本 → 读取器 → 网 → 反向，判定那几个函数喂的是真实报告里的字段名。

一个只能在内网跑、从没跑过的脚本，第一次跑十有八九是脚本自己的错，而不是模型的。所以
这里用一张小面板把整条路走一遍——列数小、用户少，几秒钟。
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="量显存要 torch")

from tools import ascend_check  # noqa: E402


def _small_panel(root):
    """一张小面板，字段齐全但很窄：这里查的是脚本，不是宽表。"""
    from panel_io.synth import SynthConfig, make_panel

    cfg = SynthConfig(
        n_users=40,
        n_periods=6,
        n_numeric=5,
        n_enum=2,
        n_hist=1,
        n_static_numeric=2,
        n_static_enum=1,
        tasks=("churn",),
        label_signal=0.5,
        seed=0,
    )
    anchor = root / "panel" / cfg.anchor
    make_panel(cfg).write(anchor)
    return anchor


def test_measure_once_walks_the_real_path(tmp_path):
    """量显存那一遍：账本登记成 norm_stats，一个前向加反向跑完，数填得上。"""
    panel = _small_panel(tmp_path)
    out = ascend_check.measure_once(panel, chunks=2, recompute=False, batch_size=8)
    assert out["column_chunks"] == 2
    assert out["seconds"] > 0
    assert out["estimate"]["n_tokens"] == 8  # 5 数值 + 2 枚举 + 1 历史标签
    assert out["estimate"]["column_chunks"] == 2
    # CPU 上没有显存计数器，这一项该是 None 而不是编出来的 0
    assert out["peak_bytes"] is None
    assert out["host_peak_bytes"] is None or out["host_peak_bytes"] > 0


def test_measure_once_runs_the_recompute_path(tmp_path):
    """重算那一档也要真跑过：它在内网上是第三条验收的那个旋钮。"""
    panel = _small_panel(tmp_path)
    out = ascend_check.measure_once(panel, chunks=2, recompute=True, batch_size=8)
    assert out["recompute_chunks"] is True
    assert out["estimate"]["recompute_chunks"] is True


def test_the_repro_check_reads_the_fields_train_actually_writes():
    """判定复现读的是 `metrics.val_*` 和 `order_fingerprint`，和 train 写的一致。

    反例：把其中一个指标挪开一点点，这一条就得判不过。
    """
    a = {
        "metrics": {"val_auc": 0.7, "val_ap": 0.6, "val_loss": 0.5},
        "order_fingerprint": {"train": "x", "val": "y"},
    }
    ok = ascend_check._check_reproducible(a, a)
    assert ok.passed is True

    moved = {
        "metrics": {"val_auc": 0.7 + 1e-3, "val_ap": 0.6, "val_loss": 0.5},
        "order_fingerprint": a["order_fingerprint"],
    }
    assert ascend_check._check_reproducible(a, moved).passed is False

    shuffled = {"metrics": a["metrics"], "order_fingerprint": {"train": "x", "val": "z"}}
    assert ascend_check._check_reproducible(a, shuffled).passed is False


def _run(chunks: int, peak: int | None, seconds: float, recompute: bool = False) -> dict:
    return {
        "column_chunks": chunks,
        "recompute_chunks": recompute,
        "peak_bytes": peak,
        "host_peak_bytes": peak,
        "seconds": seconds,
        "device": "npu:0" if peak is not None else "cpu",
    }


def test_the_memory_check_needs_the_card_before_it_judges():
    """没有显存计数器、或者没给卡的显存，就只报数——`passed is None`，不是通过。

    卡的容量只有在卡上才知道，编一个数字去判这一条等于把验收做成假的。
    """
    runs = [_run(1, None, 1.0), _run(8, None, 0.8), _run(8, None, 1.2, True)]
    assert ascend_check._check_memory(runs, None).passed is None
    assert ascend_check._check_memory(runs, 32.0).passed is None  # CPU 上仍然不判

    on_card = [_run(1, 8 * 2**30, 1.0), _run(8, 3 * 2**30, 0.8), _run(8, 2 * 2**30, 1.2, True)]
    assert ascend_check._check_memory(on_card, None).passed is None  # 没给卡的显存
    assert ascend_check._check_memory(on_card, 32.0).passed is True
    tight = ascend_check._check_memory(on_card, 1.0)
    assert tight.passed is False
    assert "column_chunks" in tight.detail or "放不下" in tight.detail


def test_the_memory_cap_is_ninety_percent_of_the_card():
    """03 §4.1：上限是单卡容量的 90%，不是整张卡。

    反例：峰值 2 GiB、卡 2.1 GiB。按整卡判会通过，按 90%（1.89 GiB）必须不通过。
    """
    on_card = [_run(1, 8 * 2**30, 1.0), _run(8, 2 * 2**30, 0.8)]
    assert ascend_check.MEMORY_CAP_FRACTION == 0.9
    assert ascend_check._check_memory(on_card, 2.1).passed is False
    assert ascend_check._check_memory(on_card, 2.3).passed is True


def test_npu_limit_includes_the_boundary_but_not_one_byte_more():
    """03 §4.1 使用容量的九成，精确到字节。"""
    capacity = 10 * 2**30
    edge = capacity * 9 // 10
    for peak, expected in [(edge, True), (edge + 1, False)]:
        runs = [_run(1, capacity, 1.0), _run(8, peak, 0.8)]
        result = ascend_check._check_memory(runs, capacity / 2**30)
        assert result.passed is expected and "GiB" in result.detail


def test_only_npu_chunking_counts_for_ascend_memory():
    """03 §4.1：其他设备也可能有显存计数器，不能据此签收昇腾。"""
    cuda = {**_run(8, 2**30, 0.8), "device": "cuda:0"}
    assert ascend_check._check_memory([cuda], 32).passed is None
    assert ascend_check._check_memory([_run(1, 2**30, 0.9)], 32).passed is None


@pytest.mark.parametrize("args", [["--limit-gb", x] for x in ("nan", "inf", "0", "-1")] + [["--chunks", "1"]])
def test_bad_capacity_or_missing_chunking_refused_before_training(args, capsys):
    with pytest.raises(SystemExit) as exc:
        ascend_check.main(args)
    assert exc.value.code == 2
    assert "03 §4.1" in capsys.readouterr().err


def test_the_chunking_control_reports_but_never_judges():
    """风险 2 的对照只报数：分块更慢也不算验收不通过，它本身就是要得到的那个结论。"""
    slower = [_run(1, None, 1.0), _run(8, None, 2.0), _run(8, None, 2.5, True)]
    out = ascend_check._check_chunking_cost(slower)
    assert out.passed is None
    assert "分块更慢" in out.detail

    faster = [_run(1, None, 2.0), _run(8, None, 1.0), _run(8, None, 1.5, True)]
    assert "分块更快" in ascend_check._check_chunking_cost(faster).detail


def test_a_cpu_run_does_not_claim_the_smoke_check_passed():
    """冒烟那一条在 CPU 上只能是「跑通了但不算验过」：设备不是 npu:0。"""
    report = {
        "device": "cpu",
        "metrics": {"val_auc": 0.7},
        "model": {"n_params": 1, "params_by_group": {}, "n_tokens": 8},
    }
    assert ascend_check._check_smoke(report, {"n_users": 10}).passed is None
    on_card = {**report, "device": "npu:0"}
    assert ascend_check._check_smoke(on_card, {"n_users": 10}).passed is True
