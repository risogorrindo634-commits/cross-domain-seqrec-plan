"""落盘这条路：按 01 §4 写成 parquet，再整条读回来。

这组测试本来是缺口。校验器、读取器、评测器全都在内存表上测过，而 `ParquetSource` 只
是"一个薄实现，坏不到哪里去"——结果第一次真落盘就发现同一个面板通不过自己的校验器：
内存里登记的是用户摘要，磁盘上报的是文件摘要。所以这里的第一个测试才是关键的那个。

没装 pyarrow 的机器上整个模块跳过（03 §2 把它列为按需依赖）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow", reason="03 §2：pyarrow 是按需依赖，没装就跳过落盘这条路")

from evaluator.compare import compare  # noqa: E402
from evaluator.premise import RunDir, parse_data_usage  # noqa: E402
from evaluator.verdict import Expect  # noqa: E402
from panel_io.meta import PanelMeta  # noqa: E402
from panel_io.reader import PanelReader  # noqa: E402
from panel_io.synth import SynthConfig, make_panel  # noqa: E402
from panel_io.tables import PanelIOError, ParquetSource, open_panel  # noqa: E402
from panel_io.validate import validate_panel, validate_source  # noqa: E402

TASK = "churn"


@pytest.fixture
def written(tmp_path: Path):
    """一个写到磁盘上的合成面板，连同它在内存里的原件。"""
    panel = make_panel(SynthConfig(n_users=60, n_periods=24, anchor="A01", seed=5))
    anchor = panel.write(tmp_path / "A01")
    return panel, anchor


# --------------------------------------------------------------------------- #
# 往返一致
# --------------------------------------------------------------------------- #


def test_a_written_panel_passes_its_own_validator(written) -> None:
    """就是这一条漏掉了。写出去的面板必须通得过 01 §10 的全部校验项。"""
    panel, anchor = written
    violations = validate_panel(anchor)
    assert violations == [], [f"{v.rule_id}: {v.detail}" for v in violations]


def test_the_digest_is_the_same_in_memory_and_on_disk(written) -> None:
    """摘要只认用户 ID。换压缩方式、换 pyarrow 版本都不该让它变。"""
    panel, anchor = written
    on_disk = ParquetSource(anchor).eval_users_sha256(TASK)
    in_memory = panel.source().eval_users_sha256(TASK)
    assert on_disk == in_memory
    assert on_disk == panel.meta().tasks[TASK].eval_users.sha256


def test_meta_survives_the_round_trip(written) -> None:
    panel, anchor = written
    meta = PanelMeta.load(anchor)
    original = panel.meta()
    assert meta.panel_id == original.panel_id == "synth/A01"
    assert meta.feature_end == original.feature_end == 23
    assert meta.anchor_period == original.anchor_period
    assert list(meta.tasks) == list(original.tasks)
    assert meta.split_source == original.split_source
    assert [a.name for a in meta.fitted] == [a.name for a in original.fitted]
    assert meta.has_backfilled_key is True


def test_tables_come_back_with_the_same_contents(written) -> None:
    panel, anchor = written
    source = ParquetSource(anchor)

    features = source.features().sort_values(["user_id", "period"]).reset_index(drop=True)
    want = panel.features.sort_values(["user_id", "period"]).reset_index(drop=True)
    assert list(features.columns) == list(want.columns)
    assert len(features) == len(want)
    for col in want.columns:
        got, expected = features[col], want[col]
        if pd.api.types.is_numeric_dtype(expected) and not pd.api.types.is_bool_dtype(expected):
            assert np.allclose(
                pd.to_numeric(got, errors="coerce").to_numpy(dtype="float64"),
                pd.to_numeric(expected, errors="coerce").to_numpy(dtype="float64"),
                equal_nan=True,
            ), col
        else:
            assert got.astype(str).tolist() == expected.astype(str).tolist(), col

    assert source.static() is not None
    assert len(source.static()) == len(panel.static)
    assert source.labels() is not None
    assert len(source.labels()) == len(panel.labels)
    listed = source.eval_users(TASK)
    assert listed is not None
    assert listed["user_id"].astype(str).tolist() == panel.eval_users[TASK]["user_id"].astype(
        str
    ).tolist()


def test_open_panel_gives_a_usable_pair(written) -> None:
    panel, anchor = written
    meta, source = open_panel(anchor)
    assert validate_source(meta, source) == []
    assert source.describe() == str(anchor)


# --------------------------------------------------------------------------- #
# 读取器走磁盘
# --------------------------------------------------------------------------- #


def test_reader_on_disk_matches_reader_in_memory(written) -> None:
    panel, anchor = written
    meta = PanelMeta.load(anchor)
    common = dict(task=TASK, split="train", batch_size=16, pad_last=False)
    from_disk = PanelReader(anchor, meta, **common)
    from_memory = PanelReader(None, meta, source=panel.source(), **common)

    assert from_disk.n_users == from_memory.n_users
    assert from_disk.order_fingerprint() == from_memory.order_fingerprint()
    assert len(from_disk) == len(from_memory)

    for a, b in zip(from_disk, from_memory):
        assert a.user_id.tolist() == b.user_id.tolist()
        assert np.allclose(a.numeric, b.numeric)
        assert np.array_equal(a.enum, b.enum)
        assert np.allclose(a.hist_value, b.hist_value)
        assert np.allclose(a.hist_known, b.hist_known)
        assert np.allclose(a.present, b.present)
        assert np.allclose(a.static_num, b.static_num)
        assert np.array_equal(a.static_enum, b.static_enum)
        assert np.allclose(a.pad_mask, b.pad_mask)
        if a.label is None:
            assert b.label is None
        else:
            assert np.allclose(a.label, b.label)


def test_reader_from_disk_sees_present_and_unknown_history(written) -> None:
    """落盘一圈不该把 present 和"未知历史标签"弄丢——两者都是 06§2#3 的那点残余信息。"""
    panel, anchor = written
    meta = PanelMeta.load(anchor)
    reader = PanelReader(anchor, meta, task=TASK, batch_size=64, pad_last=False)
    batch = next(iter(reader))
    assert set(np.unique(batch.present)) <= {0.0, 1.0}
    assert batch.present.min() == 0.0, "合成面板里有缺席的用户周期"
    assert batch.hist_known.min() == 0.0, "也有未知的历史标签"
    # 未知的那些位置上，值要是 0，而不是把未知当成 0 混进来算
    assert np.all(batch.hist_value[batch.hist_known == 0.0] == 0.0)


# --------------------------------------------------------------------------- #
# 评测器端到端走磁盘
# --------------------------------------------------------------------------- #


def _write_result(seed_dir: Path, users: list[str], scores: np.ndarray) -> Path:
    seed_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"USER_ID": users, TASK: scores}).to_csv(seed_dir / "result_0.csv", index=False)
    return seed_dir


def _usage() -> tuple:
    return tuple(
        parse_data_usage(
            [
                {"panel": "synth/A00", "use": "pretrain", "reads": "features", "cutoff": 11},
                {
                    "panel": "synth/A00",
                    "use": "finetune",
                    "reads": f"labels:{TASK}",
                    "cutoff": 15,
                    "split": "train",
                },
            ]
        )
    )


def _labels_for(source, users: list[str]) -> np.ndarray:
    labels = source.labels()
    frame = labels.set_index(labels["user_id"].astype(str))
    return pd.to_numeric(frame.loc[users, TASK], errors="coerce").to_numpy(dtype="float64")


def _seed_runs(root: Path, users: list[str], y: np.ndarray, signal: float, base_seed: int) -> tuple:
    """三个种子的预测。各种子共用一份底噪，只差一点抖动，这样 σ₀ 才小。

    真实的多种子训练也是这样：同一份数据、同一个配方，种子之间的差别是小的。底噪各自
    独立的话 σ₀ 会大到门槛淹掉一切，那考的就不是接线了。
    """
    rng = np.random.default_rng(base_seed)
    base = rng.random(len(users))
    dirs = []
    for i in range(3):
        jitter = np.random.default_rng(base_seed + 100 + i).random(len(users))
        noise = np.clip(base + 0.01 * jitter, 0.0, 1.0)
        scores = np.clip(signal * y + (1.0 - signal) * noise, 0.0, 1.0)
        dirs.append(_write_result(root / f"seed_{i}", users, scores))
    return tuple(dirs)


def test_compare_runs_end_to_end_from_disk(tmp_path: Path) -> None:
    """面板在 parquet 上，预测在 result_<i>.csv 上，一路跑到判定。"""
    panel = make_panel(SynthConfig(n_users=400, n_periods=24, anchor="A01", seed=5))
    anchor = panel.write(tmp_path / "A01")
    meta, source = open_panel(anchor)
    users = [str(u) for u in source.eval_users(TASK)["user_id"]]
    y = _labels_for(source, users)
    assert len(users) >= 150, "应评人群要够大，否则区间宽到什么也判不出来"

    from evaluator.access import AccessReport

    comp = compare(
        meta,
        source,
        RunDir(
            "cand",
            seeds=(0, 1, 2),
            usage=_usage(),
            prediction_paths=_seed_runs(tmp_path / "runs/cand", users, y, 0.30, 7),
        ),
        RunDir(
            "ref",
            seeds=(0, 1, 2),
            usage=_usage(),
            prediction_paths=_seed_runs(tmp_path / "runs/ref", users, y, 0.10, 23),
        ),
        task=TASK,
        expect=Expect("更高"),
        n_boot=200,
        access=[
            AccessReport(side="candidate", status="verified"),
            AccessReport(side="reference", status="verified"),
        ],
        integrity_status="verified",
    )

    assert comp.mode == "judged"
    assert comp.registrable is True
    assert comp.judgement is not None
    assert comp.judgement.direction == "更高"
    assert comp.judgement.verdict == "通过"
    assert len(comp.candidate_metrics) == 3
    assert comp.candidate_metrics[0].auc > comp.reference_metrics[0].auc
    assert all(p.excludes_zero for p in comp.pairs)
    # Top-k 不该退化：AUC 刚好 1.0 的话这几项就什么也没验到
    assert 0.6 < comp.candidate_metrics[0].auc < 1.0
    assert comp.candidate_metrics[0].topk[5.0].m >= 1


def test_a_noisy_reference_raises_the_threshold_past_a_real_gap(tmp_path: Path) -> None:
    """σ₀ 大、人又少的时候，判定就该是证据不足——哪怕候选明显更准。

    这一条是 02 §6 的设计意图：门槛 T = max(2σ₀, 0.003) 里的 σ₀ 是对照各种子的波动。
    对照自己抖得厉害，就没有资格用它当尺子。
    """
    panel = make_panel(SynthConfig(n_users=60, n_periods=24, anchor="A01", seed=5))
    anchor = panel.write(tmp_path / "A01")
    meta, source = open_panel(anchor)
    users = [str(u) for u in source.eval_users(TASK)["user_id"]]
    y = _labels_for(source, users)

    rng = np.random.default_rng(7)
    cand = tuple(
        _write_result(
            tmp_path / "runs/cand" / f"seed_{i}",
            users,
            np.clip(0.9 * y + 0.1 * rng.random(len(users)), 0.0, 1.0),
        )
        for i in range(3)
    )
    # 对照每个种子各用一份独立底噪，AUC 在种子之间差了十几个点
    ref = tuple(
        _write_result(
            tmp_path / "runs/ref" / f"seed_{i}",
            users,
            np.clip(0.3 * y + 0.7 * rng.random(len(users)), 0.0, 1.0),
        )
        for i in range(3)
    )

    comp = compare(
        meta,
        source,
        RunDir("cand", seeds=(0, 1, 2), usage=_usage(), prediction_paths=cand),
        RunDir("ref", seeds=(0, 1, 2), usage=_usage(), prediction_paths=ref),
        task=TASK,
        expect=Expect("更高"),
        n_boot=120,
    )

    assert comp.mode == "judged"
    assert comp.judgement is not None
    aucs = [m.auc for m in comp.reference_metrics]
    assert max(aucs) - min(aucs) > 0.05, "对照种子之间要真的抖，否则这个测试什么也没验到"
    assert comp.candidate_metrics[0].auc > max(aucs)
    assert comp.judgement.direction == "证据不足"
    assert comp.judgement.verdict == "证据不足"


# --------------------------------------------------------------------------- #
# 坏目录
# --------------------------------------------------------------------------- #


def test_missing_features_dir_says_which_section(tmp_path: Path) -> None:
    source = ParquetSource(tmp_path)
    with pytest.raises(PanelIOError, match="01 §4"):
        source.features()


def test_empty_features_dir_is_not_an_empty_panel(tmp_path: Path) -> None:
    (tmp_path / "features").mkdir()
    with pytest.raises(PanelIOError, match="没有 parquet 分片"):
        ParquetSource(tmp_path).features()


def test_optional_tables_may_be_absent(tmp_path: Path, written) -> None:
    """static 和 labels 是可选的（01 §4）；缺了就是 None，不是报错。"""
    panel, anchor = written
    (anchor / "static.parquet").unlink()
    (anchor / "labels.parquet").unlink()
    source = ParquetSource(anchor)
    assert source.static() is None
    assert source.labels() is None
    assert len(source.features()) > 0
