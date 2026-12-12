"""`UsageLedger` 的反例（M3）。

M3 的三条验收里有两条在这个文件：`split == 'test'` 读标签抛错，`data_usage` 与实际读取
一致。另外按 M1 / M2 的做法，账本的每一道闸门都配一个故意违规的反例——规则写错方向
（把合法的放过去）比漏判更难发现，所以每条都要有东西撞上去。

最后一条测试是静态扫描：`train.py`、`predict.py` 和 `model/` 里不许出现
`PanelReader(`。这是整个设计的支点——拿不到账本就拿不到读取器——而它靠的不是纪律，
所以要有一条测试守着。
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ledger.usage import DataUse, LedgerError, UsageLedger, latest_cutoff_in
from panel_io.reader import UserFilter
from panel_io.synth import SynthConfig, make_panel

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def panel():
    return make_panel(SynthConfig(n_users=60, n_periods=6, tasks=("churn",), seed=3))


@pytest.fixture
def ledger(panel):
    led = UsageLedger()
    led.register(meta=panel.meta(), source=panel.source(), role="--panel")
    return led


# ------------------------------------------------- 闸门 1：test 标签读不到


def test_open_labels_rejects_test_split(panel, ledger):
    """01 §8 规则 2：不得读取 test 的标签。M3 的第三条验收。"""
    with pytest.raises(LedgerError) as exc:
        ledger.open_labels(panel.meta(), task="churn", use="finetune", split="test")
    assert "01 §8" in str(exc.value)
    # 抛了错就不该留下登记：否则报告里会出现一条根本没读成的用途
    assert ledger.to_json() == []


def test_open_labels_accepts_train_split(panel, ledger):
    reader = ledger.open_labels(panel.meta(), task="churn", use="finetune", split="train")
    assert reader.n_users > 0
    (entry,) = ledger.to_json()
    assert entry["reads"] == "labels:churn"
    assert entry["split"] == "train"


def test_open_labels_requires_a_split(panel, ledger):
    """不限定 split 的读取等于把 test 也读进来了。"""
    with pytest.raises(LedgerError, match="必须明确 split"):
        ledger.open_labels(panel.meta(), task="churn", use="finetune", split=None)  # type: ignore[arg-type]


def test_open_features_cannot_reach_labels(panel, ledger):
    """读特征的那条路不接受 task / split，所以碰不到 labels 表。

    `PanelReader` 一旦带上 `task`，`_select_users` 就会去读 labels；如果 `open_features`
    把这两个参数透传出去，「读特征」就成了绕过闸门 1 的暗道。
    """
    with pytest.raises(TypeError):
        ledger.open_features(panel.meta(), "norm_stats", task="churn")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ledger.open_features(panel.meta(), "norm_stats", split="test")  # type: ignore[call-arg]
    reader = ledger.open_features(panel.meta(), "norm_stats")
    assert reader.task is None and reader.split is None
    for batch in reader:
        assert batch.label is None
        break


# ------------------------------------------- 闸门 2：只认登记过的面板


def test_unregistered_panel_cannot_be_read(panel):
    """03 §1：模型只能读显式参数给出的数据。"""
    led = UsageLedger()
    with pytest.raises(LedgerError) as exc:
        led.open_features(panel.meta(), "norm_stats")
    assert "没有登记过" in str(exc.value)
    assert "03 §1" in str(exc.value)


def test_register_rejects_a_second_source_for_the_same_panel(panel):
    """同一个 panel_id 登记两份不同的数据，后面读到哪一份就说不清了。"""
    other = make_panel(SynthConfig(n_users=20, n_periods=6, tasks=("churn",), seed=9))
    led = UsageLedger()
    led.register(meta=panel.meta(), source=panel.source(), role="--panel")
    with pytest.raises(LedgerError, match="已经按 --panel 登记过"):
        led.register(meta=other.meta(), source=other.source(), role="--pretrain-panel")


def test_register_rejects_a_missing_directory(tmp_path):
    led = UsageLedger()
    with pytest.raises(LedgerError, match="不是目录"):
        led.register(tmp_path / "没有这个目录", role="--panel")


# ------------------------------------------------------- 用途枚举


def test_feature_use_must_be_in_the_enum(panel, ledger):
    with pytest.raises(LedgerError, match="读特征的 use"):
        ledger.open_features(panel.meta(), "finetune")  # type: ignore[arg-type]


def test_label_use_has_no_early_stop(panel, ledger):
    """审视（二）：早停去掉了，`early_stop` 从类型层面就不该存在。"""
    with pytest.raises(LedgerError) as exc:
        ledger.open_labels(panel.meta(), task="churn", use="early_stop", split="train")  # type: ignore[arg-type]
    assert "early_stop" in str(exc.value)


def test_unknown_task_is_rejected(panel, ledger):
    with pytest.raises(LedgerError, match="没有任务"):
        ledger.open_labels(panel.meta(), task="没有这个任务", use="finetune", split="train")


# ------------------------------------------------------- 截止期（01 §9）


def test_cutoffs_follow_contract(panel, ledger):
    """读特征取 feature_end，读标签取该任务的 available_at（01 §9）。"""
    meta = panel.meta()
    ledger.open_features(meta, "norm_stats")
    ledger.open_labels(meta, task="churn", use="finetune", split="train")
    by_use = {u["use"]: u for u in ledger.to_json()}
    assert by_use["norm_stats"]["cutoff"] == meta.feature_end
    assert by_use["finetune"]["cutoff"] == meta.tasks["churn"].available_at
    # 问题说明 1：跨数据集的 cutoff 不可比，所以每条都带 dataset
    assert {u["dataset"] for u in ledger.to_json()} == {meta.dataset}


# ------------------------------- 验收：data_usage 与实际读取一致


def test_data_usage_matches_actual_reads(panel, ledger):
    """M3 的第二条验收。同一用途读两遍登记一条，但 `reads` 里两次都在。"""
    meta = panel.meta()
    ledger.open_features(meta, "norm_stats")
    ledger.open_labels(
        meta,
        task="churn",
        use="finetune",
        split="train",
        user_filter=UserFilter(fraction=0.25, purpose="val_split", complement=True),
    )
    ledger.open_labels(
        meta,
        task="churn",
        use="finetune",
        split="train",
        user_filter=UserFilter(fraction=0.25, purpose="val_split"),
    )
    usage = ledger.to_json()
    assert len(usage) == 2, "训练集和验证集是同一次 finetune 读取，登记一条"
    reads = ledger.stamp()["reads"]
    assert len(reads) == 3, "实际读了三次，对账要看得见"
    logged = {(u["panel"], u["use"], u["reads"], u.get("split")) for u in usage}
    actual = {(r["panel"], r["use"], r["reads"], r.get("split")) for r in reads}
    assert logged == actual
    # 03 §3：读取顺序由种子决定并写入报告。训练集和验证集不是同一批人。
    fingerprints = {r["order_fingerprint"] for r in reads}
    assert len(fingerprints) == 3


def test_val_split_and_its_complement_partition_the_users(panel, ledger):
    """01 §8 规则 2 的验证集：不重不漏，而且用 val_split 的盐，不与阶梯共用。"""
    meta = panel.meta()
    val = ledger.open_labels(
        meta,
        task="churn",
        use="finetune",
        split="train",
        user_filter=UserFilter(fraction=0.3, purpose="val_split"),
    )
    train = ledger.open_labels(
        meta,
        task="churn",
        use="finetune",
        split="train",
        user_filter=UserFilter(fraction=0.3, purpose="val_split", complement=True),
    )
    whole = ledger.open_labels(meta, task="churn", use="finetune", split="train")
    val_users = set(val._order)  # noqa: SLF001
    train_users = set(train._order)  # noqa: SLF001
    assert not (val_users & train_users)
    assert val_users | train_users == set(whole._order)  # noqa: SLF001


# ------------------------------------------------------- 继承（01 §9）


def test_inherit_copies_the_init_models_usage(tmp_path, panel, ledger):
    init = tmp_path / "init_model"
    init.mkdir()
    inherited_usage = [
        {"panel": "yambda_500m/A01", "use": "pretrain", "reads": "features", "cutoff": 19},
        {"panel": "yambda_500m/A02", "use": "finetune", "reads": "labels:churn", "cutoff": 27},
    ]
    (init / "train_report.json").write_text(
        json.dumps({"data_usage": inherited_usage}, ensure_ascii=False), encoding="utf-8"
    )
    ledger.open_features(panel.meta(), "norm_stats")
    ledger.inherit(init)
    usage = ledger.to_json()
    assert usage[-1]["use"] == "inherited"
    assert usage[-1]["from_init"] == str(init)
    assert usage[-1]["data_usage"] == inherited_usage, "原样挂进来，不重算截止期"
    # 继承来的截止期也算进最晚截止期（predict_report.json 要这个）
    assert ledger.latest_cutoff() == 27


def test_inherit_without_a_report_is_an_error(tmp_path, ledger):
    """02 §6：表中缺项，与越界同样处理。"""
    empty = tmp_path / "空模型目录"
    empty.mkdir()
    with pytest.raises(LedgerError, match="train_report.json"):
        ledger.inherit(empty)


def test_latest_cutoff_in_walks_the_nested_list():
    usage = [
        {"panel": "a/A1", "use": "norm_stats", "reads": "features", "cutoff": 5},
        {"from_init": "m", "use": "inherited", "data_usage": [{"cutoff": 31}, {"cutoff": 12}]},
    ]
    assert latest_cutoff_in(usage) == 31
    assert latest_cutoff_in([]) is None


# --------------------------------------------- 绕过账本要盖戳（风险 1）


def test_unsafe_read_is_closed_by_default(panel):
    led = UsageLedger()
    with pytest.raises(LedgerError, match="--unsafe-read"):
        led.unsafe_read("some/path", reason="临时看一眼")
    assert led.unsafe_reads == ()


def test_unsafe_read_stamps_when_allowed():
    led = UsageLedger(allow_unsafe_read=True)
    led.unsafe_read("panel/A00/features", reason="适配器调试")
    assert led.stamp()["unsafe_read"] == [
        {"path": "panel/A00/features", "reason": "适配器调试"}
    ]


def test_unsafe_read_needs_a_reason():
    led = UsageLedger(allow_unsafe_read=True)
    with pytest.raises(LedgerError, match="理由"):
        led.unsafe_read("panel/A00/features", reason="   ")


# ------------------------------------- 支点：没有别的构造读取器的路径


def _reader_constructions(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
        if name == "PanelReader":
            hits.append(f"{path.name}:{node.lineno}")
    return hits


def test_only_the_ledger_constructs_panel_readers():
    """拿不到 `UsageLedger` 就拿不到 `PanelReader`。这条靠测试守，不靠纪律。

    扫 `train.py`、`predict.py` 和 `model/`：一旦出现 `PanelReader(`，就有一条读取不过
    账本，于是 `data_usage` 可能缺项，而 02 §6 把缺项当越界处理。
    """
    files = [REPO / "train.py", REPO / "predict.py", *sorted((REPO / "model").rglob("*.py"))]
    hits = [h for f in files if f.is_file() for h in _reader_constructions(f)]
    assert hits == [], f"这些地方绕过了账本直接造读取器：{hits}"


def test_the_ledger_itself_is_the_one_place_that_does():
    """反过来也查一遍：账本里确实有那两处构造，不然上一条测试是空转的。"""
    hits = _reader_constructions(REPO / "ledger" / "usage.py")
    assert len(hits) == 2, f"ledger/usage.py 里应该正好有 open_features 和 open_labels 两处，得到 {hits}"


def test_data_use_json_follows_the_contract_shape():
    """03 §1 的那个例子长什么样，登记项就该长什么样。"""
    use = DataUse(
        panel="yambda_500m/A02",
        use="finetune",
        reads="labels:churn",
        cutoff=27,
        dataset="yambda_500m",
        split="train",
    )
    assert use.to_json() == {
        "panel": "yambda_500m/A02",
        "use": "finetune",
        "reads": "labels:churn",
        "cutoff": 27,
        "dataset": "yambda_500m",
        "split": "train",
    }
    features = DataUse(
        panel="yambda_500m/A01", use="pretrain", reads="features", cutoff=19, dataset="yambda_500m"
    )
    assert "split" not in features.to_json(), "读特征没有 split，不要填一个空的进去"


def test_feature_reader_never_opens_labels(panel, ledger, monkeypatch):
    def forbidden():
        pytest.fail("01 §9：特征读取触碰了标签表")

    monkeypatch.setattr(ledger.source_of(panel.meta()), "labels", forbidden)
    reader = ledger.open_features(panel.meta(), "norm_stats")
    assert reader.n_users and next(iter(reader)).label is None
