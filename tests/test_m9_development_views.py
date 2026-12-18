"""01§2.1、§5、§9：把真实分组的七窗投影一路交给编排、挂载、训练和预测入口。"""

from dataclasses import replace
import hashlib
from pathlib import Path
import shutil

import pytest

from evaluator.development_vault import check_snapshot, validated
from launcher import core, round_jobs
from ledger.usage import UsageLedger
from panel_io import repertoire, taste
from panel_io.meta import PanelMeta, meta_fingerprint
from panel_io.synth import SynthConfig, make_panel
from panel_io.views import manifest
from rsi import first_round, schema, study, windows

TASK = "drop_50"
ROOT = Path(__file__).resolve().parents[1]


def columns():
    # 独立写出公开的列定义，防止校验常量变化时夹具跟着错误漂移。
    weekly = ["活跃"]*5 + ["反馈"]*4 + ["比例", "比例", "时长", "间隔", "比例"]
    groups = weekly*4 + ["周内日序列"]*21 + ["会话"]*8 + ["曲库持续性"]*196 + ["相邻时距"]*30 + ["早期曲目"]*35
    return [dict(name=f"c_{i:03}", kind="numeric", group=g,
                 transform="log1p" if i < 14 or 56 <= i < 311 else "none") for i, g in enumerate(groups)]


def projection(name, end):
    return dict(contract_version="1.1", schema_version="panel-2", dataset="yambda_5b", anchor=name,
                period_unit="week", n_periods=12, feature_start=end-11, feature_end=end,
                static=[], columns=columns(), fitted=[dict(name="item_context", max_period=11, sha256="a"*64)],
                tasks=[dict(name=TASK, label_start=end+1, label_end=end+4, available_at=end+4)])


def test_schedule_roles_and_frozen_coordinates():
    assert repertoire.LAST_FEATURE == 19 and repertoire.WEEKS == 24 and "R17" not in repertoire.WINDOWS
    schedule = windows.schedule("five")
    assert list(taste.DEVELOPMENT["train"]) == schedule["training_ends"]
    assert list(taste.DEVELOPMENT["inference"]) == schedule["judgement_ends"]
    assert {**taste.DEVELOPMENT["train"], **taste.DEVELOPMENT["inference"]} == first_round.DEVELOPMENT
    signatures = set()
    for role, ends in taste.DEVELOPMENT.items():
        for end, aliases in ends.items():
            for name in (*aliases, f"W{end}"):
                meta = PanelMeta.from_json(projection(name, end), projected=True)
                assert taste.check_development(meta, role) == "a"*64
                signatures.add(meta_fingerprint(meta))
                with pytest.raises(ValueError, match="角色"):
                    taste.check_development(meta, "inference" if role == "train" else "train")
    assert len(signatures) == 1
    changed = replace(meta, fitted=(replace(meta.fitted[0], sha256="b"*64),))
    assert meta_fingerprint(changed) not in signatures


@pytest.mark.parametrize("issue", ["旧版", "版本", "错周", "锁定", "错组", "删组", "向量超期",
                                   "错任务", "短标签", "监督超期", "历史列", "错变换", "漏向量"])
def test_bad_window_or_layout(issue):
    value = projection("R17", 17)
    if issue == "旧版":
        value["contract_version"] = "0.4"
    elif issue == "版本":
        value["schema_version"] = "panel-1"
    elif issue == "错周":
        value["anchor"] = "R15"
    elif issue == "锁定":
        value = projection("W31", 31)
    elif issue == "错组":
        value["columns"][300]["group"] = "曲库持续性"
    elif issue == "删组":
        for col in value["columns"][311:]:
            col.pop("group")
    elif issue == "向量超期":
        value["fitted"][0]["max_period"] = 12
    elif issue == "错任务":
        value["tasks"][0]["name"] = "drop_75"
    elif issue == "短标签":
        value["tasks"][0]["label_end"] = 18
    elif issue == "监督超期":
        value["tasks"][0]["available_at"] = 24
    elif issue == "历史列":
        value["columns"][1]["window"] = 2
    elif issue == "错变换":
        value["columns"][1]["transform"] = "none"
    else:
        value["fitted"] = []
    with pytest.raises(ValueError, match="01"):
        meta_fingerprint(PanelMeta.from_json(value, projected=True))


def make_views(base):
    """只生成合成材料。真实时间边界和列语义固定，训练侧不保留任何测试名单或统计。"""
    pytest.importorskip("pyarrow")
    evidence = dict(dataset="yambda_5b", task=TASK, data_version="synthetic", negatives_observable=True,
                    complete_weeks=list(range(32)), available_at={str(e): e+4 for e in (11, 13, 15, 17, 19)})
    rows = []
    for end, aliases in first_round.DEVELOPMENT.items():
        name = aliases[0]
        view = base / "views" / name
        data = make_panel(SynthConfig(n_users=128, anchor=name, feature_start=end-11, dataset="yambda_5b",
                                     contract_version="1.1", tasks=(TASK,), n_numeric=346, n_static_numeric=0,
                                     n_static_enum=0, n_enum=0, n_hist=0))
        data.features["c_001"] = data.features["c_001"].abs()
        role = "train" if end <= 19 else "inference"
        roster = None
        projected = projection(name, end)
        train = data.labels.loc[data.labels.split == "train"].copy()
        if role == "train":
            data.labels = train
            data.eval_users.clear()
        else:
            roster = data.meta_json["tasks"][0]["eval_users"]["sha256"]
            # 仅测试构建器生成独立库，后续模型命令只收到 view 路径。
            held = data.labels.loc[data.labels.split == "test"].copy()
            vault = base / "vault" / name
            vault.mkdir(parents=True)
            held.to_parquet(vault / "test_labels.parquet", index=False)
            known = held.dropna(subset=[TASK]).sort_values("user_id")
            raw = b"".join(schema.canonical([u, int(y)]) + b"\n" for u, y in zip(known.user_id, known[TASK], strict=True))
            data.meta_json.update(schema_version="panel-2", columns=projected["columns"], fitted=projected["fitted"])
            data.meta_json["tasks"][0]["test_labels"] = dict(n=len(known), sha256=hashlib.sha256(raw).hexdigest())
            data.labels = train
            data.write(base / "truth" / name)
            data.labels = None
        data.meta_json = projected
        data.write(view)
        receipt = dict(role=role, validated="yambda_5b/"+name, files=manifest(view))
        schema.save(view / "receipt.json", receipt)
        rows.append(dict(anchor=name, feature_end=end, role=role, view_sha256=schema.digest(receipt),
                         eval_users_sha256=roster))
    catalog = dict(evidence_sha256=schema.digest(evidence), views=rows)
    return dict(code=ROOT, round_id="synthetic", max_card_hours=1.0, evidence=evidence, catalog=catalog,
                views=base / "views")


def snapshot_digest(panel, vault):
    return schema.digest(dict(panel=manifest(panel), vault=core.tree_digests(vault)))


@pytest.fixture(scope="module")
def snapshots(tmp_path_factory):
    base = tmp_path_factory.mktemp("snapshots").resolve()
    settings = make_views(base)
    return base, settings["catalog"]["views"]


def test_preflight_checks_files_without_decoding_truth(snapshots, monkeypatch):
    import pandas as pd

    base, rows = snapshots
    paths = {k: base / k for k in ("views", "truth", "vault")}
    truth = {a: snapshot_digest(base / "truth" / a, base / "vault" / a) for a in ("J1", "J2")}
    original = pd.read_parquet

    def limited(path, *args, **kw):
        assert not Path(path).is_relative_to(paths["vault"])
        if Path(path).name == "labels.parquet":
            assert kw.get("columns") == ["split"] and Path(path).is_relative_to(paths["views"])
        return original(path, *args, **kw)

    with monkeypatch.context() as checks:
        checks.setattr(pd, "read_parquet", limited)
        assert round_jobs.preflight_inputs(paths, rows, truth) is None
        with pytest.raises(schema.Blocked, match="J2"):
            round_jobs.preflight_inputs(paths, rows, dict(truth, J2="0"*64))
    for row in rows[-2:]:
        a = row["anchor"]
        meta, source = validated(base / "truth" / a, base / "vault" / a, TASK, truth[a],
                                 base / "views" / a, row["view_sha256"], row["eval_users_sha256"])
        assert meta.anchor == a and set(source.labels().split) == {"test"}


@pytest.mark.parametrize("issue", ["目标变短", "周改日", "延迟", "统计冒充", "拟合摘要", "变列", "多分片",
                                   "少分片", "多静态表", "错名单", "错视图", "多标签", "漏登记"])
def test_independently_frozen_snapshots_must_match(snapshots, tmp_path, issue):
    base, rows = snapshots
    row = rows[-2]
    panel = tmp_path.resolve() / "truth" / "J1"
    shutil.copytree(base / "truth" / "J1", panel)
    vault, view = base / "vault" / "J1", base / "views" / "J1"
    raw = schema.read(panel / "meta.json")
    task = raw["tasks"][0]
    if issue == "目标变短":
        task.update(label_end=24, available_at=24)
    elif issue == "周改日":
        raw["period_unit"] = "day"
    elif issue == "延迟":
        task["available_at"] += 1
    elif issue == "统计冒充":
        task["test_labels"]["n"] = True
    elif issue == "拟合摘要":
        raw["fitted"][0]["sha256"] = "b"*64
    elif issue == "变列":
        raw["columns"][310]["group"] = "曲库持续性"
    elif issue == "多分片":
        (panel / "features" / "extra.parquet").write_bytes(b"extra")
    elif issue == "少分片":
        next((panel / "features").glob("*.parquet")).unlink()
    elif issue == "多静态表":
        (panel / "static.parquet").write_bytes(b"extra")
    elif issue == "错名单":
        row = dict(row, eval_users_sha256="e"*64)
    elif issue == "错视图":
        row = dict(row, view_sha256="e"*64)
    elif issue == "多标签":
        (panel / "test_labels.parquet").write_bytes(b"extra")
    else:
        task.pop("test_labels")
    schema.save(panel / "meta.json", raw, replace=True)
    # 重算完整端摘要，确保失败原因不是旧哈希。
    with pytest.raises(ValueError, match="标签库"):
        check_snapshot(panel, vault, TASK, snapshot_digest(panel, vault), view,
                       row["view_sha256"], row["eval_users_sha256"])


def test_seven_views_through_tree_and_network(tmp_path):
    """开发档小样本只查接口、继承与人群一致性，指标由原有实现生成。"""
    for name in ("torch", "lightgbm", "safetensors", "pyarrow"):
        pytest.importorskip(name)
    base = tmp_path.resolve()
    settings = make_views(base)
    graph = study.build(**settings)
    assert len(graph["jobs"]) == 24 and not graph["training_authorized"]
    rows = settings["catalog"]["views"]
    ledger = UsageLedger()
    panels = [settings["views"] / row["anchor"] for row in rows[:5]]
    for path in panels:
        assert ledger.register(path).tasks[TASK].eval_users is None
        assert core.panel_mounts(path, "train")[1]["split"] == "train"
    key = base / "key"
    key.write_bytes(b"s"*32)
    key.chmod(0o600)
    common = dict(key=key, task=TASK, registry=base / "registry", extra_args=["--quiet"])
    recipes = {"tree": dict(first_round.tree_recipe("history", 31), rounds=3, min_data_in_leaf=8, threads=1)}
    for arm in first_round.NETWORKS:
        params = schema.read(ROOT / "recipes" / (arm + ".json"))
        params["train"].update(epochs=1, batch_size=64)
        recipes[arm] = params
    populations = set()
    for arm, recipe in recipes.items():
        path = base / (arm + ".json")
        schema.save(path, recipe)
        fit = core.LaunchRequest(role="train", panels=panels, out=base / arm, recipe=path, seed=17, **common)
        log = core.launch(fit)
        assert log["exit_code"] == 0
        report = schema.read(fit.out / "train_report.json")
        populations.add(round_jobs.population(report))
        assert [r["view_sha256"] for r in report["anchors"]] == [r["view_sha256"] for r in rows[:5]]
        for row in rows[-2:]:
            view = settings["views"] / row["anchor"]
            pred = core.LaunchRequest(role="predict", panels=[view], out=base / (arm + row["anchor"]),
                                      model=fit.out, **common)
            signed = core.launch(pred)
            assert signed["exit_code"] == 0 and signed["parents"][0]["record_sha256"] == core.record_digest(log)
            assert core.verify_access_log(pred.out, core.read_key(key), pred.registry) == signed
            result = schema.read(pred.out / "predict_report.json")
            assert result["eval_users"]["sha256"] == row["eval_users_sha256"]
    assert len(populations) == 1
