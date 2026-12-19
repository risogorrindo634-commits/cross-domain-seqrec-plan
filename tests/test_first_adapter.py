"""首轮原始事件时间边界、角色、覆盖证明及宿主收件。只测试数据接口，不派发训练。"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from adapters import first_round as source, panels, taste, yambda
from adapters.first_round import TRAIN_ENDS, INFERENCE_ENDS, TASK
from panel_io.meta import MetaError
from panel_io.tables import canonical_user_digest
from panel_io.views import verify_view
from rsi import study, windows


def evidence():
    return dict(
        dataset="yambda_5b",
        task="drop_50",
        data_version="fixture-1",
        complete_weeks=list(range(32)),
        available_at={str(end): end + 4 for end in TRAIN_ENDS.values()},
        negatives_observable=True,
    )


def events(weeks=32):
    uid, week, event = (x.ravel() for x in np.indices((32, weeks, 6)))
    # 每个窗口分别安排两个切分的下降样例，保持全部收听事件和首窗总数不变。
    ratio = 50 + uid % 50
    for group in ("test", "train"):
        people = [i for i in range(32) if panels.split_of(f"u{i:010}") == group]
        for i, end in enumerate((*TRAIN_ENDS.values(), *INFERENCE_ENDS.values())):
            person = people[i % len(people)]
            drop = (uid == person) & (week > end) & (week <= end + 4) & (event >= 2)
            ratio[drop] = 20
    return pd.DataFrame(
        dict(
            uid=uid,
            timestamp=week * yambda.WEEK + event * 3600,
            item_id=event % 2,
            event_type="listen",
            played_ratio_pct=ratio,
            track_length_seconds=80 + uid,
            is_organic=uid % 2,
        )
    )


def items():
    weeks = [32 * 6] * 12
    meta = dict(
        dataset="yambda_5b",
        name="item_context",
        max_period=11,
        sha256="1" * 64,
        weeks=weeks,
        events=sum(weeks),
    )
    table = np.zeros((3, 16), dtype=np.float32)
    table[0, 0] = 1
    table[1, 0] = -1
    return taste.FrozenItems(
        pd.Index(np.array([0, 1], dtype=np.int64)),
        table,
        weeks,
        json.dumps(meta).encode(),
        np.zeros(2, dtype=bool),
    )


@pytest.fixture()
def weekly(tmp_path, monkeypatch):
    path = tmp_path / "weekly.parquet"
    raw = tmp_path / "history.parquet"
    events().to_parquet(raw, index=False)
    monkeypatch.setattr(taste.FrozenItems, "load", lambda folder: items())
    yambda.aggregate(
        raw,
        path,
        batch_size=351,
        detail=True,
        repertoire=True,
        interval=True,
        early_items=tmp_path,
        first_round=True,
    )
    return path


def test_development_data_to_host(tmp_path, weekly):
    # 文件和名单的收件测试不读取任何判定期标签。评测标签的入口留在独立评测器。
    views, vault = tmp_path / "views", tmp_path / "vault"
    summary = evidence()
    catalog = source._project(weekly, views, tmp_path / "truth", vault, "1" * 64, summary)
    assert len(catalog["views"]) == 7
    built = study.build(
        Path(__file__).resolve().parents[1], "input-check", 8, evidence=summary, catalog=catalog, views=views
    )
    assert not built["registrable"] and not built["training_authorized"] and len(built["jobs"]) == 24
    assert all(j["backend"] == "cpu" and j["role"] == "train" for j in built["jobs"])
    for a in TRAIN_ENDS:
        assert verify_view(views / a, "yambda_5b/" + a, "train")
        assert not (views / a / "eval_users").exists() and not (vault / a).exists()
    for a, end in INFERENCE_ENDS.items():
        raw = events()
        h = raw[(raw.timestamp // yambda.WEEK).between(end - 3, end) & (raw.played_ratio_pct >= 50)]
        expected = [
            f"u{i:010}"
            for i, n in h.groupby("uid").size().items()
            if n >= 20 and panels.split_of(f"u{i:010}") == "test"
        ]
        d = views / a
        assert not (d / "labels.parquet").exists() and verify_view(d, "yambda_5b/" + a, "inference")
        assert (vault / a / "test_labels.parquet").is_file()
        ids = pd.read_parquet(d / "eval_users" / "drop_50.parquet")
        assert list(ids) == ["user_id"] and ids.user_id.tolist() == expected
        row = next(row for row in catalog["views"] if row["anchor"] == a)
        assert row["eval_users_sha256"] == canonical_user_digest(expected)
        assert not set(json.loads((d / "meta.json").read_text())["tasks"][0]) & {
            "eval_users",
            "n_population",
            "positive_rate",
        }
    # 从第 20 周起不能一直填零。末个推理周的时距和首窗曲目覆盖须来自原事件。
    f = pd.read_parquet(views / "J2" / "features" / "part-00000.parquet")
    assert f.loc[f.period == 11, "c_343"].eq(1).all()
    assert f.loc[f.period == 11, "c_281"].gt(0).all()


@pytest.mark.parametrize("end", [*TRAIN_ENDS.values(), *INFERENCE_ENDS.values()])
def test_future_and_monthly_canary_are_invisible(weekly, end):
    frame = pq.read_table(weekly).to_pandas()
    users, split, base, details = source.inspect_part(frame)
    role = "train" if end <= 19 else "inference"
    eligible = source.select_users(base, split, end, role)
    values, present = source.feature_block(base, details, end)
    base[:, end + 1 :] = 10000
    details[:, end + 1 :] = 10000
    changed, mask = source.feature_block(base, details, end)
    np.testing.assert_array_equal(values, changed)
    np.testing.assert_array_equal(present, mask)
    np.testing.assert_array_equal(eligible, source.select_users(base, split, end, role))
    assert not values[:, :4, 85:281].any()


def test_min_history_is_inclusive_without_future():
    base = np.zeros((4, 24, 14), np.float32)
    base[:, -1, 0] = 21
    base[:, -1, 2] = [20, 19, 21, 20]
    role = np.array(["test", "test", "test", "train"])
    assert source.select_users(base, role, 23, "inference").tolist() == [True, False, True, False]
    with pytest.raises(MetaError):
        source.select_users(base, role, 23, "train")


@pytest.mark.parametrize(
    "field,bad",
    [
        ("negatives_observable", False),
        ("complete_weeks", list(range(31))),
        ("complete_weeks", list(range(33))),
        ("complete_weeks", list(reversed(range(32)))),
        ("available_at", {"19": 23}),
        ("data_version", ""),
        ("task", "other"),
        ("dataset", "other"),
        ("unregistered", 0),
    ],
)
def test_coverage_bad(field, bad):
    with pytest.raises(MetaError):
        source.coverage(dict(evidence(), **{field: bad}))


def test_covered_weeks_are_not_rounded():
    doc = evidence()
    assert source.coverage(doc) == windows.verify(doc)["evidence_sha256"]
    doc["available_at"]["19"] = 23.0
    with pytest.raises(MetaError):
        source.coverage(doc)


def test_first_source_does_not_accept_other_input(weekly, tmp_path):
    raw = pa.Table.from_pandas(events(33), preserve_index=False)
    with pytest.raises(ValueError, match="超出"):
        yambda.summarize(raw, interval=True, repertoire=True, early_items=items(), first_round=True)
    with pytest.raises(ValueError, match="首轮"):
        yambda.summarize(raw, first_round=True)
    with pytest.raises(ValueError, match="原|来源"):
        source._project(
            weekly, tmp_path / "views", tmp_path / "truth", tmp_path / "vault", "2" * 64, evidence()
        )


def test_late_event_rejected_before_any_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(taste.FrozenItems, "load", lambda folder: items())
    path = tmp_path / "extra.parquet"
    events(33).to_parquet(path, index=False)
    out = tmp_path / "output.parquet"
    with pytest.raises(ValueError, match="授权边界"):
        yambda.aggregate(path, out, interval=True, repertoire=True, early_items=tmp_path, first_round=True)
    assert not out.exists()


def test_incomplete_week_and_duplicate_row_fail(weekly):
    frame = pq.read_table(weekly).to_pandas()
    with pytest.raises(MetaError):
        source.inspect_part(pd.concat([frame.iloc[:1], frame]))
    frame.loc[0, "qualified"] = 100
    with pytest.raises(MetaError):
        source.inspect_part(frame)


def test_source_separation_does_not_use_unreleased_package(tmp_path):
    # 正式准备入口要先拒绝未发布的目录，不能先试开事件文件。
    with pytest.raises((MetaError, SystemExit)):
        source.prepare(
            trust=tmp_path / "unknown",
            events=tmp_path / "events",
            items=tmp_path / "items",
            evidence=tmp_path / "coverage",
            events_sha256="a" * 64,
            weights_sha256="b" * 64,
            fit_sha256="c" * 64,
            evidence_sha256="d" * 64,
            output=tmp_path / "out",
            truth=tmp_path / "panels",
            vault=tmp_path / "box",
            scratch=tmp_path / "work",
        )
    assert not (tmp_path / "work").exists() and not (tmp_path / "out").exists()


def test_frozen_development_views_reach_independent_service(tmp_path, weekly, monkeypatch):
    """仅合成夹具。预检不得解码任何判定标签，独立评测器沿用自己的入口。"""
    from evaluator.development_vault import validated
    from launcher import core, round_jobs
    from panel_io.views import manifest
    from rsi import schema

    base = tmp_path.resolve()
    paths = {k: base / k for k in ("truth", "vault", "views")}
    rows = source._project(weekly, paths["views"], paths["truth"], paths["vault"], "1" * 64, evidence())[
        "views"
    ]
    truth = {
        a: schema.digest(
            dict(panel=manifest(paths["truth"] / a), vault=core.tree_digests(paths["vault"] / a))
        )
        for a in INFERENCE_ENDS
    }
    original = pd.read_parquet

    def no_label_access(path, *args, **kwargs):
        path = Path(path)
        assert not path.is_relative_to(paths["vault"])
        if path.name == "labels.parquet":
            assert path.is_relative_to(paths["views"]) and kwargs["columns"] == ["split"]
        return original(path, *args, **kwargs)

    with monkeypatch.context() as checks:
        checks.setattr(pd, "read_parquet", no_label_access)
        round_jobs.preflight_inputs(paths, rows, truth)
        with pytest.raises(schema.Blocked, match="J2"):
            round_jobs.preflight_inputs(paths, rows, dict(truth, J2=truth["J1"]))
    for row in rows[-2:]:
        a = row["anchor"]
        view = paths["views"] / a
        panel = paths["truth"] / a
        vault = paths["vault"] / a
        assert {p.name for p in vault.iterdir()} == {"test_labels.parquet"}
        assert set(pd.read_parquet(panel / "labels.parquet", columns=["split"]).split) == {"train"}
        check, _ = validated(panel, vault, TASK, truth[a], view, row["view_sha256"], row["eval_users_sha256"])
        assert check.anchor == a and check.has_backfilled_key
        assert not (view / "labels.parquet").exists()
        assert all(not (panel / p).samefile(view / p) for p in manifest(view))
        assert set(json.loads((view / "meta.json").read_text())["tasks"][0]) == {
            "name",
            "label_start",
            "label_end",
            "available_at",
        }
        assert set(manifest(panel)) == set(manifest(view)) | {"labels.parquet"}


@pytest.mark.parametrize("issue", ["缺反例", "切分不一", "重复用户", "缺资格", "同一目录", "目录嵌套"])
def test_incomplete_deliveries_refused(tmp_path, issue):
    frame = pd.DataFrame(
        dict(user_id=["u01", "u02", "u03"], split=["train"] * 3, drop_50=pd.array([0, 1, 1], dtype="Int8"))
    )
    if issue in ("同一目录", "目录嵌套"):
        p = [
            tmp_path / k
            for k in ("source", "frozen", "coverage", "trust", "scratch", "out", "truth", "vault")
        ]
        p[7] = p[6] if issue == "同一目录" else p[6] / "held"
        with pytest.raises(MetaError, match="独立"):
            source._paths(*p)
        return
    if issue == "缺反例":
        frame.loc[0, TASK] = 1
    if issue == "切分不一":
        frame.loc[2, "split"] = "test"
    if issue == "重复用户":
        frame.loc[1, "user_id"] = "u01"
    if issue == "缺资格":
        frame[TASK] = pd.array([None] * len(frame), dtype="Int8")
    with pytest.raises(MetaError):
        source._finish(
            tmp_path / "views", tmp_path / "truth", tmp_path / "vault", "A01", "train", [frame], "1" * 64
        )
    assert not (tmp_path / "views").exists()


def test_parallel_and_single_thread_are_identical(tmp_path, monkeypatch):
    """同人跨批、不同曲目分配到不同线程。串行与并行应有相同的文件字节。"""
    data = events()
    data["item_id"] = data.uid % 2
    path = tmp_path / "raw.parquet"
    data.to_parquet(path, index=False)
    monkeypatch.setattr(taste.FrozenItems, "load", lambda folder: items())
    once = dict(batch_size=203, detail=True, repertoire=True, interval=True, early_items=tmp_path,
                first_round=True)
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    yambda.aggregate(path, a, workers=1, **once)
    yambda.aggregate(path, b, workers=4, **once)
    assert a.read_bytes() == b.read_bytes()
    frame = pq.read_table(b).to_pandas()
    assert len(frame) == 32 * 32
    source.inspect_part(frame)


@pytest.mark.parametrize("count", [-1, 0, True, 1.1, 17, "4"])
def test_workers_must_be_bounded_before_opening_events(tmp_path, count):
    with pytest.raises(ValueError, match="线程数"):
        yambda.aggregate(tmp_path / "raw", tmp_path / "weekly", first_round=True, workers=count)
    with pytest.raises(ValueError, match="线程数"):
        yambda.aggregate(tmp_path / "raw", tmp_path / "weekly", workers=2)


@pytest.mark.parametrize(
    "name,bad",
    [
        ("uid", -1), ("uid", 2**32), ("item_id", 0.25), ("timestamp", -1),
        ("played_ratio_pct", 2**16), ("played_ratio_pct", -1), ("track_length_seconds", -12),
        ("track_length_seconds", 1.4), ("is_organic", 2), ("event_type", None),
    ],
)
def test_bad_values_rejected_even_in_last_week(name, bad):
    table = events()
    if isinstance(bad, float):
        table[name] = table[name].astype("float64")
    table.loc[table.index[-1], name] = bad
    with pytest.raises(ValueError, match="01§"):
        yambda.summarize(
            pa.Table.from_pandas(table, preserve_index=False),
            early_items=items(), interval=True, repertoire=True, first_round=True,
        )


def test_extra_source_field_rejected_before_weekly_conversion():
    data = events()
    data["extra"] = 2
    with pytest.raises(ValueError, match="混入"):
        yambda.summarize(
            pa.Table.from_pandas(data, preserve_index=False),
            early_items=items(), interval=True, repertoire=True, first_round=True,
        )


def test_worker_failure_cannot_publish_weekly_file(tmp_path, monkeypatch):
    raw, weekly_path = tmp_path / "raw.parquet", tmp_path / "week.parquet"
    table = events()
    table.loc[table.index[-1], "played_ratio_pct"] = -1
    table.to_parquet(raw, index=False)
    monkeypatch.setattr(taste.FrozenItems, "load", lambda folder: items())
    with pytest.raises(ValueError, match="收听字段"):
        yambda.aggregate(raw, weekly_path, 228, workers=3, first_round=True, repertoire=True,
                         interval=True, early_items=tmp_path)
    assert not weekly_path.exists()


@pytest.mark.parametrize("key", ["fit_sha256", "evidence_sha256"])
def test_readonly_input_changed_before_use(tmp_path, monkeypatch, key):
    """这里仅替代发布身份与文件系统权限，以验证在接触事件前拒绝错误的来源。"""
    from panel_io import integrity

    base = tmp_path.resolve()
    frozen = base / "early"
    frozen.mkdir()
    proof = base / "evidence.json"
    source.save(frozen / "fit.json", {"name": "item_context"})
    source.save(proof, evidence())
    monkeypatch.setattr(source, "_authority", lambda trust: {})
    monkeypatch.setattr(source, "_paths", lambda *args: None)
    digests = dict(fit_sha256=integrity.sha256_file(frozen / "fit.json"),
                   evidence_sha256=integrity.sha256_file(proof))
    digests[key] = "a" * 64
    with pytest.raises(MetaError, match="受控交付"):
        source.prepare(
            trust=base / "trust", events=base / "never-open", items=frozen, evidence=proof,
            events_sha256="b" * 64, weights_sha256="c" * 64, **digests,
            output=base / "export", truth=base / "panels", vault=base / "held", scratch=base / "work",
        )
    assert not (base / "work").exists()


@pytest.mark.parametrize("version", ["1.1", "1.2", "1.3", "1.4", "1.5", "1.6", ""])
def test_preparation_and_execution_target_same_release(tmp_path, version):
    """00§5：外网包只接收 1.5，保留数据构建依据。"""
    from types import SimpleNamespace as NS
    lock = tmp_path / "lock"
    lock.write_text("")
    report = NS(status="verified", env=NS(profile="external"), contract=NS(version=version),
                protected=NS(version="3"))
    if version != "1.5":
        with pytest.raises(MetaError, match=r"1\.5"):
            source._check_release(report, lock)
    else:
        source._check_release(report, lock)
        lock.write_text("# scope: acceptance-only\n")
        with pytest.raises(MetaError):
            source._check_release(report, lock)


@pytest.mark.parametrize("attack", [None, "清单", "覆盖", "多窗", "错库", "投影"])
def test_adapter_to_freeze(tmp_path, weekly, attack):
    """01§4、§10：按真实准备端布局直接冻结，不让宿主拼接标签和投影。"""
    from launcher import freeze
    from rsi import schema
    base = tmp_path.resolve()
    export, truth, vault = [base / k for k in ("export", "truth", "vault")]
    inputs = dict(export=str(export), truth=str(truth), vault=str(vault))
    views = export / "views"
    summary = evidence()
    catalog = source._project(weekly, views, truth, vault, "1"*64, summary)
    names = list(source.ANCHORS)
    if attack == "清单":
        catalog["views"][0]["view_sha256"] = "0"*64
    if attack == "覆盖":
        summary["data_version"] = "other"
    if attack == "多窗":
        (views / "A04").mkdir()
    if attack == "错库":
        inputs["vault"] = str(truth)
    if attack == "投影":
        (views / "J2/labels.parquet").touch()
    source.save(export / "catalog.json", catalog)
    source.save(export / "coverage.json", summary)
    config = dict(code=Path(__file__).resolve().parents[1], round_id="input-check", max_card_hours=8)
    root = base / "snapshot"
    if attack:
        with pytest.raises(ValueError):
            freeze.freeze(inputs, root, names, config)
        assert not root.exists()
        return
    result = freeze.freeze(inputs, root, names, config)
    assert result == freeze.freeze(inputs, root, names, config)
    assert schema.read(root / "catalog.json") == catalog
    assert result["study_sha256"] == study.build(**config, evidence=summary, catalog=catalog, views=views)["study_sha256"]
    assert schema.read(root / "views/J1/meta.json")["contract_version"] == "1.1"
    assert not (root / "views/J1/labels.parquet").exists()
