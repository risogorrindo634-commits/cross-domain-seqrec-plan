"""VK 的周界、观看时长、金丝雀、时间截止与跨锚点簇验收。"""

import json

import pytest
import numpy as np
import pandas as pd

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq
from adapters.vk import aggregate, cohort, FLAGS, durations, centers, summarize
from adapters.panels import build, mask_monthly
from adapters.layout import VK, LAYOUTS, check_clusters
from panel_io.meta import PanelMeta
from panel_io.views import verify_view
from panel_io.validate import validate_panel
from gbdt.yambda import read_matrix
from rsi.artifact_check import check_schedule
from rsi.schema import file_hash


def test_uint8_and_boundary(tmp_path):
    file = tmp_path / "part.parquet"
    pq.write_table(
        pa.table(
            dict(
                uid=[1, 1, 1, 1],
                duration=np.array([180, 180, 180, 180], "uint8"),
                seconds=np.array([89, 90, 128, 255], "uint8"),
                **{k: [False] * 4 for k in FLAGS},
            )
        ),
        file,
    )
    row = summarize(file, 11, np.array([8, 25, 60, 150])).iloc[0]
    assert row.qualified == 3 and row.last_cluster == 1
    assert row.completion == pytest.approx((89 + 90 + 128 + 180) / 720)


def test_future_clusters_and_bad_metadata(tmp_path):
    bad = tmp_path / "bad.parquet"
    for ds in ([0, 2], [1, 2]):
        pq.write_table(pa.table(dict(item_id=[1, 1], duration=ds)), bad)
        with pytest.raises(ValueError):
            durations(bad)
    with pytest.raises(ValueError, match="拟合"):
        centers({i: np.ones(256) for i in range(13)})
    with pytest.raises(ValueError, match="缺少"):
        aggregate(tmp_path, bad, tmp_path / "new", 1)


def test_future_month_cannot_change_features():
    a = np.ones((2, 26, 18))
    b = a.copy()
    b[:, 22:24, 0] = 99999
    assert np.array_equal(mask_monthly(a, 21), mask_monthly(b, 21))
    assert mask_monthly(a, 21).shape == (2, 12, 18)


@pytest.fixture(scope="module")
def vk_panel(tmp_path_factory):
    root = tmp_path_factory.mktemp("vk")
    raw = root / "input"
    items = root / "items.parquet"
    pq.write_table(
        pa.table(dict(item_id=[0, 1, 2, 3], duration=np.array([8, 25, 60, 150], "uint8"))), items
    )
    ids = np.arange(1600, dtype="uint32")
    ids = ids[cohort(ids)][:120]
    for week in range(26):
        dest = raw / ("train" if week < 25 else "validation")
        dest.mkdir(exist_ok=True, parents=True)
        # 将三组不同用户分别在锚点后暂停观看。
        users = np.repeat(
            [
                u
                for i, u in enumerate(ids)
                if not any(i % 4 == j and e < week <= e + 4 for j, e in enumerate(VK.ends))
            ],
            8,
        )
        n = len(users)
        pq.write_table(
            pa.table(
                dict(
                    user_id=users,
                    item_id=np.arange(n) % 4,
                    timespent=np.full(n, 150, dtype="uint8"),
                    **{k: np.zeros(n, bool) for k in FLAGS},
                )
            ),
            dest / f"week_{week:02}.parquet",
        )
    out = root / "weeks"
    aggregate(raw, items, out, 2)
    build(out / "weekly.parquet", root / "panels", "vk", out / "clusters.json")
    return root / "panels"


def test_shapes_and_frozen_clusters(vk_panel):
    paths = [vk_panel / "train/B01", vk_panel / "train/B02", vk_panel / "inference/B03"]
    check_clusters(paths)
    assert not (paths[-1] / "labels.parquet").exists()
    for path, anchor in zip(paths, VK.anchors):
        ids, _, x, y = read_matrix(path, anchor)
        assert x.shape == (len(ids), 12 * 73 + 4)
        assert (y is None) == (anchor == "B03")
    with pytest.raises(ValueError):
        read_matrix(paths[1], "A02")


def test_canary_and_cluster_drift(vk_panel, tmp_path, monkeypatch):
    from panel_io.tables import ParquetSource

    def no_dense(source):
        pytest.fail("03 §4.1：VK 校验不得拼接全部分片")

    monkeypatch.setattr(ParquetSource, "features", no_dense)
    import shutil

    path = tmp_path / "B03"
    shutil.copytree(vk_panel / "full/B03", path)
    assert not validate_panel(path)
    file = path / "meta.json"
    meta = json.loads(file.read_text())
    meta["fitted"][0]["sha256"] = "0" * 64
    file.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="改变"):
        check_clusters([vk_panel / "train/B02", path])
    part = next((path / "features").glob("*.parquet"))
    frame = pd.read_parquet(part)
    frame["c_072"] = np.float32(999)
    frame.to_parquet(part, index=False)
    assert any(v.rule_id == "backfilled_declared" for v in validate_panel(path))


def test_canary_survives_dataset_rename(vk_panel, tmp_path):
    import shutil

    path = tmp_path / "B01"
    shutil.copytree(vk_panel / "full/B01", path)
    file = path / "meta.json"
    meta = json.loads(file.read_text())
    meta["dataset"] = "renamed"
    file.write_text(json.dumps(meta))
    assert not validate_panel(path)
    meta["backfilled"] = []
    file.write_text(json.dumps(meta))
    assert any(v.rule_id == "backfilled_declared" for v in validate_panel(path))
    # 其他域即使也拟合了时长分簇，只凭产物名也不应要求删第 18 号列。
    for col in meta["columns"]:
        if col["group"] == "时长簇":
            col["group"] = "其他"
    file.write_text(json.dumps(meta))
    assert not validate_panel(path)


def test_guard_uses_vk_cutoffs():
    def guard(report, seed, scale):
        layout = LAYOUTS[scale]
        end = layout.ends[1]
        check_schedule(report, [dict(panel=layout.panel(2), feature_end=end, available_at=end + 4)], "drop_50", seed)

    panel = VK.panel(2)
    r = dict(
        seed=17,
        panels=[panel],
        task="drop_50",
        data_usage=[
            dict(panel=panel, use="norm_stats", reads="features", cutoff=16),
            dict(panel=panel, use="finetune", reads="labels:drop_50", split="train", cutoff=20),
        ],
    )
    guard(r, 17, "vk")
    with pytest.raises(ValueError):
        guard(r, 17, "500m")
    r["data_usage"][1]["cutoff"] = 23
    with pytest.raises(ValueError):
        guard(r, 17, "vk")


def test_holdout_does_not_fit_or_reuse_users(vk_panel, tmp_path, monkeypatch):
    from adapters import vk

    root = vk_panel.parent
    old = root / "weeks/clusters.json"
    with pytest.raises(ValueError, match="用户桶"):
        build(root / "weeks/weekly.parquet", tmp_path / "bad", "vk", old, holdout=True)
    # 只通过业务视图和簇登记核对人群隔离。不能接触复核标签。
    def cohort_ids(path):
        assert verify_view(path, VK.panel(3), "inference")
        ids = pd.concat([pd.read_parquet(p, columns=["user_id"]) for p in (path / "features").glob("*.parquet")])
        assert ids.user_id.str.fullmatch(r"u[0-9]{10}").all()
        return ids.user_id.str.slice(1).astype("uint32").unique()

    assert not cohort(cohort_ids(vk_panel / "inference/B03"), 1).any()
    pool = np.arange(3200, dtype="uint32")
    new = pool[cohort(pool, 1)][:120]
    assert not cohort(new).any()
    with pytest.raises(ValueError):
        cohort(pool, 4)
    assert not (cohort(pool, 2) & (cohort(pool) | cohort(pool, 1))).any()
    with pytest.raises(ValueError, match="复核视图"):
        build(root / "weeks/weekly.parquet", tmp_path / "bad2", "vk", old, neural=True)
    with pytest.raises(ValueError, match="必须复用"):
        aggregate(root / "input", root / "items.parquet", tmp_path / "bad3", 1, neural=True)
    before = pool[cohort(pool)][:120]
    mapping = dict(zip(before, new, strict=True))
    events = tmp_path / "inputs"
    for src in (root / "input").glob("*/*.parquet"):
        dst = events / src.relative_to(root / "input")
        dst.parent.mkdir(parents=True, exist_ok=True)
        data = pd.read_parquet(src)
        data["user_id"] = data.user_id.map(mapping)
        data.to_parquet(dst, index=False)

    def forbidden(*args):
        pytest.fail("01 §9：复核数据不能拟合簇")

    monkeypatch.setattr(vk, "centers", forbidden)
    monkeypatch.setattr(vk, "fit_user", forbidden)
    weeks = tmp_path / "weeks"
    aggregate(events, root / "items.parquet", weeks, 2, old)
    assert old.read_bytes() == (weeks / "clusters.json").read_bytes()
    out = tmp_path / "new"
    build(weeks / "weekly.parquet", out, "vk", weeks / "clusters.json", holdout=True)
    assert not (out / "train").exists()
    path = out / "inference/B03"
    check_clusters([vk_panel / "inference/B03", path])
    meta = PanelMeta.load(path)
    assert meta.feature_end == 21 and meta.tasks["drop_50"].available_at == 25
    assert meta.tasks["drop_50"].eval_users.n > 0
    assert meta.fitted[0].sha256 == file_hash(old) and meta.fitted[0].max_period == 11
    people = cohort_ids(path)
    assert len(people) and cohort(people, 1).all() and not set(people).intersection(before)


def test_activity_requires_known_count_columns(vk_panel):
    from dataclasses import replace

    pytest.importorskip("torch")
    from model.activity import check_activity
    from model.errors import ModelError
    from panel_io.meta import PanelMeta

    meta = PanelMeta.load(vk_panel / "train/B02")
    check_activity(meta, "drop_50", "multi")
    with pytest.raises(ModelError):
        check_activity(meta, "other", "multi")
    with pytest.raises(ModelError):
        check_activity(replace(meta, dataset="unknown"), "drop_50", "qualified")
    with pytest.raises(ModelError):
        check_activity(replace(meta, columns=meta.columns[1:]), "drop_50", "multi")


def test_training_expansion_keeps_only_train_and_b01(vk_panel, tmp_path):
    root = vk_panel.parent / "weeks"
    old = root / "clusters.json"
    raw = pd.read_parquet(root / "weekly.parquet")
    pool = np.arange(4800, dtype="uint32")
    extras = []
    for bucket in (1, 2):
        table = tmp_path / f"bucket{bucket}.parquet"
        mapping = dict(zip(raw.uid.unique(), pool[cohort(pool, bucket)][:raw.uid.nunique()], strict=True))
        raw.assign(uid=raw.uid.map(mapping)).to_parquet(table, index=False)
        extras.append((table, old))
    out = tmp_path / "expanded"
    build(root / "weekly.parquet", out, "vk", old, extra=extras)
    assert [p.name for p in (out / "full").iterdir()] == ["B01"]
    labels = pd.read_parquet(out / "full/B01/labels.parquet")
    held = labels.loc[labels.split == "test", "user_id"].str.slice(1).astype(int).to_numpy()
    assert len(held) and cohort(held).all()
    training = pd.read_parquet(out / "train/B01/labels.parquet")
    assert set(training.split) == {"train"}
    nums = training.user_id.str.slice(1).astype(int).to_numpy()
    assert all(cohort(nums, b).any() for b in (0, 1, 2))
    with pytest.raises(ValueError, match="混桶"):
        build(root / "weekly.parquet", tmp_path / "bad", "vk", old, extra=extras[::-1])
    with pytest.raises(ValueError, match="训练开发"):
        build(root / "weekly.parquet", tmp_path / "held", "vk", old, extra=extras, holdout=True)


def test_confirm_separates_new_users_from_training(vk_panel, tmp_path):
    root = vk_panel.parent
    clusters = root / "weeks/clusters.json"
    ids = np.arange(4800, dtype="uint32")
    held = ids[cohort(ids, 3)][:120]
    assert not any(cohort(held, b).any() for b in range(3))
    mapping = dict(zip(ids[cohort(ids)][:120], held, strict=True))
    events = tmp_path / "confirm"
    for src in (root / "input").glob("*/*.parquet"):
        dst = events / src.relative_to(root / "input")
        dst.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.read_parquet(src)
        frame.assign(user_id=frame.user_id.map(mapping)).to_parquet(dst, index=False)
    weeks = tmp_path / "weeks"
    with pytest.raises(ValueError, match="冻结簇"):
        aggregate(events, root / "items.parquet", weeks, 1, confirm=True)
    aggregate(events, root / "items.parquet", weeks, 2, clusters, confirm=True)
    out = tmp_path / "confirm-panels"
    with pytest.raises(ValueError, match="复核视图"):
        build(weeks / "weekly.parquet", out, "vk", clusters, confirm=True)
    build(weeks / "weekly.parquet", out, "vk", clusters, holdout=True, confirm=True)
    assert not (out / "train").exists()
    assert {d.name for d in (out / "full").iterdir()} == {"B03"}
    infer = out / "inference/B03"
    assert not (infer / "labels.parquet").exists()
    users, _, _, labels = read_matrix(infer, "B03")
    assert len(users) and labels is None
    with pytest.raises(ValueError, match="用户桶"):
        build(root / "weeks/weekly.parquet", tmp_path / "mixed", "vk", clusters, holdout=True, confirm=True)
    weekly = pd.read_parquet(weeks / "weekly.parquet")
    partial = tmp_path / "partial.parquet"
    weekly.loc[weekly.week != 25].to_parquet(partial)
    with pytest.raises(ValueError, match="不完整"):
        build(partial, tmp_path / "missing", "vk", clusters, holdout=True, confirm=True)


@pytest.mark.parametrize(
    "keys,seconds",
    [
        ([], []),
        ([0], [None]),
        ([-1], [30]),
        ([0.5], [30]),
        ([0], [0]),
        ([1], [-1]),
        ([2], [3.5]),
        ([0], np.array([2**63], dtype="uint64")),
    ],
)
def test_duration_domain(tmp_path, keys, seconds):
    items = tmp_path / "items.parquet"
    pq.write_table(pa.table(dict(item_id=keys, duration=seconds)), items)
    with pytest.raises(ValueError, match="01 §6"):
        durations(items)


def test_no_duration_wrap_or_histogram_truncation(tmp_path):
    from adapters.vk import fit_user, sample

    uid = next(i for i in range(2000) if cohort(np.array([i]))[0] and fit_user(i))
    lengths = [8, 25, 60, 256, 300, 301]
    items = tmp_path / "items.parquet"
    pq.write_table(pa.table(dict(item_id=np.arange(6), duration=np.array(lengths, "uint16"))), items)
    lut = durations(items)
    assert lut.tolist() == lengths
    events = tmp_path / "events.parquet"
    data = dict(
        user_id=[uid] * 6,
        item_id=np.arange(6),
        timespent=np.array([4, 13, 29, 127, 150, 150], "uint8"),
        **{k: [False] * 6 for k in FLAGS},
    )
    pq.write_table(pa.table(data), events)
    hist = sample(events, 0, lut, tmp_path)
    assert hist == dict.fromkeys(lengths, 1)
    assert not sample(events, 12, lut, tmp_path)
    c = centers(dict.fromkeys(range(12), hist))
    assert c == pytest.approx([8, 25, 60, (256 + 300 + 301) / 3])
    row = summarize(tmp_path / "part-00.parquet", 0, c).iloc[0]
    assert row.qualified == 3 and row.duration == pytest.approx(np.mean(lengths))
    for key in (-1, 6, 1.25):
        data["item_id"] = [key] * 6
        pq.write_table(pa.table(data), events)
        with pytest.raises(ValueError, match="未匹配"):
            sample(events, 1, lut, tmp_path)
    data.update(item_id=[1] * 6, timespent=[-1] * 6)
    pq.write_table(pa.table(data), events)
    with pytest.raises(ValueError, match="观看秒数"):
        sample(events, 1, lut, tmp_path)


def test_cluster_histogram_with_gaps_and_legacy_counts():
    dense = np.zeros(256, dtype=np.int64)
    dense[[8, 25, 60, 150]] = 1
    hist = dict.fromkeys(range(12), dense)
    hist[0] = {8: 1, 25: 1, 60: 1, 300: 2}
    assert centers(hist) == pytest.approx([8, 25, 60, (11 * 150 + 600) / 13])
    with pytest.raises(ValueError, match="空簇"):
        centers(dict.fromkeys(range(12), {}))
