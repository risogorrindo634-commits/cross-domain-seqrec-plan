"""Yambda 观测窗口、用户分片、视图隔离及秩融合的反例。"""

import json

import numpy as np
import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq

from adapters.panels import WIDTH, features, target, users_per_part, split_of, build
from adapters.yambda import WEEK, WEEKS, aggregate, summarize
from gbdt.fusion import fuse
from gbdt.yambda import read_matrix
from panel_io.views import verify_view, manifest


def events(uid, ts, kind="listen", ratio=50):
    return dict(
        uid=uid,
        timestamp=ts,
        event_type=kind,
        played_ratio_pct=ratio,
        track_length_seconds=100,
        is_organic=True,
        item_id=4,
    )


def test_boundaries_and_repeated_tracks():
    a = pa.Table.from_pylist(
        [
            events(1, 0, ratio=49),
            events(1, WEEK - 1),
            events(1, WEEK),
            events(1, WEEK, "like"),
            events(2, WEEK),
        ]
    )
    one, two, three = summarize(a).to_pylist()
    assert (one["days"], one["tracks"], one["qualified"], one["listens"]) == (2, 1, 1, 2)
    assert one["seconds"] == 99
    assert (two["week"], two["likes"], two["qualified"], three["days"]) == (1, 1, 1, 1)


@pytest.mark.parametrize("event", [events(2, -1), events(1, 5), events(2, 5, "skip")])
def test_malformed_event(event):
    with pytest.raises(ValueError):
        summarize(pa.Table.from_pylist([events(2, 4), event]))


def test_batch_boundaries_and_incomplete_weeks(tmp_path):
    src = tmp_path / "input.parquet"
    out = tmp_path / "weekly.parquet"
    rows = [events(i, j * WEEK) for i in range(1, 4) for j in range(WEEKS + 1)]
    pq.write_table(pa.Table.from_pylist(rows), src)
    aggregate(src, out, batch_size=3)
    assert pq.read_table(out).num_rows == 3 * WEEKS
    parts = list(users_per_part(out, limit=1))
    assert [len(part) for part in parts] == [WEEKS] * 3
    pq.write_table(pa.Table.from_pylist(rows[:3]), src)
    with pytest.raises(ValueError, match="整周"):
        aggregate(src, out)
    assert pq.read_table(out).num_rows == 3 * WEEKS


def test_label_observation_and_strict_inequality():
    q = np.zeros((4, 16))
    q[:, 11] = [19, 20, 20, 21]
    q[:, 15] = [0, 9, 10, 10]
    y = target(q, 11)
    assert pd.isna(y[0]) and list(y[1:]) == [1, 0, 1]
    with pytest.raises(ValueError, match="观察期"):
        target(q[:, :15], 11)


def test_no_backfill_or_future():
    data = np.ones((1, 12, WIDTH))
    data[:, 6, :] = 0
    x, present = features(data)
    assert not present[0, 6] and not x[0, 6].any()
    data[:, 7:] = 8000
    assert np.array_equal(features(data)[0][:, :7], x[:, :7])


def test_panel_rebuild_and_isolation(tmp_path):
    rows = [
        events(i, w * WEEK + j)
        for i in range(40)
        for w in range(WEEKS)
        for j in range(1 if i % 2 and w % 8 >= 4 else 6)
    ]
    rows.append(events(100, WEEK * 22))
    path = tmp_path / "weeks.parquet"
    pq.write_table(summarize(pa.Table.from_pylist(rows)), path)
    root = tmp_path / "p"
    build(path, root, "50m")
    with pytest.raises(ValueError, match="截止期"):
        read_matrix(root / "train/A02", "A02")
    build(path, tmp_path / "q", "50m")
    assert (root / "build.json").read_bytes() == (tmp_path / "q/build.json").read_bytes()
    counts = json.loads((root / "build.json").read_text())["anchors"]
    assert counts["A01"]["users"] == 40
    assert counts["A01"]["within_bridge_user_range"] is False
    train = root / "train/A02"
    pred = root / "inference/A03"
    assert verify_view(train, "yambda_50m/A02", "train")
    assert verify_view(pred, "yambda_50m/A03", "inference")
    assert not (pred / "labels.parquet").exists()
    assert "positive_rate" not in (pred / "meta.json").read_text()
    lab = pd.read_parquet(train / "labels.parquet")
    assert set(lab.split) == {"train"} and set(lab.user_id.map(split_of)) == {"train"}
    assert len(pd.read_parquet(root / "full/A01/labels.parquet")) == 40
    assert len(pd.read_parquet(root / "full/A03/labels.parquet")) == 41
    assert set(lab.user_id).isdisjoint(pd.read_parquet(pred / "eval_users/drop_50.parquet").user_id)
    with pytest.raises(ValueError):
        verify_view(root / "full/A03", "yambda_50m/A03", "train")
    with pytest.raises(ValueError):
        verify_view(pred, "yambda_50m/A03", "train")
    lab.to_parquet(pred / "labels.parquet")
    with pytest.raises(ValueError, match="回执"):
        verify_view(pred, "yambda_50m/A03", "inference")
    receipt = pred / "receipt.json"
    receipt.write_text(json.dumps(dict(json.loads(receipt.read_text()), files=manifest(pred))))
    with pytest.raises(ValueError, match="不得带标签"):
        verify_view(pred, "yambda_50m/A03", "inference")


@pytest.mark.parametrize("n, ok", [(99_999, False), (100_000, True), (5_000_000, True), (5_000_001, False)])
def test_bridge_user_range(n, ok):
    from adapters.panels import within_bridge_user_range

    assert within_bridge_user_range(n) is ok


def test_duplicate_user_week(tmp_path):
    path = tmp_path / "weeks.parquet"
    pq.write_table(pa.table({"uid": [1, 1], "week": [2, 2]}), path)
    with pytest.raises(ValueError, match="重现"):
        build(path, tmp_path / "p", "50m")


def test_rank_fusion():
    x = pd.Series([0.1, 0.1, 0.7], index=list("abc"))
    y = pd.Series([0.1, 0.2, 0.4], index=list("cba"))
    np.testing.assert_allclose(fuse(x, y), [4.5 / 6, 3.5 / 6, 4 / 6])
    for bad in [y.iloc[:2], y.rename(index={"b": "a"}), y * 100, y * np.nan]:
        with pytest.raises(ValueError):
            fuse(x, bad)


def test_baseline_checks_anchor_and_layout(tmp_path):
    rows = [
        events(i, w * WEEK + j)
        for i in range(40)
        for w in range(WEEKS)
        for j in range(1 if i % 2 and w % 8 >= 4 else 6)
    ]
    path = tmp_path / "weeks.parquet"
    pq.write_table(summarize(pa.Table.from_pylist(rows)), path)
    root = tmp_path / "p"
    build(path, root, "500m")
    train = root / "train/A02"
    with pytest.raises(ValueError, match="截止期"):
        read_matrix(train, "A01")
    users, activity, x, y = read_matrix(train, "A02")
    assert len(users) == len(y) and x.shape == (len(users), 12 * (4 * WIDTH + 1) + 4)
    assert np.allclose(activity[:, 0], 24)
    ids, _, _, y = read_matrix(root / "inference/A03", "A03")
    assert y is None and set(users).isdisjoint(ids)
    fragment = next((train / "features").glob("*.parquet"))
    bad = pd.read_parquet(fragment).iloc[::-1]
    fragment.unlink()
    bad.to_parquet(fragment, index=False)
    receipt = train / "receipt.json"
    receipt.write_text(json.dumps(dict(json.loads(receipt.read_text()), files=manifest(train))))
    with pytest.raises(ValueError, match="连续"):
        read_matrix(train, "A02")


def test_session_boundaries_and_feedback():
    rows = [events(1, 0), events(1, 1799), events(1, 2000, "like"),
            events(1, 3599, ratio=20), events(1, WEEK - 1), events(1, WEEK),
            events(2, WEEK, "like")]
    a, b, c = summarize(pa.Table.from_pylist(rows), detail=True).to_pylist()
    assert (a["plays_0"], a["complete_0"], a["time_0"], a["plays_6"]) == (3, 2, 120, 1)
    assert (a["sessions"], a["singletons"], a["longest_plays"], a["last_plays"]) == (3, 2, 2, 1)
    assert (a["longest_span"], a["last_span"], a["last_gap"]) == (1799, 0, WEEK - 3600)
    assert b["sessions"] == 1 and b["max_gap"] == 0
    assert c["sessions"] == c["plays_0"] == 0


def test_intraweek_cutoff_and_schema(tmp_path):
    from dataclasses import replace
    from model.activity import check_activity
    from model.errors import ModelError
    from panel_io.meta import PanelMeta

    path = tmp_path / "events.parquet"
    rows = [events(i, w * WEEK + j) for i in range(40) for w in range(WEEKS)
            for j in range(1 if i % 2 and w % 8 >= 4 else (30 if w == 20 else 6))]
    frame = summarize(pa.Table.from_pylist(rows), detail=True).to_pandas()
    frame.to_parquet(path)
    for level, width in (("daily", 77), ("session", 85)):
        build(path, tmp_path / level, "500m", detail=level)
        anchor = tmp_path / level / "full/A02"
        meta = PanelMeta.load(anchor)
        x = pd.read_parquet(anchor / "features")
        assert len(meta.columns) == width
        assert np.allclose(x.c_056, x.c_001) and x.c_056.max() < 2
        assert (x.c_057 == 0).all()
    check_activity(meta, "drop_50", "qualified", True)
    for bad in (replace(meta, dataset="vk_ur01_eighth"), replace(meta, columns=meta.columns[:-1]),
                replace(meta, columns=meta.columns[:56] + meta.columns[56:][::-1])):
        with pytest.raises(ModelError, match="日序列"):
            check_activity(bad, "drop_50", "qualified", True)
    with pytest.raises(ValueError, match="周内细分"):
        build(path, tmp_path / "invalid", "vk", detail="session")
    frame.loc[0, "plays_0"] += 1
    frame.to_parquet(path)
    with pytest.raises(ValueError, match="周汇总"):
        build(path, tmp_path / "broken", "500m", detail="daily")


def test_listen_tail_order_and_missing_codes():
    from adapters.listens import checked_items
    from panel_io.listens import MODULI

    rows = [dict(events(1, i // 2), item_id=i) for i in range(14)]
    rows.extend([events(1, WEEK, "like"), events(2, WEEK)])
    frame = summarize(pa.Table.from_pylist(rows), listens=True).to_pandas()
    codes = checked_items(frame)
    assert list(codes[0, :12]) == list(range(2, 14))
    assert frame.gap_0[0] == 2 and frame.gap_1[0] == 1
    assert frame.age_0[0] == WEEK - 1 and frame.gap_11[2] == 0
    assert codes[1, 0] == codes[2, 10] == MODULI[0]
    assert codes[2, 11] == codes[2, 23] == 4
    frame.loc[2, f"track_{MODULI[0]}_11"] = MODULI[0]
    with pytest.raises(ValueError, match="占位"):
        checked_items(frame)
    rows[3]["item_id"] = MODULI[0] * MODULI[1]
    with pytest.raises(ValueError, match="联合编码"):
        summarize(pa.Table.from_pylist(rows), listens=True)


def test_listen_view_and_tree_categories(tmp_path):
    from dataclasses import replace
    from gbdt.yambda import categorical_indices
    from model.listens import check_listens
    from model.errors import ModelError
    from panel_io.meta import PanelMeta

    rows = [dict(events(i, w * WEEK + j), item_id=999 if w >= 20 else 7)
            for i in range(40) for w in range(WEEKS)
            for j in range(1 if i % 2 and w % 8 >= 4 else 6)]
    path = tmp_path / "weeks.parquet"
    pq.write_table(summarize(pa.Table.from_pylist(rows), listens=True), path)
    root = tmp_path / "panel"
    build(path, root, "500m", detail="listens")
    anchor = root / "train/A02"
    meta = PanelMeta.load(anchor)
    check_listens(meta, "drop_50", "item")
    for bad in (replace(meta, dataset="unknown"), replace(meta, columns=meta.columns[:-1]),
                replace(meta, columns=meta.columns[:-1] + (replace(meta.columns[-1], n_values=9),))):
        with pytest.raises(ModelError, match="曲目"):
            check_listens(bad, "drop_50", "item")
    _, _, x, _ = read_matrix(anchor, "A02")
    cols = categorical_indices(meta)
    assert len(cols) == 288 and cols[0] == 146 and cols[-1] == x.shape[1] - 5
    assert (x[:, cols[11::24]] == 7).all()


def test_ssl_context_boundaries_and_cutoff(tmp_path):
    from adapters.item_ssl import BINS, contexts, histories, fit

    rows = [events(1, 0), events(1, 1, "like"), events(1, 2), events(1, 20 * WEEK), events(2, 1)]
    path = tmp_path / "events.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    x = np.concatenate(list(histories(path, 19, batch_size=1)))
    assert x[:, 0].tolist() == [1, 1, 2]
    prev, following = contexts(x)
    assert prev[0] == following[1] == prev[2] == following[2] == BINS
    assert prev[1] == following[0] < BINS
    with pytest.raises(ValueError, match="截止期"):
        fit(path, tmp_path / "late", 27)
    with pytest.raises(ValueError, match="历史周"):
        fit(path, tmp_path / "missing", 11)


def test_full_context_freeze_and_unknown(tmp_path):
    from dataclasses import replace
    from adapters.item_ssl import fit
    from adapters.context_panel import build as extend, load_context
    from panel_io.meta import PanelMeta
    from model.loop import meta_fingerprint

    rows = [dict(events(i, w * WEEK + j), item_id=j + (999 if w >= 20 else 0))
            for i in range(40) for w in range(WEEKS)
            for j in range(1 if i % 2 and w % 8 >= 4 else 6)]
    path = tmp_path / "events.parquet"
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path)
    weekly = tmp_path / "weekly.parquet"
    pq.write_table(summarize(table, detail=True), weekly)
    early, frozen = tmp_path / "early", tmp_path / "fit"
    fit(path, early, 11)
    fit(path, frozen, 19)
    assert 999 not in load_context(frozen, 19)[0]
    with pytest.raises(ValueError, match="摘要"):
        load_context(frozen, 11)
    source, output = tmp_path / "s", tmp_path / "t"
    build(weekly, source, "500m", detail="session")
    extend(path, source, early, frozen, output)
    train = PanelMeta.load(output / "train/A02")
    pred = PanelMeta.load(output / "inference/A03")
    assert meta_fingerprint(train) == meta_fingerprint(pred)
    x = pd.read_parquet(output / "inference/A03/features")
    assert not x.loc[x.period >= 4, "c_085":].to_numpy().any()
    assert x.loc[x.period < 4, "c_085":].to_numpy().any()
    with pytest.raises(ValueError, match="截止期"):
        meta_fingerprint(replace(pred, fitted=(replace(pred.fitted[0], max_period=27),)))
    with pytest.raises(ValueError, match="逐日行为"):
        meta_fingerprint(replace(pred, columns=pred.columns[:56] + pred.columns[56:77][::-1] + pred.columns[77:]))
    swapped = replace(pred, fitted=(replace(pred.fitted[0], sha256="b"*64),))
    assert meta_fingerprint(swapped) != meta_fingerprint(train)
    (frozen / "items.safetensors").write_bytes(b"broken")
    with pytest.raises(ValueError, match="摘要"):
        load_context(frozen, 19)


def test_sessions_repeats_streaks_and_order():
    from adapters.session import FIELDS
    rows = [dict(events(1, t, ratio=r), item_id=k) for t, r, k in
            [(0, 10, 2), (1, 0, 2), (2, 90, 3), (1802, 10, 3), (1802, 0, 4),
             (WEEK, 95, 4)]]
    rows += [events(2, WEEK), events(3, WEEK, "like")]
    x = summarize(pa.Table.from_pylist(rows), sessions=True).to_pandas()[list(FIELDS)].to_numpy()
    assert x[0, 0] == pytest.approx(2/5)
    assert x[0, 8] == pytest.approx(4/5)
    assert x[0, 12] == 2 and x[0, 15] == 0.5
    assert x[1, 1] == 1 and x[2, 1] == 0 and not x[3].any()
    slots = x[0, 16:].reshape(3, 8, 5)
    assert not slots[0].any()
    assert slots[1, -3:, 1].tolist() == [10, 0, 90]
    assert slots[2, -2:, 0].tolist() == [1, 1]


def test_session_tail_and_lag_mask():
    from adapters.session import FIELDS, mask_lags
    rows = [events(1, s*3000+i, ratio=10*s+i) for s in range(4) for i in range(10)]
    x = summarize(pa.Table.from_pylist(rows), sessions=True).to_pandas()[list(FIELDS)].to_numpy()
    assert x[0, 16:].reshape(3,8,5)[:,0,1].tolist() == [12,22,32]
    lags = np.ones((2,12,8))
    mask_lags(lags)
    for k in range(4):
        assert not lags[:,:k,k].any() and lags[:,k:,k].all()


def test_session_panel_and_audit(tmp_path):
    from dataclasses import replace
    from gbdt.session_audit import read, sensitivity
    from ledger.usage import UsageLedger
    from panel_io.session import check_session

    rows = [events(i, w*WEEK+j, ratio=99 if w>=20 else 50)
            for i in range(40) for w in range(WEEKS)
            for j in range(1 if i % 2 and w % 8 >= 4 else 6)]
    path = tmp_path/"weeks.parquet"
    pq.write_table(summarize(pa.Table.from_pylist(rows), sessions=True), path)
    base = tmp_path/"session"
    build(path, base, "500m", detail="behavior")
    ledger = UsageLedger()
    meta, ids, features, y = read(ledger,base/"train/A02","A02",19)
    assert all(split_of(i)=="train" for i in ids)
    assert not features[:,0,87].any() and (features[:,1,87]>0).all()
    assert not features[:,:,95].any()
    assert ledger.to_json()[0]["cutoff"]==23
    with pytest.raises(ValueError,match="会话"):
        check_session(replace(meta,columns=meta.columns[:-1]), "drop_50","ordered")
    with pytest.raises(ValueError,match="训练视图"):
        read(UsageLedger(),base/"inference/A03","A02",19)
    h=np.array([20,20])
    future=np.array([9,10])
    assert sensitivity(h,future,np.array([1,0]))=={"45":0.0,"50":0.5,"55":1.0}
    with pytest.raises(ValueError,match="原始标签"):
        sensitivity(h,future,np.array([1,1]))


def test_joint_panels_and_matching_tree_users(tmp_path):
    from adapters.layout import JOINT_ANCHORS
    from gbdt.joint import matrices
    from gbdt.yambda import val_mask
    from panel_io.meta import PanelMeta
    from panel_io.tables import canonical_user_digest

    # 每个锚点安排一批用户恰好停止收听，保证主辅任务在两种切分里都有正负例。
    rows = []
    for uid in range(360):
        stop = (12, 14, 16, 18, 20, 28, 32)[uid % 7]
        for w in range(min(WEEKS, stop)):
            rows.extend(events(uid, w * WEEK + j) for j in range(6))
    path = tmp_path / "events.parquet"
    frame = summarize(pa.Table.from_pylist(rows), detail=True).to_pandas()
    frame.to_parquet(path)
    root = tmp_path / "panels"
    build(path, root, "500m", detail="session", joint=True)
    inference = root / "inference" / "A03"
    assert not (inference / "labels.parquet").exists()
    assert list(PanelMeta.load(inference).tasks) == ["drop_50"]
    assert not (root / "train" / "A03").exists()
    expected, seen = [], set()
    for name, e in list(JOINT_ANCHORS.items())[:-1]:
        anchor = root / "train" / name
        tasks = PanelMeta.load(anchor).tasks
        assert [v.available_at for v in tasks.values()] == [e + 4, e + 1, e + 4, e + 4]
        lab = pd.read_parquet(anchor / "labels.parquet")
        assert lab.split.eq("train").all()
        ids = lab.user_id[lab.drop_50.notna()]
        fit = ids[~val_mask(ids)]
        expected.append(canonical_user_digest(fit))
        seen.update(fit)
    x, y, _, _, ids, z, parts, unique = matrices(root / "train", inference, True)
    assert len(x) == len(y) == sum(p["n_train"] for p in parts)
    assert len(ids) == len(z) and set(ids).isdisjoint(seen) and unique == len(seen)
    assert [p["sha256"] for p in parts] == expected
    assert len(matrices(root / "train", inference, False)[-2]) == 1
    # 真实扩量和小样本走相同周表。对照映射文件与原内存矩阵的每一行及每个列位置。
    large = tmp_path / "scale"
    build(path, large, "5b", detail="session", joint=True)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    disk = matrices(large / "train", large / "inference" / "A03", True, scratch=scratch)
    assert isinstance(disk[0], np.memmap)
    for actual, expected_matrix in zip(disk[:6], matrices(root / "train", inference, True)[:6]):
        np.testing.assert_equal(np.asarray(actual), np.asarray(expected_matrix))
    with pytest.raises(ValueError, match="截止期"):
        matrices(large / "train", inference, True)
    with pytest.raises(ValueError, match="截止期"):
        read_matrix(root / "train" / "R13", "R15")
    frame.loc[frame.week != 16].to_parquet(path)
    with pytest.raises(ValueError, match="周表不完整"):
        build(path, tmp_path / "bad", "500m", detail="session", joint=True)


def test_all_chunks_reach_summary(tmp_path, monkeypatch):
    from adapters import yambda

    rows = [events(i, j * WEEK + k) for i in range(3) for j in range(WEEKS) for k in range(2)]
    table = pa.Table.from_pylist(rows)
    src, out = tmp_path / "events.parquet", tmp_path / "weekly.parquet"
    pq.write_table(table, src, row_group_size=7)
    chunks = []

    def capture(batch, **kwargs):
        # 小样本也强制覆盖同一用户横跨许多块的路径，不需要构造超大字符串。
        chunks.append(batch.column("uid").num_chunks)
        return summarize(batch, **kwargs)

    monkeypatch.setattr(yambda, "summarize", capture)
    aggregate(src, out, batch_size=5)
    assert max(chunks) > 2
    assert pq.read_table(out).equals(summarize(table))


def test_long_user_is_concatenated_once(tmp_path, monkeypatch):
    """01 §3：一个人跨数百批时仅在用户结束时拼表，空批不能切断历史。"""
    rows = [events(1, i) for i in range(512)]
    rows += [events(1, i * WEEK) for i in range(1, WEEKS + 1)]
    rows += [events(2, 0), events(3, 1)]
    table = pa.Table.from_pylist(rows)
    src, out = tmp_path / "input.parquet", tmp_path / "weekly.parquet"
    pq.write_table(table, src)
    concat = pa.concat_tables
    sizes = []

    def capture(parts):
        sizes.append(sum(p.num_rows for p in parts))
        return concat(parts)

    monkeypatch.setattr(pa, "concat_tables", capture)
    aggregate(src, out, batch_size=1)
    assert sizes == [512 + WEEKS - 1, 1, 1]
    assert pq.read_table(out).equals(summarize(table.filter(
        pa.compute.less(table["timestamp"], WEEKS * WEEK)
    )))


def test_regressing_user_across_batches(tmp_path):
    src = tmp_path / "input.parquet"
    pq.write_table(pa.Table.from_pylist([events(2, 0), events(1, 1)]), src)
    with pytest.raises(ValueError, match="跨批用户乱序"):
        aggregate(src, tmp_path / "weekly.parquet", batch_size=1)
