"""07§3.5、§5：只读展示。用最小内存样例验证记录范围、负例和重建一致性。"""
import copy
import json
from pathlib import Path

import pytest

from tools import research_pages as pages


def _step(arm, seed, role="train"):
    return dict(arm=arm, seed=seed, role=role, backend="npu" if arm in pages.NETWORKS else "cpu",
                exit_code=0, wall_seconds=12, card_hours=0)


def _example():
    rows = [_step(arm, seed) for seed in pages.SEEDS for arm in sorted(pages.TREES)]
    state = dict(date="2026-01-01T12:00:00+00:00", comparisons=0, queries=0, finish=False,
                 stop=False, verified=False, done=24, cost=0, steps=rows, pending=None, evidence=[])
    return state


def _final():
    state = _example()
    rows = state["steps"]
    rows.extend(_step(arm, seed) for seed in pages.SEEDS for arm in sorted(pages.NETWORKS))
    selected = rows[0]["arm"]
    rows.extend(_step(r["arm"], r["seed"], "predict") for r in list(rows)
                if r["arm"] in pages.NETWORKS | {selected} for _ in range(2))
    evidence = [dict(week=w, factor=f, candidate="joint_E", reference="joint_J" if f == "moe" else selected,
                     mean_d_auc=-0.01, mean_d_ap=0.0, verdict="未通过", direction="更低", n_pairs=3)
                for w in (23, 27) for f in sorted(pages.FACTORS)]
    state.update(comparisons=6, queries=6, finish=True, verified=True, done=48, evidence=evidence)
    return state


def _pilot(verified=True):
    """07§5：仅在测试中生成演示行，网页构建不内置成绩。"""
    rows = []
    for arm in pages.PILOT_ARMS:
        for seed in pages.SEEDS:
            row = dict(arm=arm, seed=seed, state="queued")
            if verified:
                row.update(state="settled", card_hours=0.1, exit_code=0, expected_steps=3,
                           peak_bytes=512, parameters=42, val_ap=0.1, val_auc=0.6,
                           receipt=pages.digest(pages.encode([arm, seed])))
            rows.append(row)
    return dict(study=pages.PILOT_STUDY, date="2026-12-19T10:30:00Z", queries=0, predictions=0,
                verified=verified, stop=False, rows=rows)


def test_pilot_pending_and_failed():
    p = _pilot(False)
    for i in range(16):
        p["rows"][i].update(state="started" if i else "reserved")
    pages.validate_pilot(p)
    p["rows"][16].update(state="started")
    with pytest.raises(ValueError, match="在途"):
        pages.validate_pilot(p)
    p["rows"][16].update(state="failed", card_hours=0.2, exit_code=2)
    with pytest.raises(ValueError, match="结算"):
        pages.validate_pilot(p)
    p["stop"] = True
    pages.validate_pilot(p)
    p["rows"][0].update(val_auc=0.85)
    with pytest.raises(ValueError, match="字段"):
        pages.validate_pilot(p)


@pytest.mark.parametrize("bad", [
    lambda p: p.update(study=pages.REVIEWED),
    lambda p: p.update(host="不可公开"),
    lambda p: p.update(date="2026-02-30T02:40:35Z"),
    lambda p: p.update(date="2026-12-19T10:30:00.123Z"),
    lambda p: p.update(queries=1),
    lambda p: p.update(predictions=False),
    lambda p: p.update(stop=True),
    lambda p: p.update(verified=False),
    lambda p: p["rows"].pop(),
    lambda p: p["rows"].reverse(),
    lambda p: p["rows"][1].update(receipt=p["rows"][0]["receipt"]),
    lambda p: p["rows"][0].update(receipt="模拟地址"),
    lambda p: p["rows"][0].update(arm="pwm_unsupported"),
    lambda p: p["rows"][0].update(user_id=99),
    lambda p: p["rows"][0].update(seed=17.0),
    lambda p: p["rows"][0].update(state="started"),
    lambda p: p["rows"][0].update(state="pending"),
    lambda p: p["rows"][0].update(state="failed"),
    lambda p: p["rows"][0].update(exit_code=2),
    lambda p: p["rows"][0].update(card_hours=2.5),
    lambda p: p["rows"][0].update(card_hours=0),
    lambda p: p["rows"][0].update(val_auc=float("nan")),
    lambda p: p["rows"][0].update(val_ap=1.01),
    lambda p: p["rows"][0].update(peak_bytes=None),
    lambda p: p["rows"][0].update(parameters=23),
    lambda p: p["rows"][0].update(expected_steps=19),
])
def test_pilot_rejects_scope_change_and_unverified_metrics(bad):
    item = _pilot()
    bad(item)
    with pytest.raises(ValueError, match="07§"):
        pages.validate_pilot(item)


def test_pilot_progress_is_independent_of_cross_period(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1] / "doc" / "research"
    study, state, pilot = (tmp_path / n for n in ("study", "state", "pilot"))
    study.write_bytes(pages.encode({"edition": pages.EDITION}))
    monkeypatch.setattr(pages, "REVIEWED", pages.digest(study.read_bytes()))
    state.write_bytes(pages.encode(_final()))
    before = _pilot(False)
    pilot.write_bytes(pages.encode(before))
    a, b = tmp_path / "pending", tmp_path / "closed"
    build_id = pages.build(root, study, state, a, pilot=pilot)
    pilot.write_bytes(pages.encode(_pilot()))
    assert pages.build(root, study, state, b, pilot=pilot) == build_id
    assert pages.build(root, study, state, b, check=True, pilot=pilot) == build_id
    with pytest.raises(ValueError, match="过期"):
        pages.build(root, study, state, a, check=True, pilot=pilot)
    left, right = [json.loads((folder / "latest.json").read_bytes()) for folder in (a, b)]
    assert left.pop("pilot") == before and right.pop("pilot") == _pilot()
    assert left == right and left["formal"] == _final()
    pilot.write_bytes(pages.encode(dict(_pilot(), extra="未知字段")))
    with pytest.raises(ValueError, match="字段"):
        pages.build(root, study, state, tmp_path / "other", pilot=pilot)
    assert not (tmp_path / "other").exists()


def test_closed_and_partial():
    state = _example()
    state["pending"] = dict(arm="joint_E", backend="npu", role="train", seed=17)
    pages.validate(state)
    failed = _example()
    failed["steps"][-1]["exit_code"] = 137
    failed.update(done=23, stop=True)
    pages.validate(failed)
    finished = _final()
    before = copy.deepcopy(finished)
    pages.validate(finished)
    assert finished == before


@pytest.mark.parametrize("bad", [
    lambda p: p.update(address="不公开"),
    lambda p: p.update(date="未核对"),
    lambda p: p["steps"][1].update(extra="附加字段"),
    lambda p: p["steps"][0].update(arm="未知配置"),
    lambda p: p["steps"][0].update(seed=17.0),
    lambda p: p["steps"][0].update(exit_code=True),
    lambda p: p["steps"][0].update(card_hours=1),
    lambda p: p["steps"][0].update(wall_seconds=float("nan")),
    lambda p: p["steps"][0].update(arm=p["steps"][1]["arm"]),
    lambda p: p["steps"][0].update(exit_code=137),
    lambda p: p["steps"][-1].update(backend="cpu", arm=p["steps"][1]["arm"]),
    lambda p: p["steps"].pop(),
    lambda p: p.update(done=47),
    lambda p: p.update(cost=1),
    lambda p: p.update(verified=False),
    lambda p: p.update(finish=False),
    lambda p: p.update(stop=True),
    lambda p: p.update(queries=5),
    lambda p: p["evidence"].pop(),
    lambda p: p["evidence"][0].update(raw="不公开"),
    lambda p: p["evidence"][0].update(week=29),
    lambda p: p["evidence"][0].update(factor=p["evidence"][1]["factor"]),
    lambda p: p["evidence"][0].update(reference="joint_E"),
    lambda p: p["evidence"][0].update(mean_d_auc=None),
    lambda p: p["evidence"][0].update(verdict="自行判定"),
    lambda p: p["evidence"][0].update(n_pairs=2),
])
def test_reject_invalid_or_excess(bad):
    state = _final()
    bad(state)
    with pytest.raises(ValueError, match="07§"):
        pages.validate(state)


def test_pending_is_not_a_free_text_channel():
    state = _example()
    state["pending"] = dict(arm="joint_E", backend="npu", role="train", seed=17, note="多出的字段")
    with pytest.raises(ValueError, match="字段"):
        pages.validate(state)


def test_digest_and_staging(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1] / "doc" / "research"
    study = tmp_path / "study.json"
    study.write_bytes(pages.encode({"edition": pages.EDITION}))
    state = tmp_path / "status.json"
    state.write_bytes(pages.encode(_example()))
    a, b = tmp_path / "out1", tmp_path / "out2"
    with pytest.raises(ValueError, match="摘录未复核"):
        pages.build(source, study, state, a)
    assert not a.exists()
    # 真实摘录只在静态分支维护。仅本例替换摘要，确保测试样例不会覆盖真实记录。
    monkeypatch.setattr(pages, "REVIEWED", pages.digest(study.read_bytes()))
    assert pages.build(source, study, state, a) == pages.build(source, study, state, b)
    assert {p.name: p.read_bytes() for p in a.iterdir()} == {p.name: p.read_bytes() for p in b.iterdir()}
    assert {p.name for p in a.iterdir()} == {*pages.ASSETS, "latest.json", ".nojekyll", f"study-{pages.REVIEWED}.json"}
    manifest = json.loads((a / "latest.json").read_bytes())
    assert manifest["formal"] == _example()
    assert manifest["study"] == pages.REVIEWED
    html = (a / "index.html").read_text(encoding="utf-8")
    assert "__REV__" not in html and manifest["shell"] in html
    assert "__PWM__" not in html and "pwm-synthetic-v1" in html
    bad = tmp_path / "unexpected"
    bad.mkdir()
    for key in pages.ASSETS:
        (bad / key).write_bytes((source / key).read_bytes())
    (bad / "pwm-summary.json").write_bytes(pages.encode({"content": "</script>"}))
    with pytest.raises(ValueError, match="PWM"):
        pages.build(bad, study, state, tmp_path / "bad-out")
    assert not (tmp_path / "bad-out").exists()
    assert "connect-src 'self'" in html and "script-src 'self'" in html
    pages.build(source, study, state, a, check=True)
    (a / "latest.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="已过期"):
        pages.build(source, study, state, a, check=True)
    assert (a / "latest.json").read_bytes() == b"{}"
    (a / "extra").write_bytes(b"")
    with pytest.raises(ValueError, match="多余"):
        pages.build(source, study, state, a, check=True)
    with pytest.raises(ValueError, match="新的输出目录"):
        pages.build(source, study, state, a)
    study.write_bytes(study.read_bytes() + b" ")
    with pytest.raises(ValueError, match="摘录未复核"):
        pages.build(source, study, state, tmp_path / "out3")


def test_json_rejects_duplicate_keys_and_links(tmp_path):
    with pytest.raises(ValueError, match="重复"):
        json.loads('{"steps": [], "steps": [1]}', object_pairs_hook=pages._unique)
    x = tmp_path / "original"
    x.write_bytes(b"{}")
    link = tmp_path / "link"
    link.symlink_to(x)
    with pytest.raises(ValueError, match="普通小文件"):
        pages.read(link)


def test_pwm_embedding_is_independent_and_pinned():
    source = Path(__file__).resolve().parents[1] / "doc" / "research"
    pwm = json.loads(pages.read(source / "pwm-summary.json"))
    assert pages.digest(pages.encode(pwm)) == pages.PWM_REVIEWED
    assert not pwm["training_authorized"] and not pwm["registrable"] and not pwm["promoted"]
    first, second = pwm["cards"]
    assert second["parent"] == [first["card"]]
    assert first["factor"] == "pwm_bundle" and second["factor"] == "pwm_groups"
    for step in (first, second):
        assert [p["period"] for p in step["periods"]] == ["A01", "A02"]
        for arm in ("candidate", "reference"):
            assert [r["seed"] for r in step["costs"][arm]] == list(pages.SEEDS)
    assert [r["weights_sha256"] for r in first["costs"]["candidate"]] == [
        r["weights_sha256"] for r in second["costs"]["candidate"]]


def test_navigation_is_by_activity_and_retains_the_original_evidence_links():
    """07 §5：导航统一按读者操作分类。旧证据地址和数据区仍然可用。"""
    from html.parser import HTMLParser

    class Navigation(HTMLParser):
        def __init__(self):
            super().__init__()
            self.inside = False
            self.links = []

        def handle_starttag(self, tag, attrs):
            if tag == "nav":
                self.inside = True
            if self.inside and tag == "a":
                attrs = dict(attrs)
                self.links.append((attrs["data-page"], attrs["href"]))

        def handle_endtag(self, tag):
            if tag == "nav":
                self.inside = False

    root = Path(__file__).resolve().parents[1] / "doc" / "research"
    nav = Navigation()
    nav.feed(pages.read(root / "index.html").decode())
    nav.close()
    assert nav.links == [(key, "#" + key) for key in ("home", "routes", "timeline", "decisions")]
    js = pages.read(root / "viewer.js").decode()
    assert "正式首轮" not in js
    assert "用户状态演化模型" in js and "面板世界模型" not in js
    assert "研究提案 · 未排期" not in js
    assert "pwm/yambda" in js and "timeline/pilot" in js and "decisions/pilot" in js
    assert "共 21 次训练" in js and "只看训练内留出，不查询测试集" in js
    for route in ("round", "pwm", "routes"):
        assert "route==='" + route + "'" in js
    for section in ("timeline", "decisions"):
        for route in ("round", "pwm"):
            assert f"'{section}/{route}'" in js


def test_route_cards_keep_independent_counts_and_review_sources():
    """07 §5.4：计数单位和时间来自各自快照，不把第二轮提案当回传。"""
    source = Path(__file__).resolve().parents[1] / "doc" / "research"
    js = pages.read(source / "viewer.js").decode()
    card = js.split("function routeProgress(pwm){", 1)[1].split("function directionsHome()", 1)[0]
    assert "pwm?pilotInfo:statusInfo" in card and "routeClock(info)" in card
    assert "r.state==='settled'" in card and "info.done" in card and "pwm?21:48" in card
    assert "27" not in card and "failed" not in card
    assert "routeProgress(false)" in js and "routeProgress(true)" in js
    assert "if(!reviewMatches)" in js and "r.arm,r.seed,r.receipt,r.val_auc,r.val_ap" in js
    assert "if(!pilot?.verified||pilot.stop" in js and "===pilotReview" in js
    assert "if(!s.verified||s.stop)" in js and "按原计划先比较" in js


def test_bridge_design_requires_its_own_evidence():
    """04 §4：旧快照只展示提案。第二轮与首轮的记录、指标和批准范围严格区分。"""
    source = Path(__file__).resolve().parents[1] / "doc/research"
    js = pages.read(source / "viewer.js").decode()
    assert "pilotInfo?.verified?way('pwm/bridge'" in js
    assert "route==='pwm'&&k==='bridge'" in js
    proposal = js.split("const bridgeCommit=", 1)[1].split("const bridgeRelease=", 1)[0]
    assert "if(!bridgeInfo)return '提案 · 暂无真实训练回传'" in js and "拟训练 27 次" in proposal
    assert "if(!bridgeInfo?.verified)return ''" in js and "checkBridge(bridge,pilot,bridgeInfo)" in js
    assert "if(pwm&&bridgeInfo)return bridgeProgress()" in js and "bridgeCount('settled')" in js
    assert "timeline/bridge" in js and "decisions/bridge" in js and pages.BRIDGE_STUDY in js
    assert "if(series==='bridge'&&bridgeInfo)" in js and "bridgeResults(key)" in proposal
    assert "bridge-answer" in proposal and 'aria-pressed' in proposal
    assert all(key not in proposal for key in ("val_auc", "val_ap", "card_hours", "pilotInfo.rows", "fetch("))
    for pair in ("'M','S'", "'Lm','Ls'", "'M','Lm'", "'R','S'", "'N','B'"):
        assert pair in proposal
    assert len(pages.PILOT_ARMS) == 7 and "pwm_bridge_mean" not in pages.PILOT_ARMS
    # 原校验器只接收首轮的 21 行，不能套用新方案名字来冒充已执行。
    old = _pilot()
    old["rows"][6]["arm"] = "pwm_bridge_mean"
    with pytest.raises(ValueError):
        pages.validate_pilot(old)


def _bridge(verified=False):
    """07§5：独立的新批次，回执摘要只来自测试对象。"""
    rows = []
    for arm in pages.BRIDGE_ARMS:
        for seed in pages.SEEDS:
            r = dict(arm=arm, seed=seed, state="queued")
            if verified:
                r.update(state="settled", exit_code=0, card_hours=0.8, expected_steps=3,
                         peak_bytes=12, parameters=42, val_auc=0.6, val_ap=0.4,
                         receipt=pages.digest(pages.encode(["bridge", arm, seed])))
            rows.append(r)
    return dict(date="2026-12-19T14:00:00Z", study=pages.BRIDGE_STUDY, predictions=0, queries=0,
                verified=verified, stop=False, rows=rows)


def test_bridge_progress_and_closed_snapshots(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1] / "doc" / "research"
    study, state, pilot, bridge = (tmp_path / name for name in ("study", "state", "initial", "followup"))
    study.write_bytes(pages.encode({"edition": pages.EDITION}))
    monkeypatch.setattr(pages, "REVIEWED", pages.digest(study.read_bytes()))
    state.write_bytes(pages.encode(_final()))
    pilot.write_bytes(pages.encode(_pilot()))
    pending, final = _bridge(), _bridge(True)
    for i in range(12):
        pending["rows"][i]["state"] = "started"
    assert len(pending["rows"]) == 27
    assert [r["arm"] for r in pending["rows"][::3]] == [
        "joint_E", "joint_J", "pwm_bridge_mean", "pwm_base", "pwm_both_mean",
        "pwm_readout_mean", "pwm_local_mean", "pwm_local_state", "pwm_mean"]
    builds = set()
    for i, item in enumerate([pending, final]):
        bridge.write_bytes(pages.encode(item))
        out = tmp_path / f"out-{i}"
        builds.add(pages.build(root, study, state, out, pilot=pilot, bridge=bridge))
        latest = json.loads((out / "latest.json").read_bytes())
        assert latest["bridge"] == item and latest["pilot"] == _pilot() and latest["formal"] == _final()
        pages.build(root, study, state, out, check=True, pilot=pilot, bridge=bridge)
        assert len(list(out.iterdir())) == 7
    assert len(builds) == 1
    with pytest.raises(ValueError, match="过期"):
        pages.build(root, study, state, tmp_path/"out-0", check=True, pilot=pilot, bridge=bridge)
    with pytest.raises(ValueError, match="首轮"):
        pages.build(root, study, state, tmp_path/"no-parent", bridge=bridge)
    with pytest.raises(ValueError, match="首轮"):
        pages.validate_bridge(pending, _pilot(False))
    pending["stop"] = True
    pending["rows"][0].update(state="failed", exit_code=2, card_hours=0.1)
    pages.validate_bridge(pending, _pilot())


@pytest.mark.parametrize("damage", [
    lambda x: x.update(study=pages.PILOT_STUDY),
    lambda x: x.update(date="2026-12-18T00:00:00Z"),
    lambda x: x.update(queries=1),
    lambda x: x.update(predictions=1),
    lambda x: x.update(source="原始日志"),
    lambda x: x["rows"].pop(),
    lambda x: x["rows"][6].update(arm="pwm_mean"),
    lambda x: x["rows"][7].update(seed=43),
    lambda x: x["rows"][8].update(peak_bytes=None),
    lambda x: x["rows"][0].update(receipt=_pilot()["rows"][0]["receipt"]),
    lambda x: x["rows"][18].update(receipt=x["rows"][7]["receipt"]),
    lambda x: x["rows"][8].update(val_auc=float("nan")),
    lambda x: x["rows"][9].update(expected_steps=1),
    lambda x: [r.update(parameters=77) for r in x["rows"][6:9]],
    lambda x: x.update(verified=False),
])
def test_bridge_rejects_relabelled_or_incomplete_evidence(damage):
    item = _bridge(True)
    damage(item)
    with pytest.raises(ValueError, match="07§"):
        pages.validate_bridge(item, _pilot())


def test_bridge_never_uses_intermediate_scores_or_foreign_results():
    for change in (dict(val_auc=0.88), dict(receipt="a" * 64), dict(host="节点")):
        item = _bridge()
        item["rows"][0].update(state="started", **change)
        with pytest.raises(ValueError, match="字段"):
            pages.validate_bridge(item, _pilot())
    with pytest.raises(ValueError):
        pages.validate_pilot(_bridge(True))


def _grouping(monkeypatch, verified=True):
    """只用测试对象自身的摘要，不能让生产入口接受测试任务图。"""
    study = pages.digest(pages.encode(["分组反例", list(pages.GROUPING_ARMS)]))
    monkeypatch.setattr(pages, "GROUPING_STUDY", study)
    rows = []
    for arm in pages.GROUPING_ARMS:
        for seed in pages.SEEDS:
            r = dict(arm=arm, seed=seed, state="started")
            if verified:
                r.update(state="settled", exit_code=0, card_hours=.75, expected_steps=3, peak_bytes=12,
                         parameters=42, val_auc=.5, val_ap=.4,
                         receipt=pages.digest(pages.encode(["grouping", arm, seed])))
            rows.append(r)
    return dict(date="2026-12-19T15:00:00Z", study=study, predictions=0, queries=0,
                verified=verified, stop=False, rows=rows)


def test_grouping_keeps_previous_receipts_and_progress(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1] / "doc" / "research"
    files = {k: tmp_path / k for k in ("study", "progress", "pilot", "bridge", "grouping")}
    for name, value in [("study", {"edition": pages.EDITION}), ("progress", _final()),
                        ("pilot", _pilot()), ("bridge", _bridge(True))]:
        files[name].write_bytes(pages.encode(value))
    monkeypatch.setattr(pages, "REVIEWED", pages.digest(files["study"].read_bytes()))
    for verified in (False, True):
        run = _grouping(monkeypatch, verified)
        files["grouping"].write_bytes(pages.encode(run))
        dest = tmp_path / str(verified)
        pages.build(root, out=dest, **files)
        pages.build(root, out=dest, check=True, **files)
        copy = json.loads((dest / "latest.json").read_bytes())
        assert copy["grouping"] == run and len(run["rows"]) == 15
        assert copy["bridge"] == _bridge(True) and copy["pilot"] == _pilot() and copy["formal"] == _final()
        js = (dest / "viewer.js").read_text()
        assert all(name in js for name in ("pwm/grouping", "timeline/grouping", "decisions/grouping"))
        assert "if(!groupingInfo?.verified)return ''" in js
        assert "k==='agenda'&&groupingInfo" in js and "pwm/agenda" in js
        assert all(s in js for s in ("研究方向与停止条件", "停止条件", "人工反例", "待工程扩展"))
        assert "AIResearch/blob/" in js and "/recsys/" in js
        assert "AIResearch/blob/main" not in js
        assert "agenda-meter" in js and "agenda-key" in js and "groupingBadge()" in js


@pytest.mark.parametrize("case", [
    "no_parent", "incomplete_parent", "time", "foreign", "source", "same_study", "different_seed", "missing",
    "test", "private", "capacity", "steps", "pending_score", "unverified", "renamed",
])
def test_grouping_rejects_wrong_scope_or_results(monkeypatch, case):
    pilot, bridge = _pilot(), _bridge(True)
    item = _grouping(monkeypatch, case != "pending_score")
    rows = item["rows"]
    if case == "no_parent":
        bridge = None
    elif case == "incomplete_parent":
        bridge = _bridge()
    elif case == "time":
        item["date"] = "2026-12-19T13:59:00Z"
    elif case in ("foreign", "source"):
        first = pilot if case == "foreign" else bridge
        rows[0]["receipt"] = first["rows"][0]["receipt"]
    elif case == "same_study":
        item["study"] = bridge["study"]
    elif case == "different_seed":
        rows[10]["seed"] = 43
    elif case == "missing":
        rows.pop()
    elif case == "test":
        item["queries"] = 1
    elif case == "private":
        rows[1]["path"] = "不可披露"
    elif case in ("capacity", "steps"):
        for row in rows[6:9] if case == "capacity" else rows:
            row["parameters" if case == "capacity" else "expected_steps"] += 1
    elif case == "pending_score":
        rows[8]["val_auc"] = .9
    elif case == "unverified":
        item["verified"] = False
    else:
        rows[11]["arm"] = "pwm_both_mean"
    with pytest.raises(ValueError):
        pages.validate_grouping(item, bridge, pilot)


def _follow(plan, verified=True):
    rows = []
    for arm, _, _, size in plan["design"]:
        for seed in pages.SEEDS:
            row = dict(arm=arm, seed=seed, state="queued")
            if verified:
                row.update(state="settled", exit_code=0, card_hours=.7, peak_bytes=999,
                           parameters=size, expected_steps=plan["steps"], val_auc=.55, val_ap=.35,
                           receipt=pages.digest(pages.encode([plan["study"], arm, seed])))
            rows.append(row)
    return dict(date="2026-12-20T12:00:00Z", study=plan["study"], predictions=0, queries=0,
                verified=verified, stop=False, rows=rows)


def _follow_plan():
    root = Path(__file__).resolve().parents[1] / "doc" / "research"
    return root, pages._plans((root/"rounds.json").read_bytes())


def test_ongoing_work_is_separate_from_completed_rounds(tmp_path, monkeypatch):
    """04 §4：后续各轮必须复用原对照，但每轮重新训练，完整配对回传后才显示指标。"""
    root, plans = _follow_plan()
    assert plans and plans[0]["key"] == "windows" and len(plans[0]["design"]) == 8
    files = {}
    for name, value in [("study", {"edition": pages.EDITION}), ("progress", _final()),
                        ("pilot", _pilot()), ("bridge", _bridge(True)), ("grouping", _grouping(monkeypatch))]:
        files[name] = tmp_path / name
        files[name].write_bytes(pages.encode(value))
    monkeypatch.setattr(pages, "REVIEWED", pages.digest(files["study"].read_bytes()))
    for final in (False, True):
        packets = [_follow(plan, final or i < len(plans)-1) for i, plan in enumerate(plans)]
        paths = [tmp_path / str(i) for i in range(len(plans))]
        for path, item in zip(paths, packets, strict=True):
            path.write_bytes(pages.encode(item))
        dest = tmp_path / str(final)
        pages.build(root, out=dest, followup=paths, **files)
        pages.build(root, out=dest, check=True, followup=paths, **files)
        copy = json.loads((dest/"latest.json").read_bytes())
        assert copy["followups"] == packets and copy["grouping"]["verified"]
        assert copy["pilot"] == _pilot() and copy["bridge"] == _bridge(True) and copy["formal"] == _final()
        js = (dest/"viewer.js").read_text()
        assert "/*__ROUNDS__*/" not in js and all(p["study"] in js and p["release"] in js for p in plans)
        assert "evidenceTrail()" in js and "每轮主候选与主网 E 的距离" in js
        assert "if(!run.verified)return '—'" in js
        assert "if(!r.info.verified)return ''" in js and "comparisonRows(r)" in js
        assert "previous.verified&&!info.verified" in js
        with pytest.raises(ValueError):
            pages.build(root, out=tmp_path/"missing", followup=paths, **{**files, "grouping": None})
        with pytest.raises(ValueError):
            pages.build(root, out=tmp_path/"extra", followup=paths+paths, **files)


@pytest.mark.parametrize("damage", [
    "gap", "closed", "date", "borrow", "steps", "params", "queries", "predictions", "graph",
    "extra", "partial", "misplaced", "arm", "seed", "active", "short",
])
def test_followup_rejects_unbound_data(damage, monkeypatch):
    root, plans = _follow_plan()
    history = [_pilot(), _bridge(True), _grouping(monkeypatch)]
    plan = plans[0]
    run = _follow(plan, damage not in ("partial", "active"))
    rows = run["rows"]
    if damage == "gap":
        history.clear()
    elif damage == "closed":
        history[-1]["verified"] = False
    elif damage == "date":
        run["date"] = "2026-12-19T14:59:59Z"
    elif damage == "borrow":
        rows[0]["receipt"] = history[0]["rows"][0]["receipt"]
    elif damage == "steps":
        for row in rows:
            row["expected_steps"] += 1
    elif damage == "params":
        for row in rows[:3]:
            row["parameters"] += 1
    elif damage in ("queries", "predictions"):
        run[damage] = 1
    elif damage == "graph":
        run["study"] = history[-1]["study"]
    elif damage == "extra":
        rows[0]["diagnostic"] = "非公开字段"
    elif damage == "partial":
        rows[0]["val_ap"] = .9
    elif damage == "misplaced":
        rows[2], rows[3] = rows[3], rows[2]
    elif damage == "arm":
        rows[-1]["arm"] = "other"
    elif damage == "seed":
        rows[-1]["seed"] = 99
    elif damage == "active":
        for row in rows[:17]:
            row["state"] = "started"
    else:
        rows.pop()
    with pytest.raises(ValueError):
        pages.validate_followup(run, plan, history)


def test_followup_design_is_pinned_and_distinct(monkeypatch):
    root, plans = _follow_plan()
    with pytest.raises(ValueError, match="摘要"):
        pages._plans((root/"rounds.json").read_bytes()+b" ")
    for bad in (plans+plans, [dict(plans[0], contrasts=[["X1", "unknown"]])],
                [dict(plans[0], design=plans[0]["design"][:-1]+[plans[0]["design"][0]])]):
        data = pages.encode(bad)
        monkeypatch.setattr(pages, "PLAN_DIGEST", pages.digest(data))
        with pytest.raises(ValueError):
            pages._plans(data)
