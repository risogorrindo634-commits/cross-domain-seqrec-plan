"""00§5、01§8：七个合成开发窗走真实冻结、摘要、签发与工作进程入口。"""

from pathlib import Path
import hashlib
import os
import shutil
import sys
from types import SimpleNamespace

import pytest

from launcher import campaign, core, device_pool, freeze, intake, judge, service
from rsi import guard, handoff, schema
from test_m9_development_views import make_views


@pytest.mark.parametrize("source", [
    ["--spec", "plan", "--authority", "key"], ["--draft", "draft"],
    ["--spec", "plan", "--draft", "draft", "--authority", "key"],
])
def test_separate_commands(monkeypatch, source):
    monkeypatch.setattr(sys, "argv", ["intake", "--out", "delivery", "--review", "review", *source])
    with pytest.raises(SystemExit) as err:
        intake.main()
    assert err.value.code == 2


@pytest.fixture
def data(tmp_path):
    base = tmp_path.resolve()
    settings = make_views(base)
    source = base / "input"
    source.mkdir()
    schema.save(source / "evidence.json", settings["evidence"])
    names = []
    for row in settings["catalog"]["views"]:
        name = row["anchor"]
        names.append(name)
        folder = "views" if row["role"] == "train" else "truth"
        shutil.copytree(base / folder / name, source / "panel" / name)
    shutil.copytree(base / "vault", source / "vault")
    out = base / "delivery"
    out.mkdir(mode=0o750)
    args = {k: settings[k] for k in ("code", "round_id", "max_card_hours")}
    return SimpleNamespace(source=source, out=out, root=out / "snapshot", names=names, settings=args)


def test_freeze_and_replay(data):
    args = data.source, data.root, data.names, data.settings
    result = freeze.freeze(*args)
    assert set(result["truth_sha256"]) == {"J1", "J2"}
    assert freeze.freeze(*args) == result
    for name in data.names:
        path = data.root / "views" / name
        assert (path / "labels.parquet").exists() == (name not in ("J1", "J2"))
        assert not (path / "test_labels.parquet").exists()
        assert not path.stat().st_mode & 0o222
        assert not (path / "meta.json").samefile(data.source / "panel" / name / "meta.json")
    labels = data.root / "vault/J1/test_labels.parquet"
    labels.chmod(0o600)
    labels.write_bytes(b"bad")
    with pytest.raises(ValueError):
        freeze.freeze(*args)


@pytest.mark.parametrize("attack", ["linked", "alias", "extra", "missing", "late", "split"])
def test_failure_does_not_publish(data, attack):
    panel = data.source / "panel/A01"
    labels = panel / "labels.parquet"
    if attack == "linked":
        os.link(labels, data.source / "alias")
    if attack == "alias":
        labels.unlink()
        labels.symlink_to(data.source / "panel/R13/labels.parquet")
    if attack == "extra":
        (panel / "private.json").write_text("{}")
    if attack == "missing":
        (data.source / "vault/J2/test_labels.parquet").unlink()
    if attack == "late":
        data.names[-1] = "A04"
    if attack == "split":
        shutil.copyfile(data.source / "vault/J2/test_labels.parquet", labels)
    with pytest.raises((ValueError, core.LaunchError, OSError)):
        freeze.freeze(data.source, data.root, data.names, data.settings)
    assert not data.root.exists() and not (data.out / "approval.json").exists()


def test_wait_missing_and_bad_link(tmp_path):
    missing = tmp_path / "missing"
    with pytest.raises(core.LaunchError):
        service.wait_for(missing, 0)
    with pytest.raises(core.LaunchError):
        service.wait_for(missing, 10**12, expires=1)
    missing.symlink_to(tmp_path / "target")
    service.wait_for(missing, 0)
    with pytest.raises(core.LaunchError):
        intake._trusted(missing)


def test_exclusive_delivery(tmp_path):
    path = tmp_path.resolve() / "approval"
    intake._publish(path, dict(a=1))
    intake._publish(path, dict(a=1))
    with pytest.raises(core.LaunchError):
        intake._publish(path, dict(a=2))
    assert schema.read(path) == dict(a=1) and path.stat().st_nlink == 1


def _installed(template):
    return dict(kind="code", profile="release", release_profile="external", version=template["version"],
                env_id=template["env_id"], commit="2"*40)


def test_legacy_and_devices_cannot_be_mixed():
    for args, devices in [
        (dict(draft=None, spec="spec", review=None), False),
        (dict(draft="draft", spec=None, review=None), True),
        (dict(draft="draft", spec="spec", review="owner"), True),
        (dict(draft="draft", spec=None, review="owner"), True),
        (dict(draft="draft", spec="spec", review=None), False),
    ]:
        with pytest.raises(core.LaunchError):
            intake._mode(SimpleNamespace(**args), devices)


@pytest.mark.parametrize("pool", [False, True, "pwm", "pwm_auto", "devices", "devices_bridge", "devices_grouping",
                                  "devices_windows"])
def test_intake_issue_and_automatic_start(data, monkeypatch, pool):
    trials = 18
    if pool == "devices_windows":
        from rsi import pwm_pilot
        monkeypatch.setattr(pwm_pilot, "proposal", lambda code: pwm_pilot.window_proposal(code/"recipes"))
        pool, trials = "devices", 24
    if pool == "devices_grouping":
        from rsi import pwm_pilot
        monkeypatch.setattr(pwm_pilot, "proposal", lambda code: pwm_pilot.grouping_proposal(code/"recipes"))
        pool, trials = "devices", 15
    if pool == "devices_bridge":
        from rsi import pwm_pilot
        monkeypatch.setattr(pwm_pilot, "proposal", pwm_pilot.bridge_proposal)
        pool, trials = "devices", 27
    base = data.out.parent
    paths = {k: str(base / k) for k in ("state", "work", "trust", "inbox")}
    paths.update(code=str(data.settings["code"]), planner=str(guard.SOURCE))
    # 在开发检出里，计划和正式安装同目录。仅模拟两个独立的只读安装位置。
    paths["planner"] = str(base / "planner")
    monkeypatch.setattr(guard, "SOURCE", Path(paths["planner"]))
    release = dict(env_id="a"*64, protected_sha256="b"*64, version="release", protected_version="1")
    monkeypatch.setattr(handoff, "_external", lambda *a: dict(release, test_only=False))
    args = SimpleNamespace(spec=base/"spec", review=base/"review",
                           out=data.out, wait_seconds=0)
    key, authority = base/"key", base/"authority"
    for path in (key, authority):
        path.write_bytes(os.urandom(32))
        path.chmod(0o600)
    issued = base / "issuer"
    issued.mkdir(mode=0o750)
    approval, proof = issued/"approval.json", issued/"verified.json"
    seal = SimpleNamespace(draft=data.out/"reviewed.json", review=args.review, authority=authority,
                           out=issued, wait_seconds=0)
    accepted = base/"acceptance"
    worker = dict(host=os.uname().nodename, slot=3, acceptance=str(accepted), lease=str(base/"lease"))
    budget = dict(budget_id="state", rounds=20, trials=144, cards=16, card_hours=160,
                  prior_trials=0, prior_card_hours=0, prior_queries=0)
    program = base / "isolation"
    program.write_bytes(b"")
    runtime = base / "runtime"
    runtime.mkdir()
    site = dict(seconds=3600, runtime=[str(runtime)], bwrap=str(program), bwrap_sha256=schema.file_hash(program),
                env={}, dev="/dev", proc="/proc")
    spec = dict(schema_version="m9-intake-v1", source=str(data.source), anchors=data.names,
                planner_sha256="d"*64, key_sha256=hashlib.sha256(key.read_bytes()).hexdigest(),
                paths=paths, template=dict(site=site, round_id="first", max_card_hours=8,
                                          expires=4102444800, memory_bytes=2**36), budget=budget, workers=[worker])
    if pool:
        budget.update(prior_rounds=0, goal_sha256="a"*64, classes_sha256="b"*64)
        spec.update(schema_version="m9-intake-v2", workers=[
            dict(worker, slot="cpu", lease=None, acceptance=str(base/"cpu")),
            worker, dict(worker, host="other", acceptance=str(base/"other"), lease=str(base/"other-lease"))])
    pilot = pool in ("pwm", "pwm_auto", "devices")
    if pilot:
        from rsi import pwm_pilot
        # 沿用测试夹具里已生成的标准七窗投影，新准备只收到五个训练窗名。
        delivery = base / "old"
        delivery.mkdir()
        initial = delivery / "input"
        freeze.freeze(str(data.source), initial, data.names, data.settings)
        export = base / "export"
        shutil.copytree(initial / "views", export / "views")
        shutil.copyfile(initial / "catalog.json", export / "catalog.json")
        shutil.copyfile(initial / "evidence.json", export / "coverage.json")
        spec.update(anchors=data.names[:5], source=dict(export=str(export), truth=str(initial / "truth"),
                                                       vault=str(initial / "vault")))
        plan = pwm_pilot.proposal(Path(paths["code"]))
        expected = dict(goal_sha256=schema.digest(plan["goal"]), classes_sha256=schema.digest(plan["classes"]))
        if pool == "pwm_auto":
            for field in expected:
                del budget[field]
        else:
            budget.update(expected)
        spec["template"].update(training_only="pwm-yambda-v1", max_card_hours=42)
    if pool == "devices":
        spec.update(schema_version="m9-intake-devices-v1", series_id="state", closing=None)
        del spec["budget"], spec["template"]["max_card_hours"], spec["template"]["expires"]
        original_read = Path.read_bytes
        marker = core.canonical(_installed(release))
        monkeypatch.setattr(Path, "read_bytes", lambda p: marker if p == Path(paths["code"])/".installed.json"
                            else original_read(p))
        spec["release"] = device_pool.release_pin("2"*40, dict(release, test_only=False),
                                                 schema.read(export/"catalog.json"), plan, site["seconds"])
        args.review = seal.review = None
        seal.spec, seal.draft = args.spec, data.out/"prepared.json"
    schema.save(args.spec, spec)
    monkeypatch.setattr(service, "sys", SimpleNamespace(flags=SimpleNamespace(isolated=True), modules={}, path=[]))
    monkeypatch.setattr(intake, "_trusted", lambda p: p.read_bytes())
    monkeypatch.setattr(service, "planner", lambda *a: None)
    access = os.access
    def restricted(p, mode):
        if p in (base, accepted, approval, seal.draft, issued, proof, data.out/"freeze.json") or str(p).endswith(("/truth", "/vault")):
            return False
        return access(p, mode)

    monkeypatch.setattr(os, "access", restricted)
    uid = os.geteuid() or 12345
    role = [uid]
    monkeypatch.setattr(os, "geteuid", lambda: role[0])
    original = Path.stat

    def stat(path, *a, **kw):
        info = original(path, *a, **kw)
        if path in (Path(paths["state"]), Path(paths["inbox"])):
            return SimpleNamespace(st_uid=uid+2, st_nlink=info.st_nlink, st_mode=info.st_mode)
        if path in (accepted, base/"cpu", approval, proof, data.out, issued, seal.draft, data.out/"freeze.json", key, authority):
            owner = 0 if path in (accepted, base/"cpu") else uid if path in (data.out, seal.draft, data.out/"freeze.json") else uid+2 if path == key else uid+1
            return SimpleNamespace(st_uid=owner,
                                   st_nlink=info.st_nlink, st_mode=info.st_mode)
        return info

    monkeypatch.setattr(Path, "stat", stat)
    if pool == "devices":
        nodes = [dict(host=w["host"], slots=[w["slot"]]) for w in spec["workers"][1:]]
        config = {k: spec[k] for k in ("source", "paths", "planner_sha256", "key_sha256",
                                      "series_id", "closing", "template")}
        config.update(evidence=str(base), commit="2"*40)
        generated = device_pool.assemble(config, nodes)
        assert generated == dict(spec, workers=device_pool.workers(nodes, base))
        with pytest.raises(core.LaunchError):
            device_pool.assemble(dict(config, budget={}), nodes)
        with pytest.raises(core.LaunchError):
            device_pool.assemble(dict(config, commit="2"*7+"1"*33), nodes)
        with monkeypatch.context() as exposed:
            exposed.setattr(service, "visible_truth", lambda _: True)
            with pytest.raises(core.LaunchError):
                device_pool.assemble(config, nodes)
    if pool == "pwm_auto":
        # 草案阶段也不能替人修补半份或不匹配的指定摘要。
        for bad in (dict(goal_sha256=expected["goal_sha256"]), dict(expected, classes_sha256="a"*64)):
            with pytest.raises(schema.Blocked):
                intake._draft(dict(spec, budget=dict(budget, **bad)), data.out)
    if pool == "devices":
        assert intake.prepare(args)["state"] == "prepared"
    else:
        with pytest.raises(core.LaunchError, match="等待"):
            intake.prepare(args)
    frozen = schema.read(data.out/"freeze.json")
    assert not approval.exists()
    schema.save(accepted, dict(env_id=release["env_id"], protected_sha256=release["protected_sha256"],
                               study_sha256=frozen["study_sha256"], isolation=True, canaries=True,
                               reproducibility=True, exclusive_slot=3))
    if pool:
        # 复核前允许全部节点离线。此时现场仍只有不含主机名的旧证明。
        assert schema.read(data.out/"draft.json")["schema_version"] == "m9-campaign-v2"
    if pool != "devices":
        args.review.write_text("0"*64+"\n")
        with pytest.raises(schema.Blocked, match="复核"):
            intake.prepare(args)
    assert not approval.exists()
    draft = schema.read(data.out/"draft.json")
    if pool == "devices":
        assert draft["template"]["expires"] is None
        assert draft["template"]["max_card_hours"] == pytest.approx(trials*3601/3600)
        assert "budget" not in schema.read(args.spec)
        assert draft["budget"]["cards"] == 2
        assert not ({"trials", "rounds", "card_hours"} & set(draft["budget"]))
        assert all(draft["budget"][k] == v for k, v in expected.items())
    elif pilot:
        assert draft["budget"] == dict(budget, **expected)
        assert schema.read(args.spec)["budget"] == budget
        assert not args.review.read_text().startswith(schema.digest(draft))
    if pool == "devices":
        assert not args.review and not (data.out/"reviewed.json").exists()
        assert not (data.out/"owner-adoption.json").exists()
        assert not approval.exists()
        role[0] = uid+1
        # 00§5.3：准备好了也不能换机器、窗口、代码、配方或计量。签发端不加载计划。
        for change in (dict(series_id="other"), dict(anchors=list(reversed(spec["anchors"]))),
                       dict(workers=spec["workers"][:2]), dict(key_sha256="f"*64),
                       dict(release=dict(spec["release"], commit="2"*7+"3"*33)),
                       dict(release=dict(spec["release"], classes_sha256="0"*64)),
                       dict(release=dict(spec["release"], workload_sha256="1"*64)),
                       dict(release=dict(spec["release"], catalog_sha256="0"*64)),
                       dict(budget=budget), dict(owner_id=37)):
            schema.save(seal.spec, dict(spec, **change), replace=True)
            with pytest.raises(core.LaunchError):
                intake.issue(seal)
        schema.save(seal.spec, spec, replace=True)
        for change in (dict(paths=dict(draft["paths"], state=str(base/"elsewhere"))),
                       dict(budget=dict(draft["budget"], prior_trials=9)),
                       dict(template=dict(draft["template"], study_sha256="e"*64)),
                       dict(workers=[draft["workers"][0], draft["workers"][2]])):
            schema.save(seal.draft, dict(draft, **change), replace=True)
            with pytest.raises(core.LaunchError):
                intake.issue(seal)
        schema.save(seal.draft, draft, replace=True)
    else:
        raw = (schema.digest(draft)+"\n").encode()
        args.review.write_bytes(raw)
        assert intake.prepare(args)["state"] == "reviewed"
        assert not approval.exists()
        role[0] = uid+1
        args.review.write_text("0"*64+"\n")
        with pytest.raises(core.LaunchError, match="复核"):
            intake.issue(seal)
        args.review.write_bytes(raw)
    with monkeypatch.context() as exposed:
        exposed.setattr(os, "access", lambda p, mode: str(p).endswith("/vault") and mode == os.X_OK)
        with pytest.raises(core.LaunchError, match="评测数据"):
            intake.issue(seal)
    with monkeypatch.context() as same_key:
        same_key.setattr(core, "read_key", lambda p: key.read_bytes())
        with pytest.raises(core.LaunchError, match="密钥须独立"):
            intake.issue(seal)
    assert not approval.exists() and not proof.exists()
    result = intake.issue(seal)
    assert intake.issue(seal) == result
    role[0] = uid+2
    if pool:
        from test_m9_mandate import register
        assert not proof.exists()
        with pytest.raises(core.LaunchError):
            service.verify(approval, authority, key, uid+1)
        role[0] = uid
        proof = register(base / "control", schema.read(approval))
        role[0] = uid+2
    signed = service.verify(approval, proof, key, uid+1)
    assert result["authorization_sha256"] == schema.digest(signed)
    assert signed["signature"] == core.sign(draft, authority.read_bytes())
    assert not any(path.name == "key" for path in data.out.rglob("*"))
    # 用正式执行端从签批原件重新生成任务图。只替代环境、权限和最后的设备执行。
    for name in ("work", "state", "inbox"):
        Path(paths[name]).mkdir(mode=0o700)
    monkeypatch.setattr(os, "access", lambda *a: False)
    monkeypatch.setattr(campaign.service.integrity, "_detect_npu", lambda: "合成设备")
    monkeypatch.setattr(campaign.service.integrity, "_detect_cann", lambda: "合成环境")
    calls = []

    endpoint = base / "judge"
    endpoint.touch()
    def preflight(self, catalog, truth):
        assert self.approval == result["authorization_sha256"]
        campaign.round_jobs.preflight_inputs({k: data.root/k for k in ("views","truth","vault")},
                                             catalog["views"], truth)
    monkeypatch.setattr(judge.Client, "preflight", preflight)
    def execute(record, options):
        ctx = campaign.prepare(record, options)
        if pool:
            assert ctx.pin == proof and (ctx.judge is not None) == (options.schedule and not pilot)
            if pilot:
                assert ctx.training_only and len(ctx.tune["jobs"]) == trials
                assert ctx.device_scope == (pool == "devices")
                assert not ctx.tune["comparisons"] and not signed["template"]["truth_sha256"]
                assert all(j["backend"] == "npu" and j["role"] == "train" for j in ctx.tune["jobs"])
        assert ctx.tune["study_sha256"] == frozen["study_sha256"]
        assert ctx.permit["authorization_sha256"] == result["authorization_sha256"]
        calls.append(record)
        return dict(state="stopped")

    monkeypatch.setattr(campaign, "run", execute)
    common = ["--approval", str(approval), "--authority", str(proof), "--issuer-uid", str(uid+1),
              "--key", str(key), "--wait-seconds", "1"]
    evaluation = ["--eval-uid", str(uid+3), "--eval-socket", str(endpoint)]
    argv = ["service", "--slot", "3", *common, *([] if pool else evaluation)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(service, "sys", SimpleNamespace(flags=SimpleNamespace(isolated=True), modules={}, path=[],
                                                        stderr=sys.stderr))
    monkeypatch.setattr(service.time, "sleep", lambda _: Path(worker["lease"]).touch())
    if pool:
        assert service.main() == 2 and not calls
        wrong = campaign.station(signed["template"], signed["workers"][2])
        schema.save(accepted, wrong, replace=True)
        assert service.main() == 2 and not calls
        schema.save(accepted, campaign.station(signed["template"], worker), replace=True)
        assert not (base/"cpu").exists() and not (base/"other").exists()
    assert service.main() == 0 and calls == [signed]
    if pool:
        schema.save(base/"cpu", campaign.station(signed["template"], signed["workers"][0]))
        monkeypatch.setattr(sys, "argv", ["service", "--schedule", *common])
        if pilot:
            assert service.main() == 0 and calls.pop() == signed
            monkeypatch.setattr(sys, "argv", ["service", "--schedule", *common, *evaluation])
            assert service.main() == 2 and calls == [signed]
        else:
            assert service.main() == 2 and calls == [signed]
            monkeypatch.setattr(sys, "argv", ["service", "--schedule", *common, *evaluation])
            assert service.main() == 0 and calls.pop() == signed
    approval.chmod(0o600)
    schema.save(approval, dict(signed, budget=dict(budget, rounds=21)), replace=True)
    assert service.main() == 2 and calls == [signed]
