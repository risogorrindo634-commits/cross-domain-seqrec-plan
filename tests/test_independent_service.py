"""00§5、03§4.2：只在临时目录模拟设备与独立账号，图、投递、登记、选参和核账走真实接口。"""

import hashlib
from types import SimpleNamespace
import time

import pytest

from launcher import core, judge, round_jobs, round_service, service
from launcher.sandbox import Sandbox
from rsi import handoff, schema, study
from test_m9_projections import _study_params


@pytest.fixture
def case(tmp_path, monkeypatch):
    base = tmp_path.resolve()
    settings, _, _ = _study_params(base)
    graph = study.build(**settings)
    paths = {k: base / k for k in ("state", "work", "inbox", "evidence", "catalog", "trust", "ledger")}
    paths.update(code=settings["code"], views=settings["views"])
    for k in ("evidence", "catalog"):
        schema.save(paths[k], settings[k])
    for k in ("inbox", "state", "work"):
        paths[k].mkdir()
    key = base / "key"
    key.write_bytes(b"x"*32)
    key.chmod(0o600)
    release = dict(env_id="a"*64, protected_sha256="b"*64, version="0000000-1", protected_version="rc")
    permit = dict(schema_version="m9-allocation-v1", scope="development", include_vq=False, **release,
                  authorization_sha256="c"*64, round_id=graph["round_id"], study_sha256=graph["study_sha256"],
                  max_card_hours=graph["max_card_hours"])
    ctx = SimpleNamespace(paths=paths, settings=settings, permit=permit, tune=graph, key=key, logs={}, queries=[],
                          record=dict(**release, site=dict(seconds=120), expires=int(time.time())+10000))
    monkeypatch.setattr(handoff, "_immutable", lambda p: None)
    monkeypatch.setattr(handoff, "_external", lambda *a: dict(**release, test_only=False))
    monkeypatch.setattr(round_service, "_check_site", lambda ctx: None)

    def execute(ctx, job, seconds):
        req = round_jobs.request(ctx, job)
        assert req.formal and req.question_id not in ctx.logs and 0 < seconds <= 120
        assert len(req.panels) == (5 if job["role"] == "train" else 1)
        parents = [dict(record_sha256=core.record_digest(ctx.logs[job["model"]]))] if job["model"] else []
        log = dict(run_id="r"+req.question_id, exit_code=0, parents=parents,
                   card_hours=0 if job["backend"] == "cpu" else 0.01)
        ctx.logs[req.question_id] = log
        return log

    def inspect(ctx, job):
        return ctx.logs[job["fingerprint"]], dict(anchors=[], training_population={}, val_split=dict(sha256="d"*64),
                                                  metrics=dict(val_auc=0.65))

    def evaluate(ctx, q, *args):
        assert (paths["state"] / ("query-" + q["request_sha256"] + ".json")).is_file()
        ctx.queries.append(q)
        return dict(judgement=dict(expect="更高", verdict="证据不足", direction="证据不足", n_pairs=3, delta=0.002,
                                   sigma0=0.001, threshold=0.003, mean_d_auc=0.0001, mean_d_ap=0.0))

    monkeypatch.setattr(round_jobs.ParquetSource, "eval_users_sha256",
                        lambda self, task: next(r["eval_users_sha256"] for r in settings["catalog"]["views"]
                                                if r["anchor"] == self.root.name))
    monkeypatch.setattr(round_jobs, "execute", execute)
    monkeypatch.setattr(round_jobs, "inspect", inspect)
    monkeypatch.setattr(round_jobs, "evaluate", evaluate)
    ctx.host = lambda: handoff.advance(**{k: v for k, v in paths.items() if k != "state"})
    assert round_service._step(ctx)["state"] == "awaiting_tune"
    assert ctx.host()["state"] == "awaiting_tune"
    return ctx


def test_complete_and_replay(case):
    assert round_service._step(case)["state"] == "awaiting_study"
    assert len(case.logs) == 24 and not case.queries
    assert case.host()["state"] == "awaiting_study"
    for _ in range(2):
        assert round_service._step(case)["state"] == "delivered"
        result = case.host()
        assert result["state"] == "draft_checked" and not result["training_authorized"]
        assert result["usage"]["trials"] == 30 and result["usage"]["predictions"] == 18
        assert len(case.logs) == 48 and len(case.queries) == 6


@pytest.mark.parametrize("attack", ["extra", "budget", "early", "lost", "interrupted", "link"])
def test_refuse_changed_or_missing_requests(case, attack):
    path = case.paths["work"] / "tune.json"
    req = schema.read(path)
    if attack == "extra":
        req["graph"]["jobs"][0]["command"] = "other"
        schema.save(path, req, replace=True)
    if attack == "budget":
        req["graph"]["max_card_hours"] = 100
        schema.save(path, req, replace=True)
    if attack == "early":
        schema.save(path.with_name("study.json"), {})
    if attack == "lost":
        round_service._step(case)
        (case.paths["inbox"] / "tune-response.json").unlink()
    if attack == "interrupted":
        round_service._signed(case, "tune", req)
    if attack == "link":
        path.rename(path.with_suffix(".other"))
        path.symlink_to(path.with_suffix(".other"))
    with pytest.raises(schema.Blocked):
        round_service._step(case)
    assert len(case.logs) == (24 if attack == "lost" else 0)


@pytest.mark.parametrize("fault", ["timeout", "expiry", "overrun"])
def test_failures_are_terminal(case, monkeypatch, fault):
    first = round_jobs.execute
    if fault == "expiry":
        case.record["expires"] = 0
    if fault == "overrun":
        round_service._step(case)
        case.host()

    def fail(*args):
        record = first(*args)
        if fault == "overrun":
            record["card_hours"] = 100
        else:
            record["exit_code"] = 124
        return record

    monkeypatch.setattr(round_jobs, "execute", fail)
    for _ in range(2):
        result = round_service._step(case)
        assert result["state"] == "blocked"
        assert result["code"] == dict(timeout="TIMEOUT", expiry="POLICY_BLOCKED", overrun="BUDGET_EXCEEDED")[fault]
        assert len(case.logs) == dict(timeout=1, expiry=0, overrun=25)[fault]
        assert not case.queries


def test_approval_signature_and_key_separation(tmp_path, monkeypatch):
    """00§4：执行方只核对指定身份的只读验签回执，不持有审批密钥。"""
    import os
    root = tmp_path.resolve()
    proof, key, approval = [root / k for k in ("proof", "key", "approval")]
    key.write_bytes(os.urandom(32))
    key.chmod(0o600)
    data = dict(key_sha256=schema.file_hash(key), paths=dict(vault=str(root/"vault"), truth=str(root/"truth")))
    data["signature"] = core.sign(data, os.urandom(32))
    schema.save(approval, data)
    schema.save(proof, schema.digest(data))
    for file in (proof, approval):
        file.chmod(0o440)
    uid = os.geteuid()
    with pytest.raises(core.LaunchError):
        service.verify(approval, proof, key, uid)
    old = service.Path.lstat
    def other(self):
        info = old(self)
        if self in (proof, approval):
            return SimpleNamespace(st_mode=info.st_mode, st_nlink=1, st_uid=uid+1)
        return info
    monkeypatch.setattr(service.Path, "lstat", other)
    monkeypatch.setattr(service.os, "access", lambda *args: False)
    assert service.verify(approval, proof, key, uid+1) == data
    with pytest.raises(core.LaunchError):
        service.verify(approval, proof, key, uid+2)
    key.write_bytes(os.urandom(32))
    with pytest.raises(core.LaunchError, match="回执密钥"):
        service.verify(approval, proof, key, uid+1)
    schema.save(approval, dict(data, slot=3), replace=True)
    approval.chmod(0o440)
    with pytest.raises(core.LaunchError, match="不一致"):
        service.approved(approval, proof, uid+1)


@pytest.mark.parametrize("devices", [0, 1])
def test_private_mounts_and_device_selection(case, tmp_path, devices):
    program = tmp_path / "bwrap"
    program.write_bytes(b"")
    site = dict(bwrap=str(program), bwrap_sha256=hashlib.sha256(b"").hexdigest(), slot=2,
                runtime=[], env={}, dev="/dev", proc="/proc")
    sandbox = Sandbox(site, devices, 10, case.record["expires"])
    req = round_jobs.request(case, case.tune["jobs"][0])
    cmd = sandbox.command(["python"], req, case.paths["code"])
    assert ("--dev-bind" in cmd) == bool(devices)
    assert ("ASCEND_RT_VISIBLE_DEVICES" in cmd) == bool(devices)
    assert str(req.key) not in cmd and str(req.registry) not in cmd
    assert "--unshare-all" in cmd and "--clearenv" not in cmd and cmd.count("--bind") == 1
    site["env"]["LD_PRELOAD"] = "forbidden"
    with pytest.raises(core.LaunchError):
        sandbox.command([], req, case.paths["code"])


def test_sandbox_clears_environment_before_start(case, monkeypatch, tmp_path):
    """03§1.1：旧隔离器没有清环境参数，任何版本都须从空环境启动。"""
    import subprocess
    program = tmp_path / "bwrap"
    program.write_bytes(b"")
    site = dict(bwrap=str(program), bwrap_sha256=schema.file_hash(program), slot=7,
                runtime=[], env={"OMP_NUM_THREADS": "1"}, dev="/dev", proc="/proc")
    sandbox = Sandbox(site, 1, 10, case.record["expires"])
    req = round_jobs.request(case, case.tune["jobs"][0])
    calls = []

    def run(argv, **options):
        calls.append(argv)
        assert options["env"] == {} and options["close_fds"] is True
        assert options["stdin"] == options["stdout"] == options["stderr"] == subprocess.DEVNULL
        assert "--clearenv" not in argv and "--unshare-all" in argv
        assert "host-only" not in argv and "--share-net" not in argv
        assert {argv[i+1]: argv[i+2] for i, arg in enumerate(argv) if arg == "--setenv"} == {
            "OMP_NUM_THREADS": "1", "USER": "m9-worker", "HOME": str(req.out), "TMPDIR": str(req.out),
            "ASCEND_RT_VISIBLE_DEVICES": "0"}
        assert [argv[i+1:i+3] for i, arg in enumerate(argv)
                if arg == "--dev-bind" and argv[i+1].removeprefix("/dev/davinci").isdigit()
                ] == [["/dev/davinci7", "/dev/davinci7"]]
        raise subprocess.TimeoutExpired(argv, 1)

    monkeypatch.setenv("M9_PRIVATE_TEST", "host-only")
    monkeypatch.setenv("USER", "host-only")
    monkeypatch.setattr(subprocess, "run", run)
    assert sandbox.run(["python"], req, case.paths["code"]).returncode == 124
    assert len(calls) == 1
    program.write_bytes(b"changed")
    with pytest.raises(core.LaunchError):
        sandbox.run(["python"], req, case.paths["code"])
    assert len(calls) == 1


def test_projected_meta_never_substitutes_full_meta(case):
    from panel_io.meta import MetaError, PanelMeta
    from ledger.usage import UsageLedger
    row = case.settings["catalog"]["views"][0]
    view = case.paths["views"] / row["anchor"]
    assert UsageLedger().register(view).tasks[round_jobs.TASK].eval_users is None
    with pytest.raises(MetaError):
        PanelMeta.load(view)
    raw = schema.read(view / "meta.json")
    raw["tasks"][0]["positive_rate"] = 0.5
    schema.save(view / "meta.json", raw, replace=True)
    with pytest.raises(MetaError, match="任务统计"):
        UsageLedger().register(view)


@pytest.mark.parametrize("attack", ["correct", "changed", "duplicate", "train", "missing_class"])
def test_vault_bound_to_panel(attack):
    import pandas as pd
    from evaluator.development_vault import _verify_test
    data = pd.DataFrame(dict(user_id=["b", "a"], split=["test", "test"], task=pd.Series([1, 0], dtype="Int8")))
    expected = dict(n=2, sha256=hashlib.sha256(b'["a",0]\n["b",1]\n').hexdigest())
    if attack == "correct":
        _verify_test(data, "task", expected)
        return
    if attack == "duplicate":
        data.loc[1, "user_id"] = "b"
    elif attack == "train":
        data.loc[0, "split"] = "train"
    elif attack == "missing_class":
        data.loc[0, "task"] = 0
    else:
        expected["sha256"] = "0"*64
    with pytest.raises(ValueError, match="标签库"):
        _verify_test(data, "task", expected)


def test_cpu_projected_training_and_separate_vault(tmp_path, monkeypatch):
    """真实合成 parquet、CPU 树训练、推理与独立校验。测试进程不冒充正式沙箱。"""
    import subprocess
    import pandas as pd
    pytest.importorskip("torch")
    pytest.importorskip("lightgbm")
    pytest.importorskip("safetensors")
    pytest.importorskip("pyarrow")
    from evaluator.development_vault import validated
    from panel_io.synth import SynthConfig, make_panel
    from panel_io.views import manifest
    from rsi.first_round import tree_recipe

    root = tmp_path.resolve()
    task = round_jobs.TASK
    vault = root / "vault" / "J1"
    vault.mkdir(parents=True)
    panels = []
    for name, end in (("A01", 11), ("A02", 19), ("J1", 23)):
        view = root / "views" / name
        panel = root / "panels" / name
        data = make_panel(SynthConfig(n_users=480, anchor=name, feature_start=end-11, dataset="yambda_5b",
                                      contract_version="1.1", tasks=(task,), n_static_numeric=0, n_static_enum=0))
        data.meta_json.update(fitted=[], schema_version="panel-2")
        train = data.labels[data.labels.split == "train"].copy()
        held = data.labels[data.labels.split == "test"].copy()
        train[task] = train[task].astype("Int8")
        held[task] = held[task].astype("Int8")
        data.labels = train
        if name == "J1":
            held.to_parquet(vault / "test_labels.parquet", index=False)
            values = held.dropna(subset=[task]).sort_values("user_id")
            raw = b"".join(schema.canonical([u, int(y)]) + b"\n" for u, y in zip(values.user_id, values[task]))
            data.meta_json["tasks"][0]["test_labels"] = dict(n=len(values), sha256=hashlib.sha256(raw).hexdigest())
            data.write(panel)
            data.labels = None
        else:
            panels.append(view)
            data.eval_users.clear()
        for field in ("split_source", "backfilled"):
            data.meta_json.pop(field)
        data.meta_json["tasks"] = [{k: t[k] for k in ("name", "label_start", "label_end", "available_at")}
                                   for t in data.meta_json["tasks"]]
        data.write(view)
        schema.save(view / "receipt.json", dict(files=manifest(view), validated="yambda_5b/"+name,
                                                 role="inference" if name == "J1" else "train"))
    key = root / "key"
    key.write_bytes(b"s"*32)
    key.chmod(0o600)
    common = dict(key=key, task=task, registry=root / "registry", extra_args=["--quiet"])
    recipe = root / "tree.json"
    schema.save(recipe, dict(tree_recipe("history", 31), rounds=5, threads=1, min_data_in_leaf=8))
    fit = core.LaunchRequest(role="train", panels=panels, out=root / "model", recipe=recipe, seed=17, **common)
    pred = core.LaunchRequest(role="predict", panels=[view], out=root / "scores", model=fit.out, **common)
    monkeypatch.setattr(Sandbox, "run", lambda self, cmd, req, code: subprocess.run(cmd, cwd=req.out, check=False))
    for req in (fit, pred):
        log = core._launch(req, sandbox=Sandbox({}, 0, 120, int(time.time())+120))
        assert log["exit_code"] == log["devices"] == log["card_hours"] == 0
        assert core.verify_access_log(req.out, core.read_key(key), req.registry) == log
    frozen = schema.digest(dict(panel=manifest(panel), vault=core.tree_digests(vault)))
    visible = (view, schema.digest(schema.read(view / "receipt.json")),
               schema.read(panel / "meta.json")["tasks"][0]["eval_users"]["sha256"])
    with pytest.raises(ValueError, match="标签库"):
        validated(panel, vault, task, "0"*64, *visible)
    meta, src = validated(panel, vault, task, frozen, *visible)
    assert set(src.labels().split) == {"test"}
    assert schema.read(pred.out / "predict_report.json")["eval_users"]["sha256"] == meta.tasks[task].eval_users.sha256
    assert not (view / "labels.parquet").exists()


def test_planner_byte_pinning_and_no_import_sidecars(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    schema.save(root / "rsi" / "__init__.py", b"")
    expected = schema.digest(core.tree_digests(root))
    monkeypatch.setattr(service.os, "access", lambda *a: False)
    service.planner(root, expected)
    schema.save(root / "rsi" / "__init__.py", b"# 1\n", replace=True)
    with pytest.raises(core.LaunchError):
        service.planner(root, expected)
    schema.save(root / "rsi" / "other.so", b"")
    with pytest.raises(core.LaunchError):
        service.planner(root, schema.digest(core.tree_digests(root)))


@pytest.fixture
def prepared_service(monkeypatch, tmp_path):
    from rsi import guard
    from test_m9_development_views import make_views, snapshot_digest

    base = tmp_path.resolve()
    settings = make_views(base)
    graph = study.build(**settings)
    names = "state inbox work evidence catalog trust planner truth vault acceptance"
    paths = {k: base / k for k in names.split()}
    paths.update(code=settings["code"], views=settings["views"])
    for k in ("state", "inbox", "work"):
        paths[k].mkdir(mode=0o700)
    for k in ("evidence", "catalog"):
        schema.save(paths[k], settings[k])
    args = SimpleNamespace(key=base / "key", authority=base / "proof", approval=base / "approval",
                           eval_socket=base / "judge", eval_uid=12345)
    args.key.write_bytes(b"x"*32)
    args.key.chmod(0o600)
    program = base / "isolation"
    program.write_bytes(b"")
    runtime = base / "runtime"
    runtime.mkdir()
    release = dict(env_id="a"*64, protected_sha256="b"*64, version="0000000-1", protected_version="rc")
    schema.save(paths["acceptance"], dict(env_id=release["env_id"], protected_sha256=release["protected_sha256"],
                study_sha256=graph["study_sha256"], isolation=True, canaries=True, reproducibility=True, exclusive_slot=0))
    record = dict(**release, schema_version="m9-independent-first-v1", signature="d"*64, key_sha256="e"*64,
                  paths={k: str(v) for k, v in paths.items()}, round_id=graph["round_id"], study_sha256=graph["study_sha256"],
                  max_card_hours=graph["max_card_hours"], memory_bytes=1000, expires=int(time.time())+600,
                  planner_sha256="d"*64, acceptance_sha256=schema.file_hash(paths["acceptance"]),
                  site=dict(runtime=[str(runtime)], bwrap=str(program), bwrap_sha256=schema.file_hash(program),
                            dev="/dev", proc="/proc", env={}, slot=0, seconds=30),
                  truth_sha256={a: snapshot_digest(paths["truth"] / a, paths["vault"] / a) for a in ("J1", "J2")})
    monkeypatch.setattr(handoff, "_external", lambda *a: dict(**release, test_only=False))
    monkeypatch.setattr(guard, "SOURCE", paths["planner"])
    monkeypatch.setattr(round_service.os, "access", lambda *a: False)
    monkeypatch.setattr(round_service.integrity, "_detect_npu", lambda: "设备")
    monkeypatch.setattr(round_service.integrity, "_detect_cann", lambda: "8.5.2")
    # 只替代账号间通信，预检在合成面板上执行原有的全部检查。
    def preflight(self, catalog, truth):
        round_jobs.preflight_inputs(paths, catalog["views"], truth)
    monkeypatch.setattr(judge.Client, "preflight", preflight)
    return record, args, paths, graph


def test_preflight_reconstructs_release_and_rejects_test_package(prepared_service, monkeypatch):
    record, args, paths, graph = prepared_service
    assert round_service._prepare(record, args).tune == graph
    with pytest.raises(schema.Blocked):
        round_service._prepare(dict(record, study_sha256="0"*64), args)
    with pytest.raises(schema.Blocked):
        round_service._prepare(dict(record, site=dict(record["site"], runtime=[str(paths["state"])])), args)
    monkeypatch.setattr(handoff, "_external", lambda *a: dict(test_only=True))
    with pytest.raises(schema.Blocked, match="验收包"):
        round_service._prepare(record, args)


@pytest.mark.parametrize("issue", ["目录缺失", "空目录", "缺一期", "内容改变", "重签错期", "错摘要", "错训练标签",
                                   "重签空真值", "重签空监督", "重签排除人数", "重签排除正例"])
def test_missing_materials_stop_before_allocation(prepared_service, monkeypatch, issue):
    from test_m9_development_views import snapshot_digest

    record, args, paths, _ = prepared_service
    panel, vault = paths["truth"] / "J2", paths["vault"] / "J2"
    if issue in ("目录缺失", "空目录"):
        paths["truth"].rename(paths["truth"].with_name("staged"))
        if issue == "空目录":
            paths["truth"].mkdir()
    elif issue == "缺一期":
        vault.rename(vault.with_name("staged"))
    elif issue == "内容改变":
        (vault / "test_labels.parquet").write_bytes(b"changed")
    elif issue in ("重签空真值", "重签空监督"):
        target = vault / "test_labels.parquet" if issue == "重签空真值" else panel / "labels.parquet"
        target.write_bytes(b"")
        record["truth_sha256"]["J2"] = snapshot_digest(panel, vault)
    elif issue in ("重签错期", "重签排除人数", "重签排除正例"):
        meta = schema.read(panel / "meta.json")
        if issue == "重签错期":
            meta["tasks"][0]["label_end"] -= 1
        else:
            field = "excluded" if issue == "重签排除人数" else "excluded_positives"
            meta["tasks"][0]["eval_users"][field] = 1
        schema.save(panel / "meta.json", meta, replace=True)
        record["truth_sha256"]["J2"] = snapshot_digest(panel, vault)
    elif issue == "错训练标签":
        (paths["views"] / "R17" / "labels.parquet").write_bytes(b"changed")
    else:
        record["truth_sha256"]["J1"] = "f"*64
    monkeypatch.setattr(round_jobs, "execute", lambda *a: pytest.fail("03§4：材料未齐不应启动"))
    with pytest.raises(schema.Blocked) as refused:
        round_service.advance(record, args)
    assert refused.value.code == "PREMISE_FAILED"
    assert not list(paths["state"].iterdir()) and not list(paths["inbox"].iterdir())


@pytest.mark.parametrize("issue", ["成功", "空回执", "卡数", "超时", "型号", "版本", "过期", "旧账", "无请求目录"])
def test_preflight_never_issues_or_registers(prepared_service, monkeypatch, issue):
    from pathlib import Path
    record, args, paths, graph = prepared_service
    args.preflight = True
    calls = []
    if issue == "旧账":
        (paths["work"] / "tune.json").touch()
    if issue == "无请求目录":
        paths["work"].rmdir()

    def run(box, cmd, req, root):
        assert not req.panels and req.recipe is None and req.model is None
        assert req.out.parent == paths["state"] and req.out.is_dir() and root == paths["code"]
        assert not any(str(path) in cmd for path in (paths["truth"], paths["vault"], args.key, args.authority, args.eval_socket))
        assert cmd[1] == "-IB" and cmd[-3:-1] == ["/dev", "0" if box.devices else "cpu"]
        assert Path(cmd[-1]).parent == req.out
        calls.append(box.devices)
        if box.devices:
            if issue in ("卡数", "超时", "空回执"):
                return SimpleNamespace(returncode={"卡数": 11, "超时": 124, "空回执": 0}[issue])
            if issue == "过期":
                record["expires"] = 0
            receipt = dict(slot=0, npu="其他" if issue == "型号" else "设备",
                           cann="8.5.0" if issue == "版本" else "8.5.2")
        else:
            receipt = dict(slot=None, npu=None, cann=None)
        Path(cmd[-1]).write_bytes(core.canonical(receipt))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(Sandbox, "run", run)
    monkeypatch.setattr(round_jobs, "execute", lambda *a: pytest.fail("03§4：预检不得启动试验"))
    if issue == "成功":
        result = round_service.advance(record, args)
        assert result == dict(state="preflight_passed", round_id=record["round_id"], slot=0,
                              max_card_hours=record["max_card_hours"], study_sha256=graph["study_sha256"],
                              training_authorized=False)
        assert calls == [0, 1]
    else:
        with pytest.raises((schema.Blocked, core.LaunchError)) as failed:
            round_service.advance(record, args)
        if issue in ("卡数", "超时"):
            assert failed.value.code == {"卡数": "RESOURCE_LIMIT_EXCEEDED", "超时": "TIMEOUT"}[issue]
        assert calls == ([] if issue in ("旧账", "无请求目录") else [0, 1])
    assert not list(paths["state"].iterdir()) and not list(paths["inbox"].iterdir())


def test_normal_mode_checks_before_allocation_and_registration(prepared_service, monkeypatch):
    record, args, paths, graph = prepared_service
    fail = True

    def probe(box, *args, **kwargs):
        if box.devices and fail:
            raise core.LaunchError("03§1.1：单卡不可用")

    monkeypatch.setattr(Sandbox, "probe", probe)
    with pytest.raises(core.LaunchError, match="单卡不可用"):
        round_service.advance(record, args)
    assert not list(paths["state"].iterdir()) and not list(paths["inbox"].iterdir())
    fail = False
    assert round_service.advance(record, args) == dict(state="awaiting_tune")
    permit = schema.read(paths["inbox"] / "allocation.json")
    schema.save(paths["work"] / "tune.json", handoff._request("tune", permit, graph, None))
    fail = True
    with pytest.raises(core.LaunchError, match="单卡不可用"):
        round_service.advance(record, args)
    assert all([p.name for p in paths[k].iterdir()] == ["allocation.json"] for k in ("inbox", "state"))
    (paths["state"] / "allocation.json").unlink()
    with pytest.raises(schema.Blocked, match="独立额度原件缺失"):
        round_service.advance(record, args)


def test_preflight_cli_still_checks_approval(monkeypatch, tmp_path, capsys):
    import json
    import sys
    calls = []
    monkeypatch.setattr(sys, "argv", ["service", "--preflight", "--key", str(tmp_path / "key"),
                                     "--approval", str(tmp_path / "approval"),
                                     "--authority", str(tmp_path / "proof"), "--issuer-uid", "600",
                                     "--eval-uid", "601", "--eval-socket", str(tmp_path / "judge")])
    monkeypatch.setattr(service.os, "geteuid", lambda: 12345)
    monkeypatch.setattr(service, "sys", SimpleNamespace(argv=sys.argv, flags=SimpleNamespace(isolated=True),
                                                       modules={}, path=[], stderr=sys.stderr))
    def verify(*args):
        calls.append("验签")
        return dict(paths={"planner": str(tmp_path)}, planner_sha256="a"*64)

    monkeypatch.setattr(service, "verify", verify)
    monkeypatch.setattr(service, "planner", lambda *a: calls.append("计划"))
    monkeypatch.setattr(round_service, "advance", lambda rec, args: calls.append(args.preflight) or {})
    assert service.main() == 0 and calls == ["验签", "计划", True]
    capsys.readouterr()

    def refuse(*args):
        raise core.LaunchError(f"00§5：拒绝来件 {tmp_path}")

    monkeypatch.setattr(service, "verify", refuse)
    assert service.main() == 2 and calls == ["验签", "计划", True]
    page = capsys.readouterr()
    assert json.loads(page.out) == dict(state="blocked", code="POLICY_BLOCKED", training_authorized=False)
    assert str(tmp_path) not in page.out and "00§5" in page.err
