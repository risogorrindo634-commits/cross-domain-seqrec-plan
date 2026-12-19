"""00§5、03§4.2：独立首轮执行端。审批绑定唯一状态目录，先保留、后启动，无法对账就停。"""

from datetime import datetime, timezone
import hashlib
import math
import os
import stat
from pathlib import Path
import time
from types import SimpleNamespace

from launcher import checkpoint, core, intake, round_jobs, service
from launcher.sandbox import Sandbox
from panel_io import integrity
from rsi import first_round, guard, handoff, notes, study
from rsi.recorded import valid_hash
from rsi.schema import Blocked, canonical, digest, fields, file_hash, number, plain, read, require, save


def _prepare(record, args, *, station=None, authorization=None, training_only=False, device_scope=False):
    fields(record, "schema_version signature key_sha256 paths planner_sha256 site round_id max_card_hours "
                   "study_sha256 version env_id protected_version protected_sha256 expires memory_bytes "
                   "truth_sha256 acceptance_sha256")
    require(record["schema_version"] == "m9-independent-first-v1"
            and ((device_scope and training_only and record["expires"] is None)
                 or (not device_scope and number(record["expires"], integer=True) > time.time()))
            and number(record["memory_bytes"], integer=True) > 0, "00§5：审批过期或资源未核定")
    fields(record["paths"], "code planner trust evidence catalog views truth vault state inbox work acceptance")
    require(all(Path(p).is_absolute() for p in record["paths"].values()), "03§1：审批路径须为绝对路径")
    paths = {k: plain(Path(v)) for k, v in record["paths"].items()}
    site = record["site"]
    fields(site, "runtime bwrap bwrap_sha256 dev proc slot env seconds")
    cpu = station is not None and site["slot"] == "cpu"
    if not cpu:
        number(site["slot"], integer=True)
    number(site["seconds"], integer=True, minimum=1)
    require(all(Path(site[k]).parts == (os.sep, k) for k in ("dev", "proc"))
            and isinstance(site["runtime"], list) and site["runtime"], "03§1：运行时挂载不符")
    require(all(Path(p).is_absolute() and len(Path(p).parts) > 1 for p in [*site["runtime"], site["bwrap"]]),
            "03§1：禁止挂载根目录或相对路径")
    # 发行版常把顶层 lib 链到 usr 下。挂载目标保留解释器要求的原路径，隔离检查按真实路径。
    runtime = [Path(p).resolve(strict=True) for p in site["runtime"]]
    require(all(original == str(resolved) or Path(original).parts in ((os.sep, "lib"), (os.sep, "lib64"))
                for original, resolved in zip(site["runtime"], runtime, strict=True)),
            "03§1：未经批准的运行时路径别名")
    # 资源池只在调度端登记和评测。工作节点及清账操作不挂载评测服务。
    if training_only:
        require(station is not None and authorization and record["truth_sha256"] == {}
                and args.eval_socket is None and args.eval_uid is None,
                "00§4、01§8：训练内研究必须经 v2，禁止评测材料或接口")
    evaluating = not training_only and (station is None or (args.schedule and not args.close))
    guard.disjoint(*paths.values(), args.approval, args.key, args.authority,
                   *([args.eval_socket] if evaluating else []), *runtime)
    require(all(len(p.parts) > 1 and p.exists() and not os.access(p, os.W_OK) and p.parts[1] not in ("dev", "proc", "sys", "run")
                for p in runtime) and file_hash(Path(site["bwrap"])) == valid_hash(site["bwrap_sha256"]),
            "03§1：隔离程序或运行库不可信")
    require(paths["code"] == integrity.repo_root() and paths["planner"] == guard.SOURCE
            and all(not os.access(paths[k], os.W_OK) for k in ("views", "truth", "vault", "catalog", "evidence", "acceptance"))
            and file_hash(paths["acceptance"]) == valid_hash(record["acceptance_sha256"]),
            "00§5：安装、验收或冻结材料不符")
    acceptance = read(paths["acceptance"])
    required = dict(env_id=record["env_id"], protected_sha256=record["protected_sha256"],
                    study_sha256=record["study_sha256"], isolation=True, canaries=True,
                    reproducibility=True, exclusive_slot=site["slot"])
    if station is not None:
        required = station
        require(paths["acceptance"].stat().st_uid == 0 and paths["acceptance"].stat().st_nlink == 1,
                "03§3：验收须由独立部署方只读投递")
    require(canonical(acceptance) == canonical(required),
            "03§3、§5：缺少独立隔离、金丝雀、复现与资源验收")
    release = handoff._external(paths["code"], paths["trust"])
    npu, cann = (None, None) if cpu else (integrity._detect_npu(), integrity._detect_cann())
    require(not release["test_only"] and (cpu or (npu and cann)),
            "00§5、03§2：验收包、无卡或未知 CANN 不能运行正式首轮")
    permit = dict(schema_version="m9-allocation-v1", scope="development", include_vq=False,
                  authorization_sha256=authorization or digest(record), **{k: record[k] for k in (
                      "version", "env_id", "protected_version", "protected_sha256",
                      "round_id", "study_sha256", "max_card_hours")})
    handoff._check_allocation(permit, release)
    settings = dict(code=paths["code"], views=paths["views"], round_id=permit["round_id"],
                    max_card_hours=permit["max_card_hours"], evidence=first_round._document(paths["evidence"]),
                    catalog=first_round._document(paths["catalog"]))
    if training_only:
        from launcher import pwm_training
        graph = pwm_training.build(**settings)
        handoff._request("pwm_train", permit, graph, None)
    else:
        graph = study.build(**settings)
        handoff._request("tune", permit, graph, None)
        anchors = [row["anchor"] for row in settings["catalog"]["views"][-2:]]
        require(set(record["truth_sha256"]) == set(anchors) and all(
            valid_hash(record["truth_sha256"][a])
            for a in anchors), "01§10：评测端两期真值快照不符")
    # 00§4：任何可遍历的真值目录都拒绝，避免执行账号同时持有回执密钥和评测数据。
    require(not service.visible_truth(paths), "00§4：执行账号可访问评测材料", "POLICY_BLOCKED")
    from launcher.judge import Client
    judge = None
    if evaluating:
        judge = Client(args.eval_socket, args.eval_uid, permit["authorization_sha256"], record["expires"])
        judge.preflight(settings["catalog"], record["truth_sha256"])
    state, inbox = paths["state"], paths["inbox"]
    require(paths["work"].is_dir() and not os.access(paths["work"], os.W_OK)
            and all(p.is_dir() and p.stat().st_uid == os.geteuid() and not os.access(p.parent, os.W_OK)
                for p in (state, inbox))
            and not state.stat().st_mode & 0o077 and not inbox.stat().st_mode & 0o022,
            "00§5：账本、请求或投递目录权限不符")
    return SimpleNamespace(record=record, paths=paths, key=args.key, judge=judge, permit=permit, settings=settings, tune=graph,
                           npu=npu, cann=cann, training_only=training_only, device_scope=device_scope)


def _signed(ctx, name, body, *, exclusive=False):
    path = ctx.paths["state"] / (name + ".json")
    record = dict(body=body, approval=ctx.permit["authorization_sha256"])
    record["signature"] = core.sign(record, core.read_key(ctx.key))
    require(not exclusive or not path.exists(), "03§4.2：已登记或中断，禁止重试", "DUPLICATE")
    save(path, record)
    checkpoint.sync_dir(path.parent)
    return digest(record)


def _publish(ctx, name, value):
    _signed(ctx, name, value)
    intake._publish(ctx.paths["inbox"] / (name + ".json"), value)


def _match(work, stage, expected):
    """03§1：来自宿主的文件不可信。只读固定名称、单链接、长度受限的规范请求。"""
    data = canonical(expected) + b"\n"
    directory = os.open(work, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd = os.open(stage + ".json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, "rb") as file:
            info = os.fstat(fd)
            require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size == len(data)
                    and file.read(len(data) + 1) == data, "03§4：请求与审批重建结果不符")
    except OSError as exc:
        raise Blocked("03§1：请求文件不可读或含别名") from exc
    finally:
        os.close(directory)


def _alive(ctx):
    if getattr(ctx, "device_scope", False) and ctx.record["expires"] is None:
        # 已验签的指定设备任务没有累计截止日。实际训练仍受独占租约和单次时限的双重限制。
        return ctx.record["site"]["seconds"]
    remaining = int(ctx.record["expires"] - time.time())
    require(remaining > 0, "00§5：已过批准期限", "POLICY_BLOCKED")
    return remaining


def _check_site(ctx):
    """03§1.1：验收文件是过去的快照。登记前确认当前的树和网络沙箱都能工作。"""
    site = ctx.record["site"]
    backend = getattr(ctx, "backend", None)
    for devices in ((0, 1) if backend is None else (int(backend == "npu"),)):
        seconds = min(_alive(ctx), site["seconds"])
        expiry = ctx.record["expires"]
        if expiry is None:
            expiry = ctx.lease_end if devices else int(time.time()) + seconds + 1
        box = Sandbox(site, devices, seconds, expiry)
        box.probe(ctx.paths["code"], ctx.paths["state"], npu=ctx.npu, cann=ctx.cann)
    _alive(ctx)


def _first(ctx):
    """00§5：首次投递要求新目录，不能将部分丢失的旧账误报为可启动。"""
    require(not any(ctx.paths["state"].iterdir()) and not any(ctx.paths["inbox"].iterdir())
            and not any(ctx.paths["work"].iterdir()), "03§4.2：首轮已有记录或在途请求", "DUPLICATE")
    _check_site(ctx)


def _run(ctx, graph, registration, *, settled_only=False):
    jobs = {j["fingerprint"]: j for j in graph["jobs"]}
    records, receipts, trials = {}, [], []
    hours = {"train": [], "predict": []}
    population = None
    for key, job in jobs.items():
        remaining = graph["max_card_hours"] - math.fsum(hours["train"] + hours["predict"])
        seconds = min(_alive(ctx), ctx.record["site"]["seconds"])
        if job["backend"] == "npu":
            seconds = min(seconds, int(remaining * 3600) - 1)
            require(seconds > 0, "03§4.2：剩余额度不足", "BUDGET_EXCEEDED")
        if not settled_only and (graph["nomination"] is None or job["phase"] != "tune"):
            _signed(ctx, "reserve-" + key, dict(job=job, registration=registration, seconds=seconds),
                    exclusive=True)
            log = round_jobs.execute(ctx, job, seconds)
            _signed(ctx, "settled-" + key, log, exclusive=True)
            require(log["exit_code"] == 0, "03§4.2：启动失败",
                    "TIMEOUT" if log["exit_code"] == 124 else "INFRA_ERROR")
        log, report = records[key] = round_jobs.inspect(ctx, job)
        require((ctx.paths["state"] / ("settled-" + key + ".json")).exists(), "03§4：缺少结算")
        _signed(ctx, "settled-" + key, log)
        cost = number(log["card_hours"])
        require((cost == 0 if job["backend"] == "cpu" else 0 < cost <= remaining),
                "03§4：实测卡时异常或超额", "BUDGET_EXCEEDED")
        hours[job["role"]].append(cost)
        parent = core.record_digest(records[job["model"]][0]) if job["model"] else None
        require([r["record_sha256"] for r in log["parents"]] == ([parent] if parent else []),
                "03§1.1：权重来源不符")
        receipt = core.record_digest(log)
        receipts.append(dict(fingerprint=key, record_sha256=receipt, parent_sha256=parent,
                             exit_code=log["exit_code"], card_hours=cost))
        if job["role"] == "train":
            current = round_jobs.population(report)
            population = population or current
            require(population == current, "04§3：训练或验证人群不一致")
            if job["phase"] == "tune":
                trials.append(dict(arm=job["arm"], seed=job["seed"], run_id=log["run_id"], record_sha256=receipt,
                                   population_sha256=current, recipe_sha256=job["recipe_sha256"],
                                   validation_sha256=report["val_split"]["sha256"], val_auc=report["metrics"]["val_auc"]))
    if graph["nomination"] is None:
        payload = dict(proposal_sha256=graph["proposal_sha256"], split="train_holdout", trials=trials,
                       anchor_end=ctx.settings["catalog"]["views"][-3]["feature_end"],
                       validation_sha256=trials[0]["validation_sha256"])
        study.build(**ctx.settings, reports=payload)
        return payload
    comparisons = []
    for q in graph["comparisons"]:
        _alive(ctx)
        key = q["request_sha256"]
        _signed(ctx, "query-" + key, dict(question=q, registration=registration), exclusive=True)
        result = round_jobs.evaluate(ctx, q, jobs, records)
        result_key = _signed(ctx, "comparison-" + key, dict(result=result, request_sha256=key), exclusive=True)
        preds = {side: [core.record_digest(records[p][0]) for p in ids] for side, ids in q["predictions"].items()}
        names = "mean_d_auc mean_d_ap sigma0 threshold verdict direction n_pairs expect delta".split()
        comparisons.append(dict(request_sha256=key, result_sha256=result_key, predictions=preds,
                                judgement={k: result["judgement"][k] for k in names}))
    usage = dict(trials=len(hours["train"]), predictions=len(hours["predict"]), queries=len(comparisons), pending=0,
                 train_card_hours=math.fsum(hours["train"]), predict_card_hours=math.fsum(hours["predict"]),
                 other_trials=0, other_predictions=0, other_queries=0, other_train_card_hours=0, other_predict_card_hours=0)
    packet = dict(schema_version="m9-feedback-v1", scope="development", profile="external", usage=usage,
                  env_id=ctx.record["env_id"], protected_sha256=ctx.record["protected_sha256"],
                  graph_sha256=graph["graph_sha256"], study_sha256=graph["study_sha256"],
                  registration_sha256=registration, written=datetime.now(timezone.utc).date().isoformat(),
                  jobs=receipts, comparisons=comparisons)
    notes.verify(graph, packet)
    return packet


def _step(ctx):
    inbox, work, state = (ctx.paths[k] for k in ("inbox", "work", "state"))
    if not (inbox / "allocation.json").exists():
        _first(ctx)
    else:
        require((state / "allocation.json").is_file(), "03§4.2：独立额度原件缺失", "DUPLICATE")
    _publish(ctx, "allocation", ctx.permit)
    graph, previous = ctx.tune, None
    for stage in ("tune", "study"):
        expected = handoff._request(stage, ctx.permit, graph, digest(previous) if previous else None)
        request = work / (stage + ".json")
        name = stage + "-response"
        response = inbox / (name + ".json")
        if stage == "tune":
            require(response.exists() or not (work / "study.json").exists(), "03§4：不得提前提交判定请求")
        if not request.exists():
            require(not response.exists() and not (state / (stage + ".json")).exists(), "03§4：原请求缺失")
            return dict(state="awaiting_" + stage)
        _match(work, stage, expected)
        if response.exists():
            result = first_round._document(response)
            require((state / (name + ".json")).exists() and (state / (stage + ".json")).exists(),
                    "03§4：缺少独立原件")
            _signed(ctx, stage, expected)
            _signed(ctx, name, result)
        else:
            # 先拒绝中断或丢失的原件。重放已完成阶段无需再申请设备。
            require(not (state / (stage + ".json")).exists(), "03§4.2：已登记或中断，禁止重试", "DUPLICATE")
            _check_site(ctx)
            registration = _signed(ctx, stage, expected, exclusive=True)
            try:
                payload = _run(ctx, graph, registration)
                if previous:
                    handoff._bind_records(ctx.tune, previous["payload"], payload)
                _alive(ctx)
                code = "DONE"
            except (Exception, SystemExit) as exc:
                code = exc.code if isinstance(exc, Blocked) else "INFRA_ERROR"
                _signed(ctx, stage + "-failure", dict(reason=str(exc), code=code))
                payload = None
            result = dict(schema_version="m9-response-v1", request_sha256=expected["request_sha256"], code=code,
                          payload=payload, payload_sha256=hashlib.sha256(canonical(payload) + b"\n").hexdigest())
            _publish(ctx, name, result)
        if result["code"] != "DONE":
            return dict(state="blocked", code=result["code"])
        if stage == "tune":
            previous = result
            graph = study.build(**ctx.settings, reports=result["payload"])
    return dict(state="delivered")


def advance(record, args):
    ctx = _prepare(record, args)
    with core.locked_directory(ctx.paths["state"], blocking=False):
        if getattr(args, "preflight", False):
            _first(ctx)
            return dict(state="preflight_passed", round_id=ctx.permit["round_id"],
                        study_sha256=ctx.permit["study_sha256"], slot=ctx.record["site"]["slot"],
                        max_card_hours=ctx.permit["max_card_hours"], training_authorized=False)
        return _step(ctx)
