"""03§4.2：独立账号在共享的受保护登记目录领单。仅持锁时做决策，训练在锁外进行。"""

from contextlib import contextmanager
from copy import copy
import fcntl
import hashlib
import math
import os
from pathlib import Path
import subprocess
import time

from launcher import checkpoint, core, device_pool, round_jobs, round_service as service
from rsi import continuous, first_round, notes, study
from rsi.schema import file_hash, canonical, decode, digest, fields, identifier, number, plain, read, require, save


def station(template, worker):
    """03§3：设备验收随安装版本复用，数据和预算另由本次签名绑定。"""
    return dict(host=worker["host"], exclusive_slot=worker["slot"], env_id=template["env_id"],
                protected_sha256=template["protected_sha256"], isolation=True, canaries=True,
                reproducibility=True, site_sha256=digest(template["site"]), memory_bytes=template["memory_bytes"])


def station_hash(template, worker):
    return hashlib.sha256(canonical(station(template, worker)) + b"\n").hexdigest()


def limits(record):
    """03§4.2：按签发的资源类别核验设备清单或原有限额。"""
    budget = record["budget"]
    pool = record.get("schema_version") == "m9-campaign-v2"
    devices = device_pool.active(budget)
    if devices:
        device_pool.binding(record)
    else:
        scope = " prior_rounds goal_sha256 classes_sha256" if pool else ""
        fields(budget, "budget_id rounds trials card_hours cards prior_trials prior_card_hours prior_queries"+scope)
        for name, limit in (("rounds", 20), ("cards", 16)):
            require(number(budget[name], integer=True, minimum=1) <= limit, "03§4.2：超出授权")
        require(number(budget["prior_card_hours"]) < number(budget["card_hours"]) <= 160
                and number(budget["prior_trials"], integer=True) < number(budget["trials"], integer=True),
                "03§4.2：额度无效或已耗尽")
        number(budget["prior_queries"], integer=True)
    workers = record["workers"]
    if pool:
        from rsi.recorded import valid_hash
        valid_hash(budget["goal_sha256"])
        valid_hash(budget["classes_sha256"])
        valid_hash(record["template"]["catalog_sha256"])
        if not devices:
            require(number(budget["prior_rounds"], integer=True) < budget["rounds"], "03§4.2：轮次已耗尽")
    require(isinstance(workers, list) and workers and (pool or len(workers) <= budget["cards"]),
            "03§4.2：工作进程超过批准的并发数")
    for worker in workers:
        fields(worker, "host slot acceptance acceptance_sha256 lease")
        if pool:
            require(isinstance(worker["host"], str) and worker["host"]
                    and Path(worker["acceptance"]).is_absolute()
                    and worker["acceptance_sha256"] == station_hash(record["template"], worker),
                    "03§3：验收身份不符")
            if worker["slot"] == "cpu":
                require(worker["lease"] is None, "03§4：CPU 不得绑定卡位租约")
                continue
            require(Path(worker["lease"]).is_absolute(), "03§4：缺少设备租约路径")
        number(worker["slot"], integer=True)
    cards = [w for w in workers if w["slot"] != "cpu"]
    if pool:
        require(len({w["acceptance"] for w in workers}) == len(workers), "03§3：验收文件重复")
        require(0 < len(cards) < len(workers) and workers[0]["slot"] == "cpu",
                "03§4：首项须为调度主机 CPU，另需候选卡位")
    require(len({(w["host"], w["slot"]) for w in workers}) == len(workers)
            and len({w["lease"] for w in cards}) == len(cards), "03§4：重复卡位或租约")
    template = record["template"]
    if pool:
        from launcher import pwm_training
        pwm_training.check_scope(record)
    require(0 < number(template["max_card_hours"]) and (devices or template["max_card_hours"] <= budget["card_hours"])
            and Path(record["paths"]["state"]).name == identifier(budget["budget_id"]),
            "03§4.2：单轮上限或账本编号不符")


def prepare(record, args):
    """00§5：外层审批已由入口验签。各节点共用全部材料，只替换签过的卡位与验收文件。"""
    fields(record, "schema_version signature key_sha256 planner_sha256 paths template budget workers")
    require(record["schema_version"] in ("m9-campaign-v1", "m9-campaign-v2"), "00§5：连续任务版本错误")
    limits(record)
    workers, budget, template = record["workers"], record["budget"], record["template"]
    selected = [w for w in workers if (w["host"], w["slot"]) == (os.uname().nodename, args.slot)]
    require(len(selected) == 1, "03§4：本机卡位不在审批范围")
    worker = selected[0]
    pool = record["schema_version"] == "m9-campaign-v2"
    if getattr(args, "wait_seconds", 0):
        from launcher.service import wait_for
        wait_for(Path(worker["acceptance" if pool else "lease"]), args.deadline, expires=template["expires"])
    first = dict(template, schema_version="m9-independent-first-v1",
                 paths=dict(record["paths"], acceptance=worker["acceptance"]),
                 site=dict(template["site"], slot=worker["slot"]), acceptance_sha256=worker["acceptance_sha256"],
                 **{k: record[k] for k in ("signature", "key_sha256", "planner_sha256")})
    if pool:
        require(first.pop("catalog_sha256") == file_hash(Path(first["paths"]["catalog"])),
                "01§10：数据目录清单与授权不符")
    pilot = first.pop("training_only", None) is not None
    require(not pilot or pool, "00§4：训练内研究仅限 v2")
    ctx = service._prepare(first, args, authorization=digest(record),
                           station=station(template, worker) if pool else None, training_only=pilot,
                           device_scope=device_pool.active(budget))
    if pool:
        ctx.backend = "cpu" if args.slot == "cpu" else "npu"
        ctx.workers = workers
        ctx.pin = args.authority
    ctx.worker, ctx.budget = worker, budget
    return ctx


def idle(ctx):
    """03§4：外部调度器负责独占，独立端再次检查租约、计算进程及利用率。"""
    w = ctx.worker
    require(Path(w["lease"]).is_absolute(), "03§4：租约路径必须为绝对路径")
    path = plain(Path(w["lease"]))
    if hasattr(ctx, "backend") and not os.path.lexists(path):
        return False
    require(path.stat().st_uid != os.geteuid() and not os.access(path, os.W_OK)
            and path.stat().st_nlink == 1, "03§4：需要外部只读租约")
    expected = dict(host=w["host"], slot=w["slot"], exclusive=True, expires=ctx.record["expires"],
                    authorization_sha256=ctx.permit["authorization_sha256"])
    lease = read(path)
    if hasattr(ctx, "backend"):
        expected["mapping_checked"] = True
        expected["expires"] = number(lease["expires"], integer=True)
        require(getattr(ctx, "device_scope", False) or expected["expires"] <= ctx.record["expires"],
                "03§4：租约超出批准期限")
        ctx.lease_end = expected["expires"]
    require(canonical(lease) == canonical(expected), "03§4：没有本次授权的独占租约")
    if hasattr(ctx, "backend") and ctx.lease_end <= time.time():
        return False
    service._alive(ctx)
    for kind, marker in (("proc-mem", "No process in device"), ("usages", "Aicore Usage Rate")):
        result = subprocess.run(["npu-smi", "info", "-t", kind, "-i", str(w["slot"])],
                                capture_output=True, text=True, timeout=10, check=True)
        lines = [line.strip() for line in result.stdout.splitlines() if marker in line]
        if len(lines) != 1 or (kind == "usages" and lines[0].split(":")[-1].strip() != "0"):
            return False
    return True


def _new(ctx):
    b = ctx.budget
    pilot = getattr(ctx, "training_only", False)
    if pilot:
        from launcher import pwm_training
        proposal = pwm_training.proposal(ctx.paths["code"], b)
        graph = pwm_training.batch(ctx, 0)
    else:
        proposal, graph = continuous.propose(ctx.paths["code"], []), ctx.tune
    return dict(budget=b, phase="pwm_train" if pilot else "tune", history=[], pending={}, done={}, stop=None,
                hours=b["prior_card_hours"], trials=b["prior_trials"], queries=b["prior_queries"],
                round_hours=0, graph=graph, proposal=proposal)


@contextmanager
def ledger(ctx, *, single=False):
    """03§4.2：要求同一受保护共享目录、跨主机文件锁和原子替换。缺账不重建。"""
    state = ctx.paths["state"]
    path = state / "campaign.json"
    lock = state / "campaign.lock"
    # v2 的追加链和快照由签名前滚记录保护，旧账继续使用原来的校验规则。
    with lock.open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | (fcntl.LOCK_NB if single else 0))
        handle.seek(0)
        secret = core.read_key(ctx.key)
        approval = ctx.permit["authorization_sha256"]
        head = approval
        seq = 0
        intent = read(path.with_suffix(".next")) if single and os.path.lexists(path.with_suffix(".next")) else None
        require(intent is None or core.valid_signature(intent, secret), "03§4.2：前滚记录签名不符")
        while True:
            if intent is not None and handle.tell() == intent["offset"]:
                require(intent["event"]["previous"] == head and intent["event"]["seq"] == seq+1,
                        "03§4.2：前滚链前缀不符")
                checkpoint.recover(path, handle, approval, secret, intent)
                handle.seek(intent["offset"])
                intent = None
            line = handle.readline()
            if not line:
                require(intent is None, "03§4.2：历史链缺失，禁止前滚")
                break
            seq += 1
            event = decode(line)
            require(event["seq"] == seq and event["previous"] == head
                    and core.valid_signature(event, secret),
                    "03§4.2：预算链签名或顺序异常")
            head = digest(event)
        if not path.exists():
            require(not seq and set(state.iterdir()) == {lock}
                    and not any(ctx.paths["inbox"].iterdir()) and not any(ctx.paths["work"].iterdir()),
                    "03§4.2：账本缺失或已有其他任务", "DUPLICATE")
            book = _new(ctx)
        else:
            doc = read(path)
            require(seq and event["snapshot"] == digest(doc) and doc["approval"] == approval
                    and core.valid_signature(doc, secret)
                    and doc["body"]["budget"] == ctx.budget, "03§4.2：常设审批或账本变化")
            book = doc["body"]
        before = digest(book) if path.exists() else None

        def commit():
            nonlocal seq, head, before, snapshot, offset
            # v2 仅调度主机持有写锁。完整历史只在恢复时核对，追加前检查快照未回退。
            after = digest(book)
            if before != after:
                if single and seq:
                    require(digest(read(path)) == snapshot and os.fstat(handle.fileno()).st_size == offset,
                            "03§4.2：运行中的账本被替换")
                doc = dict(approval=approval, body=book)
                doc["signature"] = core.sign(doc, secret)
                next_snapshot = digest(doc)
                event = dict(seq=seq+1, previous=head, snapshot=next_snapshot, written_at=time.time(),
                             trials=book["trials"], hours=book["hours"], queries=book["queries"],
                             pending=sorted(book["pending"]), stop=book["stop"])
                event["signature"] = core.sign(event, secret)
                if single:
                    checkpoint.prepare(path, handle, event, doc, snapshot, secret)
                handle.write(canonical(event)+b"\n")
                handle.flush()
                os.fsync(handle)
                save(path, doc, replace=True)
                if single:
                    checkpoint.finish(path)
                else:
                    checkpoint.sync_dir(state)
                seq, head, before = seq+1, digest(event), after
                snapshot, offset = next_snapshot, handle.tell()

        snapshot, offset = (event["snapshot"] if seq else None), handle.tell()
        if single:
            yield book, commit
        else:
            try:
                yield book
            except (Exception, SystemExit) as exc:
                book["stop"] = getattr(exc, "code", "INFRA_ERROR")
                raise
            finally:
                commit()


def _publish_round(ctx, book):
    """重读全部已签原件（包括首次树训练与推理），不允许重启其中任何任务。"""
    graph = book["graph"]
    ctx.pair = book["proposal"]["pair"]
    if hasattr(ctx, "backend"):
        # 缓存只存在于这一批已封存回执的复验中。启动、预测和下次结算都重新核对。
        ctx = copy(ctx)
        ctx.checked_views = {}
    if getattr(ctx, "training_only", False):
        from launcher import pwm_training
        pwm_training.publish(ctx, book)
        return
    packet = service._run(ctx, graph, book["registration"], settled_only=True)
    if book["phase"] == "tune":
        book["base"] = study.build(**ctx.settings, reports=packet)
        book["graph"] = book["base"]
        book["phase"] = "study"
        del book["registration"]
        return
    rows = notes.verify(graph, packet)
    history = book["history"]
    parent = next((r for r in history if r["graph"] == book["proposal"]["parent"]), None)
    jobs = [j for j in graph["jobs"] if j["backend"] == "npu"]
    own = math.fsum(book["done"][j["fingerprint"]]["cost"] for j in jobs)
    # 分别登记两种网络。控制臂只是消融，下一轮两臂都继承所选主臂的研究依据。
    arms = {}
    for arm in first_round.NETWORKS:
        costs = [book["done"][j["fingerprint"]]["cost"] for j in jobs if j["arm"] == arm]
        ancestor = parent["arms"][first_round.NETWORKS[0]] if parent else {}
        arms[arm] = dict(trials=3, hours=math.fsum(costs),
                         lineage_trials=3 + ancestor.get("lineage_trials", 0),
                         lineage_hours=math.fsum(costs) + ancestor.get("lineage_hours", 0))
    item = dict(arms=arms, graph=graph["graph_sha256"], proposal=book["proposal"], feedback=digest(packet),
                floor=continuous.summarize(rows), own_trials=6, own_hours=own,
                lineage_trials=6 + (parent["lineage_trials"] if parent else 0),
                lineage_hours=own + (parent["lineage_hours"] if parent else 0),
                trials=book["trials"], hours=book["hours"], queries=book["queries"])
    if hasattr(ctx, "backend"):
        ablation = [r for r in rows if r["reference"] == first_round.NETWORKS[1]]
        require(len({r["panel"] for r in ablation}) == len(ablation) == 2, "04§3：缺少跨期专家消融")
        item["moe_floor"] = min(r["judgement"]["mean_d_auc"] for r in ablation)
    history.append(item)
    book["stop"] = continuous.stop(history, ctx.budget["rounds"] - ctx.budget.get("prior_rounds", 0))
    service._publish(ctx, "round-" + str(len(history)), dict(packet=packet, summary=item,
                     budget_id=ctx.budget["budget_id"], promoted=False))
    if not book["stop"]:
        proposal = continuous.propose(ctx.paths["code"], history)
        if not proposal:
            book["stop"] = "space_exhausted"
            return
        inputs = first_round.propose(**ctx.settings)["inputs"]
        book.update(proposal=proposal, round_hours=0,
                    graph=continuous.rebuild(book["base"], proposal, len(history)+1, inputs))
        del book["registration"]


def claim(ctx, book):
    """训练名额先扣，卡时按超时上界预留。失败、中断或失联均不退还未核销额度。"""
    b, pending = ctx.budget, book["pending"]
    if any(r["deadline"] < time.time() for r in pending.values()):
        book["stop"] = "unsettled"
    if book["stop"]:
        return None
    service._alive(ctx)
    graph = book["graph"]
    pilot = getattr(ctx, "training_only", False)
    if pilot:
        from launcher import pwm_training
        pwm_training.check_book(ctx, book)
    devices = device_pool.active(b)
    if devices:
        require(pilot and getattr(ctx, "device_scope", False) and not graph["comparisons"],
                "03§4.2：设备授权不得转为评测")
    if "registration" not in book:
        needed = len(graph["jobs"]) if pilot else (30 if book["phase"] == "tune" else 6)
        if not devices and (book["trials"] + needed > b["trials"]
                            or min(b["card_hours"] - book["hours"], graph["max_card_hours"]) * 3600 < 2):
            book["stop"] = "budget"
            return None
        book["registration"] = service._signed(ctx, "register-" + graph["graph_sha256"],
            dict(graph=graph, proposal=book["proposal"], budget=b), exclusive=True)
    waiting = [j for j in graph["jobs"] if j["fingerprint"] not in book["done"]
               and j["fingerprint"] not in pending]
    if not waiting and not pending:
        book["queries"] += len(graph["comparisons"])
        _publish_round(ctx, book)
        return None
    backend = getattr(ctx, "backend", None)
    occupied = sum(r["job"]["backend"] == "npu" for r in pending.values()) if backend else len(pending)
    if ((backend != "cpu" and occupied >= b["cards"])
            or any(r["worker"] == ctx.worker for r in pending.values())):
        return None
    # 预测只依赖本模型的成功结算。旧审批仍遵循原来的整批屏障。
    for job in waiting:
        if backend:
            if job["backend"] != backend or (job["model"] and job["model"] not in book["done"]):
                continue
        elif job["role"] == "predict" and any(j["role"] == "train" and j["fingerprint"] not in book["done"]
                                             for j in graph["jobs"]):
            continue
        seconds = min(service._alive(ctx), ctx.record["site"]["seconds"])
        if job["backend"] == "npu" and not devices:
            left = min(b["card_hours"] - book["hours"], graph["max_card_hours"] - book["round_hours"])
            seconds = min(seconds, math.floor((left - math.fsum(r["reserve"] for r in pending.values()))*3600)-1)
            if seconds <= 0:
                if not pending:
                    book["stop"] = "budget"
                return None
        if job["role"] == "train":
            if not devices and book["trials"] >= b["trials"]:
                book["stop"] = "budget"
                return None
            book["trials"] += 1
        key = job["fingerprint"]
        reservation = dict(job=job, worker=ctx.worker, registration=book["registration"], seconds=seconds,
                           reserve=(seconds+1)/3600 if job["backend"] == "npu" else 0,
                           deadline=time.time()+seconds+300)
        if backend:
            reservation["ticket"] = ctx.ticket
            reservation["dispatch_until"] = time.time()+60
            book.setdefault("used", {})[ctx.ticket] = key
        else:
            service._signed(ctx, "reserve-"+key, reservation, exclusive=True)
        pending[key] = reservation
        ctx.pair = book["proposal"]["pair"]
        return reservation
    return None


def settle(ctx, book, reservation, log):
    key = reservation["job"]["fingerprint"]
    require(book["pending"].get(key) == reservation and reservation["worker"] == ctx.worker,
            "03§4.2：重复或跨卡结算", "DUPLICATE")
    service._signed(ctx, "settled-"+key, log, exclusive=True)
    cost = number(log["card_hours"])
    book["done"][key] = dict(cost=cost, receipt=core.record_digest(log), exit_code=log["exit_code"])
    book["hours"] = math.fsum([book["hours"], cost])
    book["round_hours"] = math.fsum([book["round_hours"], cost])
    del book["pending"][key]
    if log["exit_code"] != 0:
        book["stop"] = "failed"
    if not (0 < cost <= reservation["reserve"] if reservation["reserve"] else cost == 0):
        book["stop"] = "accounting_error"


def run(record, args):
    """每个获准卡位一个常驻进程。进程间只交换受保护的签名账目，不执行外部命令或配方。"""
    ctx = prepare(record, args)
    if hasattr(ctx, "backend"):
        from launcher import dispatch
        return dispatch.run(ctx, args)
    if not idle(ctx):
        return dict(state="blocked", code="RESOURCE_LIMIT_EXCEEDED", training_authorized=False)
    if args.preflight:
        service._check_site(ctx)
        return dict(state="preflight_passed", training_authorized=False)
    # 先初始化全局账本，避免将另一个节点的探针临时目录错认成历史任务。
    with ledger(ctx) as book:
        if book["stop"]:
            return _status(book)
    name = digest([ctx.worker["host"], ctx.worker["slot"]])
    with (ctx.paths["state"] / ("worker-" + name)).open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _drive(ctx)


def _status(book):
    return dict(state="stopped" if book["stop"] in (
        "development_target", "plateau", "round_limit", "space_exhausted", "budget") else "blocked",
        reason=book["stop"], trials=book["trials"], card_hours=book["hours"],
        pending=len(book["pending"]), rounds=len(book["history"])+book["budget"].get("prior_rounds", 0), queries=book["queries"],
        promoted=False)


def _drive(ctx):
    try:
        service._check_site(ctx)
    except (Exception, SystemExit) as exc:
        with ledger(ctx) as book:
            book["stop"] = getattr(exc, "code", "INFRA_ERROR")
        raise
    while True:
        with ledger(ctx) as book:
            reservation = claim(ctx, book)
            if book["stop"]:
                return _status(book)
        if not reservation:
            time.sleep(2)
            continue
        try:
            job = reservation["job"]
            if job["backend"] == "npu":
                require(idle(ctx), "03§4：独占设备已占用", "RESOURCE_LIMIT_EXCEEDED")
            # 其他卡预检或执行失败后，不再启动已经领取但尚未执行的任务。
            with ledger(ctx) as book:
                if book["stop"]:
                    return _status(book)
                service._alive(ctx)
            log = round_jobs.execute(ctx, job, reservation["seconds"])
            with ledger(ctx) as book:
                settle(ctx, book, reservation, log)
        except (Exception, SystemExit) as exc:
            with ledger(ctx) as book:
                book["stop"] = getattr(exc, "code", "INFRA_ERROR")
            raise
