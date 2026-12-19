"""00§4–5：准备端冻结草案，独立签发端核对复核摘要或五窗负责人采纳记录。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import time

from launcher import core, device_pool, service


def _trusted(path):
    """部署方用受保护的系统目录投递配置与复核摘要，不接受准备账号自己制作的确认。"""
    info = path.lstat()
    if (path != path.resolve() or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or info.st_uid != 0 or info.st_mode & 0o022 or os.access(path, os.W_OK)
            or any(p.stat().st_uid != 0 or p.stat().st_mode & 0o022 for p in path.parents)):
        raise core.LaunchError("00§5：配置和复核确认须由独立系统目录只读投递")
    return path.read_bytes()


def _valid_time(draft):
    """03§4.2：无限期仅来自已核实的新设备授权，旧授权缺期限一律拒绝。"""
    if device_pool.active(draft.get("budget", {})):
        device_pool.binding(draft)
        return True
    expires = draft.get("template", draft)["expires"]
    return type(expires) is int and time.time() < expires


def _confirmation(raw, draft):
    """00§5.3：只读投递人核对负责人身份和合入树。准备、签发分别核对同一份材料。"""
    from panel_io import integrity

    stamp = core.record_digest(draft)
    if raw == (stamp + "\n").encode():
        return "reviewed"
    # 常规独立复核仍只接受原文。绝不从缺件、超时、命令行开关或草案自身推断负责人采纳。
    if (not raw.startswith(b"{") or draft.get("schema_version") != "m9-campaign-v2"
            or not service.training_only(draft)):
        return None
    try:
        value = json.loads(raw)
        t = draft["template"]
        if (type(value) is not dict or set(value) != {
                "schema_version", "owner_id", "accepted_at", "base", "commit", "tree", "evidence_sha256",
                "contract_set", "env_id", "protected_sha256", "catalog_sha256", "draft_sha256"}
                or raw != core.canonical(value) + b"\n"
                or value["schema_version"] != "m9-owner-yambda-v1"
                or type(value["owner_id"]) is not int or value["owner_id"] <= 0
                or type(value["accepted_at"]) is not int or not 0 < value["accepted_at"] <= time.time()
                or not _valid_time(draft)
                or value["base"] == value["commit"]
                or not all(re.fullmatch("[0-9a-f]{40}", value[k]) for k in ("base", "commit", "tree"))
                or not re.fullmatch("[0-9a-f]{64}", value["evidence_sha256"])
                or value["draft_sha256"] != stamp or value["contract_set"] != integrity.TARGET_CONTRACT_SET
                or t["truth_sha256"] != {} or any(value[k] != t[k] for k in (
                    "env_id", "protected_sha256", "catalog_sha256"))):
            return None
        # 版本目录只有短前缀。必须回到经过正式预检的安装记录核对完整提交。
        root = integrity.repo_root()
        marker = json.loads((root / ".installed.json").read_bytes())
        if (str(root) == draft["paths"]["code"] and marker["kind"] == "code" and marker["profile"] == "release"
                and marker["release_profile"] == "external" and marker["version"] == t["version"]
                and marker["env_id"] == value["env_id"] and marker["commit"] == value["commit"]):
            return "owner_adopted"
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return None


def _publish(path, value):
    """审批仅在内容和最终权限均准备好后可见，同一地址不能换批次。"""
    raw = core.canonical(value) + b"\n"
    if path != path.resolve():
        raise core.LaunchError("00§5：投递路径不得含别名")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        src = Path(tmp) / "sealed"
        with src.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fchmod(stream.fileno(), 0o440)
            os.fsync(stream.fileno())
        with core.locked_directory(path.parent) as fd:
            if path.exists():
                if not (path.is_file() and path.stat().st_nlink == 1 and path.read_bytes() == raw):
                    raise core.LaunchError("03§4.2：已投递的内容不同，禁止覆盖")
            else:
                # 父目录仅投递账号可写。直接改名避免读者在短暂双链接期间拒绝合法审批。
                src.rename(path)
                os.fsync(fd)


def _draft(spec, out, *, deadline=0):
    from launcher import campaign, freeze
    from panel_io import integrity
    from rsi import guard, handoff
    from rsi.recorded import valid_hash
    from rsi.schema import digest, fields, file_hash, identifier, number, plain, read, require

    devices = spec["schema_version"] == device_pool.INTAKE
    fields(spec, "schema_version source anchors paths planner_sha256 key_sha256 workers template "
           + ("series_id closing" if devices else "budget"))
    fields(spec["paths"], "code planner trust state inbox work")
    pilot = service.training_only(spec)
    require(not devices or pilot, "00§5.3：设备清单只适用于五窗训练")
    fields(spec["template"], "round_id memory_bytes site" + ("" if devices else " max_card_hours expires")
           + (" training_only" if pilot else ""))
    fields(spec["template"]["site"], "runtime bwrap bwrap_sha256 dev proc env seconds")
    pool = devices or spec["schema_version"] == "m9-intake-v2"
    require(pool or spec["schema_version"] == "m9-intake-v1", "00§5：准备计划版本不符")
    paths = {k: plain(Path(v)) for k, v in spec["paths"].items()}
    source = spec["source"]
    guard.disjoint(*freeze.sources(source).values(), out, *paths.values())
    require(paths["code"] == integrity.repo_root() and paths["planner"] == guard.SOURCE,
            "00§5：独立安装或计划路径不符")
    template = spec["template"]
    if devices:
        from launcher import pwm_training
        plan = pwm_training.proposal(paths["code"])
        budget = device_pool.accounting(identifier(spec["series_id"]), spec["closing"], spec["workers"])
        budget.update(family_sha256=device_pool.plan_family(plan), goal_sha256=digest(plan["goal"]),
                      classes_sha256=digest(plan["classes"]))
        template = dict(template, expires=None, max_card_hours=device_pool.job_hours(plan, template["site"]["seconds"]))
    else:
        budget = spec["budget"]
        require(number(template["expires"], integer=True) > time.time(), "03§4.2：预算已过期")
    number(template["memory_bytes"], integer=True, minimum=1)
    number(template["site"]["seconds"], integer=True, minimum=1)
    valid_hash(spec["key_sha256"])
    release = handoff._external(paths["code"], paths["trust"])
    require(not release.pop("test_only"), "00§5：验收版本不能签发")
    root = out / "snapshot"
    settings = dict(code=paths["code"], round_id=identifier(template["round_id"]),
                    max_card_hours=template["max_card_hours"])
    if pilot:
        # 01§8：两条路径只作跨身份的拒读探针，不能替换成空目录冒充隔离。
        require(isinstance(source, dict) and not service.visible_truth(source),
                "00§4、01§8：训练内准备端只读已投影的训练交付，拒绝可见真值")
        # 00§4：只在草案里计算配套摘要，不覆盖指定值，不生成 REVIEW 或改动资源额度。
        if not {"goal_sha256", "classes_sha256"}.intersection(budget):
            from launcher import pwm_training
            plan = pwm_training.proposal(paths["code"])
            budget = dict(budget, goal_sha256=digest(plan["goal"]), classes_sha256=digest(plan["classes"]))
    frozen = freeze.freeze(source, root, spec["anchors"], settings, training_only=pilot)
    paths.update(views=root / "views", catalog=root / "catalog.json", evidence=root / "evidence.json",
                 **{k: Path(source[k]) if pilot else root / k for k in ("truth", "vault")})
    _publish(out / "freeze.json", dict(**frozen, **release, anchors=spec["anchors"]))
    workers = []
    for worker in spec["workers"]:
        fields(worker, "host slot acceptance lease")
        if pool:
            # 签批绑定可接入范围，不能据此推定某台设备已经通过验收。
            expected = campaign.station_hash(dict(template, **release), worker)
            workers.append(dict(worker, acceptance_sha256=expected))
            continue
        acceptance = Path(worker["acceptance"])
        require(acceptance.is_absolute() and Path(worker["lease"]).is_absolute(),
                "03§1：验收文件和租约须使用绝对路径")
        service.wait_for(acceptance, deadline, expires=template["expires"])
        # 独立验收材料由现场提供。不能从过去的验收自动推定本次为真。
        proof = dict(env_id=release["env_id"], protected_sha256=release["protected_sha256"],
                     study_sha256=frozen["study_sha256"], isolation=True, canaries=True,
                     reproducibility=True, exclusive_slot=worker["slot"])
        require(not os.access(acceptance, os.W_OK) and acceptance.stat().st_uid != os.geteuid()
                and acceptance.stat().st_nlink == 1 and digest(read(acceptance)) == digest(proof),
                "03§3：独立验收不匹配")
        workers.append(dict(worker, acceptance_sha256=file_hash(acceptance)))
    draft = dict(schema_version="m9-campaign-v2" if pool else "m9-campaign-v1", key_sha256=spec["key_sha256"],
                 planner_sha256=spec["planner_sha256"], paths={k: str(v) for k, v in paths.items()},
                 template=dict(template, **release, **frozen), workers=workers, budget=budget)
    if pool:
        draft["template"]["catalog_sha256"] = file_hash(paths["catalog"])
    campaign.limits(draft)
    return draft


def _setup(args):
    deadline = service.start_isolated(args.wait_seconds)
    out = args.out
    if (out != out.resolve() or not out.is_dir() or out.stat().st_uid != os.geteuid()
            or out.stat().st_mode & 0o027 or os.access(out.parent, os.W_OK)):
        raise core.LaunchError("00§5：投递目录必须专用且父目录不可写")
    return deadline


def prepare(args):
    deadline = _setup(args)
    raw = _trusted(args.spec)
    service.load_planner(json.loads(raw))
    from rsi import guard
    from rsi.schema import decode, digest, require
    spec = decode(raw)
    out = args.out
    guard.disjoint(out, args.review, args.spec)
    draft = _draft(spec, out, deadline=deadline)
    _publish(out / "draft.json", draft)
    stamp = digest(draft)
    print(json.dumps(dict(state="awaiting_review", review_sha256=stamp)), flush=True)
    waiting = not os.path.lexists(args.review)
    service.wait_for(args.review, deadline, expires=draft["template"]["expires"])
    receipt = _trusted(args.review)
    basis = _confirmation(receipt, draft)
    require(basis, "00§5：复核或负责人采纳未确认本次数据和授权范围")
    service.planner(Path(spec["paths"]["planner"]), spec["planner_sha256"])
    if waiting or draft["schema_version"] == "m9-campaign-v1" or service.training_only(draft):
        require(digest(_draft(spec, out)) == stamp, "00§5：复核期间材料改变")
    require(raw == _trusted(args.spec) and receipt == _trusted(args.review), "00§5：复核期间材料改变")
    if basis == "owner_adopted":
        # 00§5.3：保留原始责任归属。签发时还会重读部署端原件，不能拿这份留档自行授权。
        _publish(out / "owner-adoption.json", json.loads(receipt))
    _publish(out / "reviewed.json", draft)
    return dict(state=basis, review_sha256=stamp)


def issue(args):
    """复核摘要来自独立系统目录，不能从起草者的输出推定批准。"""
    path, out = args.draft, args.out
    deadline = _setup(args)
    service.wait_for(path, deadline)
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or path != path.resolve() or info.st_nlink != 1
            or info.st_uid == os.geteuid() or os.access(path, os.W_OK)):
        raise core.LaunchError("00§5：草案须由独立账号只读投递")
    raw = path.read_bytes()
    draft = json.loads(raw)
    receipt = _trusted(args.review)
    basis = _confirmation(receipt, draft)
    adoption = path.with_name("owner-adoption.json")
    if (raw != core.canonical(draft) + b"\n" or "signature" in draft
            or not basis or os.path.lexists(adoption) != (basis == "owner_adopted")):
        raise core.LaunchError("00§5：草案与独立复核或负责人采纳不符")
    if basis == "owner_adopted" and (
            adoption.resolve() != adoption or not adoption.is_file() or adoption.stat().st_nlink != 1
            or adoption.stat().st_uid != info.st_uid or os.access(adoption, os.W_OK)
            or adoption.read_bytes() != receipt):
        raise core.LaunchError("00§5.3：负责人采纳记录在准备与签发之间改变")
    template = draft.get("template", draft)
    if (draft["schema_version"] not in ("m9-campaign-v1", "m9-campaign-v2", "m9-independent-first-v1")
            or not _valid_time(draft)
            or service.visible_truth(draft["paths"])):
        raise core.LaunchError("00§4、03§4：审批无效、过期或签发端可访问评测数据")
    if service.training_only(draft) and draft["template"].get("truth_sha256") != {}:
        raise core.LaunchError("01§8：训练内交付不能含真值快照")
    secret = service.private_key(args.authority)
    if hashlib.sha256(secret).hexdigest() == draft["key_sha256"]:
        raise core.LaunchError("00§4：审批和回执密钥须独立")
    approval = out / "approval.json"
    signed = dict(draft, signature=core.sign(draft, secret))
    _publish(approval, signed)
    # 只为重新读取且已验签的原件投递摘要。消费端无需 HMAC 密钥，不能签发其他审批。
    record = json.loads(approval.read_bytes())
    if record != signed or not core.valid_signature(record, secret):
        raise core.LaunchError("00§5：审批原件或签名不符")
    stamp = core.record_digest(record)
    if draft["schema_version"] != "m9-campaign-v2":
        _publish(out / "verified.json", stamp)
    return dict(state="issued", authorization_sha256=stamp)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--spec", type=Path)
    source.add_argument("--draft", type=Path)
    parser.add_argument("--authority", type=Path)
    parser.add_argument("--review", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args()
    if bool(args.draft) != bool(args.authority):
        parser.error("00§4：只有签发身份使用 --draft 和 --authority，准备端只用 --spec")
    try:
        print(json.dumps(issue(args) if args.draft else prepare(args)))
        return 0
    except Exception as error:
        print(f"00§5：冻结或签发中止，{error}", file=sys.stderr)
        return 2
