"""00§4–5：独立准备账号自动冻结、生成待复核摘要并在外部确认后签发。无执行密钥。"""

import argparse
import fcntl
import hashlib
import hmac
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import time

from launcher import core, service


def _trusted(path):
    """部署方用受保护的系统目录投递配置与复核摘要，不接受准备账号自己制作的确认。"""
    info = path.lstat()
    if (path != path.resolve() or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or info.st_uid != 0 or info.st_mode & 0o022 or os.access(path, os.W_OK)
            or any(p.stat().st_uid != 0 or p.stat().st_mode & 0o022 for p in path.parents)):
        raise core.LaunchError("00§5：配置和复核确认须由独立系统目录只读投递")
    return path.read_bytes()


def _publish(path, value):
    """审批仅在内容和最终权限均准备好后可见，同一地址不能换批次。"""
    from rsi.schema import canonical, plain, require
    raw = canonical(value) + b"\n"
    plain(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        src = Path(tmp) / "sealed"
        with src.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fchmod(stream.fileno(), 0o440)
            os.fsync(stream.fileno())
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            if path.exists():
                require(path.is_file() and path.stat().st_nlink == 1 and path.read_bytes() == raw,
                        "03§4.2：已投递的内容不同，禁止覆盖")
            else:
                # 父目录只允许准备账号写。直接改名避免读者在短暂双链接期间拒绝合法审批。
                src.rename(path)
                os.fsync(fd)
        finally:
            os.close(fd)


def _draft(spec, out, *, deadline=0):
    from launcher import campaign, freeze
    from panel_io import integrity
    from rsi import guard, handoff
    from rsi.recorded import valid_hash
    from rsi.schema import digest, fields, file_hash, identifier, number, plain, read, require

    fields(spec, "schema_version source anchors paths planner_sha256 key_sha256 budget workers template")
    fields(spec["paths"], "code planner trust state inbox work")
    fields(spec["template"], "round_id max_card_hours expires memory_bytes site")
    fields(spec["template"]["site"], "runtime bwrap bwrap_sha256 dev proc env seconds")
    pool = spec["schema_version"] == "m9-intake-v2"
    require(pool or spec["schema_version"] == "m9-intake-v1", "00§5：准备计划版本不符")
    paths = {k: plain(Path(v)) for k, v in spec["paths"].items()}
    source = plain(Path(spec["source"]))
    guard.disjoint(source, out, *paths.values())
    require(paths["code"] == integrity.repo_root() and paths["planner"] == guard.SOURCE,
            "00§5：独立安装或计划路径不符")
    template = spec["template"]
    require(number(template["expires"], integer=True) > time.time(), "03§4.2：预算已过期")
    number(template["memory_bytes"], integer=True, minimum=1)
    number(template["site"]["seconds"], integer=True, minimum=1)
    valid_hash(spec["key_sha256"])
    release = handoff._external(paths["code"], paths["trust"])
    require(not release.pop("test_only"), "00§5：验收版本不能签发")
    root = out / "snapshot"
    settings = dict(code=paths["code"], round_id=identifier(template["round_id"]),
                    max_card_hours=template["max_card_hours"])
    frozen = freeze.freeze(source, root, spec["anchors"], settings)
    paths.update(views=root / "views", truth=root / "truth", vault=root / "vault",
                 catalog=root / "catalog.json", evidence=root / "evidence.json")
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
                 template=dict(template, **release, **frozen), workers=workers, budget=spec["budget"])
    if pool:
        draft["template"]["catalog_sha256"] = file_hash(paths["catalog"])
    campaign.limits(draft)
    return draft


def issue(args):
    if not sys.flags.isolated or os.geteuid() == 0 or "rsi" in sys.modules:
        raise core.LaunchError("00§5：签发须在独立非特权账号与隔离解释器中执行")
    raw = _trusted(args.spec)
    spec = json.loads(raw)
    path = Path(spec["paths"]["planner"])
    service.planner(path, spec["planner_sha256"])
    sys.path.insert(1, str(path))
    from rsi import guard
    from rsi.schema import decode, digest, plain, require
    spec = decode(raw)
    out = plain(args.out)
    guard.disjoint(out, args.authority, args.review, args.spec)
    require(out.is_dir() and out.stat().st_uid == os.geteuid() and not out.stat().st_mode & 0o027
            and not os.access(out.parent, os.W_OK), "00§5：投递目录必须专用且父目录不可写")
    require(args.wait_seconds >= 0, "03§4：等待时间不能为负")
    deadline = time.monotonic()+args.wait_seconds
    draft = _draft(spec, out, deadline=deadline)
    _publish(out / "draft.json", draft)
    stamp = digest(draft)
    print(json.dumps(dict(state="awaiting_review", review_sha256=stamp)), flush=True)
    waiting = not os.path.lexists(args.review)
    service.wait_for(args.review, deadline, expires=draft["template"]["expires"])
    require(_trusted(args.review) == (stamp + "\n").encode(), "00§5：复核未确认本次数据和授权范围")
    service.planner(path, spec["planner_sha256"])
    if waiting or draft["schema_version"] == "m9-campaign-v1":
        require(digest(_draft(spec, out)) == stamp, "00§5：复核期间材料改变")
    require(raw == _trusted(args.spec), "00§5：复核期间材料改变")
    secret = core.read_key(plain(args.authority))
    require(args.authority.stat().st_nlink == 1 and hashlib.sha256(secret).hexdigest() != draft["key_sha256"],
            "03§1.1：审批密钥与记录密钥须独立")
    signed = dict(draft, signature=core.sign(draft, secret))
    require(time.time() < draft["template"]["expires"], "03§4.2：签发时预算过期")
    approval = out / "approval.json"
    _publish(approval, signed)
    # 发布设施只接收成功验签后返回的整件摘要，执行器无需持有签发密钥。
    sealed = decode(approval.read_bytes())
    require(sealed == signed and hmac.compare_digest(sealed["signature"], core.sign(sealed, secret)),
            "00§4：投递后签名核对失败")
    return dict(state="issued", authorization_sha256=digest(sealed))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("spec", "review", "authority", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--wait-seconds", type=int, default=0)
    try:
        print(json.dumps(issue(parser.parse_args())))
        return 0
    except Exception as error:
        print(f"00§5：冻结或签发中止，{error}", file=sys.stderr)
        return 2
