"""03§4.2：部署端单写者。由受信调度机制按顺序交付负责人指令和独立核账回执。"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import tempfile
import time

from launcher import core
from launcher.mandate import binding, initial, sha, valid


def transition(previous, action, record, instruction):
    scope = binding(record)
    prior = initial(record)
    auth = sha(record)
    valid(instruction["authorization"] == auth and instruction["scope"] == scope
          and instruction["previous"] == sha(previous), "指令未绑定当前授权及历史")
    valid(set(instruction) == {"authorization", "action", "scope", "previous", "receipt"}
          and re.fullmatch("[0-9a-f]{64}", instruction["receipt"]), "缺少独立指令回执")
    valid(0 <= prior["rounds"] < scope["limits"]["rounds"]
          and 0 <= prior["trials"] < scope["limits"]["trials"]
          and 0 <= prior["card_hours"] < scope["limits"]["card_hours"] and prior["queries"] >= 0,
          "授权已耗尽或历史消耗异常")
    valid(record["schema_version"] == "m9-campaign-v2" and scope["expires"] > time.time()
          and re.fullmatch("[A-Za-z0-9_-]{1,80}", scope["budget_id"]), "授权格式或时限不符")
    before = previous["action"] if previous else None
    valid(action in {None: ("register",), "register": ("pause", "revoke"),
                     "resume": ("pause", "revoke"), "advance": ("pause", "revoke"),
                     "pause": ("resume", "revoke", "advance")}.get(before, ()), "不允许的授权状态变化")
    if previous:
        valid(scope == previous["scope"], "禁止修改目标、数据、额度或调度主机")
        if action != "advance":
            valid(auth == previous["authorization"] and prior == previous["prior"], "授权版本不符")
    return dict(scope=scope, authorization=auth, prior=prior, action=action,
                previous=sha(previous), seq=previous["seq"]+1 if previous else 1,
                receipt=instruction["receipt"])


def apply(directory, record, instruction, closing=None, *, stage=False):
    """每台机器只写本地镜像。先在所有机器预写同一指令，全部成功后才切换。"""
    fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return _apply(directory, record, instruction, closing, stage)
    finally:
        os.close(fd)


def _apply(directory, record, instruction, closing, stage):
    """只有经过独立认证的控制平面能写此目录。以排他创建防止两个进程同时消费一次授权。"""
    action = instruction["action"]
    path = directory / "active"
    valid(directory.name == record["budget"]["budget_id"] and directory.resolve() == directory
          and directory.stat().st_uid == os.geteuid() and not directory.stat().st_mode & 0o022,
          "预算目录身份不符")
    previous = json.loads(path.read_bytes()) if path.exists() else None
    revoked = directory / "revoked"
    if os.path.lexists(revoked):
        valid(action == "revoke" and previous and previous["action"] != "revoke"
              and (directory / str(previous["seq"]+1)).is_file(), "撤销不可恢复")
    # 每个目录只允许部署端单写。中断时，后续事件必须先重放已认证的同一条指令。
    if previous:
        valid(path.read_bytes() == (directory / str(previous["seq"])).read_bytes(), "授权快照缺失或已变化")
    event = transition(previous, action, record, instruction)
    if action == "advance":
        valid(closing is not None and closing["authorization"] == previous["authorization"]
              and closing["pause"] == sha(previous) and re.fullmatch("[0-9a-f]{64}", closing["snapshot"])
              and type(closing["pending"]) is int and closing["pending"] == 0 and closing["closed"] is True
              and closing["totals"] == event["prior"] and sha(closing) == event["receipt"]
              and all(v >= previous["prior"][k] for k, v in event["prior"].items())
              and event["authorization"] != previous["authorization"], "旧版未清账或跨版本重置用量")
    raw = core.canonical(event)+b"\n"
    numbered = directory / str(event["seq"])
    if os.path.lexists(numbered):
        valid(numbered.is_file() and not numbered.is_symlink() and numbered.read_bytes() == raw
              and not os.path.lexists(directory / str(event["seq"]+1)), "前次写入不匹配，不能重放")
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            src = Path(tmp) / "event"
            with src.open("xb") as out:
                out.write(raw)
                out.flush()
                os.fchmod(out.fileno(), 0o444)
                os.fsync(out.fileno())
            if not numbered.exists():
                os.link(src, numbered)
            else:
                valid(numbered.read_bytes() == raw, "并发授权冲突")
            src.unlink()
            os.fsync(fd)
            if stage:
                return event
            if action == "revoke" and not revoked.exists():
                (directory / "revoked").touch(exist_ok=False)
            with src.open("xb") as out:
                out.write(raw)
                out.flush()
                os.fchmod(out.fileno(), 0o444)
                os.fsync(out.fileno())
            src.replace(path)
            os.fsync(fd)
    finally:
        os.close(fd)
    return event


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("directory", "approval", "instruction", "closing"):
        parser.add_argument("--"+k, type=Path, required=k != "closing")
    parser.add_argument("--stage", action="store_true", help="只预写下一事件，使旧授权先失效")
    args = parser.parse_args()
    from tools.release_gate import system_record
    print(json.dumps(apply(args.directory, system_record(args.approval), system_record(args.instruction),
                           system_record(args.closing) if args.closing else None, stage=args.stage)))


if __name__ == "__main__":
    main()
