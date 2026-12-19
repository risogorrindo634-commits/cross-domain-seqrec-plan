"""03§4.2：部署端单写者。由受信调度机制按顺序交付版本登记和独立核账回执。"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import time

from launcher import core, device_pool
from launcher.mandate import binding, initial, sha, valid


def transition(previous, action, record, instruction):
    scope = binding(record)
    prior = initial(record)
    auth = sha(record)
    valid(instruction["authorization"] == auth and instruction["scope"] == scope
          and instruction["previous"] == sha(previous), "指令未绑定当前授权及历史")
    valid(set(instruction) == {"authorization", "action", "scope", "previous", "receipt"}
          and re.fullmatch("[0-9a-f]{64}", instruction["receipt"]), "缺少独立指令回执")
    if device_pool.active(scope):
        valid(record["budget"]["closing_sha256"] == instruction["receipt"]
              and (previous is not None or (instruction["receipt"] == sha(None) and not any(prior.values()))),
              "首批必须从空账登记，后续批次必须绑定实际清账原件")
    else:
        valid(0 <= prior["rounds"] < scope["limits"]["rounds"]
              and 0 <= prior["trials"] < scope["limits"]["trials"]
              and 0 <= prior["card_hours"] < scope["limits"]["card_hours"] and prior["queries"] >= 0,
              "授权已耗尽或历史消耗异常")
        valid(record["schema_version"] == "m9-campaign-v2" and scope["expires"] > time.time()
              and re.fullmatch("[A-Za-z0-9_-]{1,80}", scope["budget_id"]), "授权格式或时限不符")
    valid(action == ("advance" if previous else "register"), "只允许首次登记或停机后版本结转")
    if previous:
        valid(scope == previous["scope"], "禁止修改目标、数据、额度或调度主机")
    event = dict(scope=scope, authorization=auth, prior=prior, action=action,
                 previous=sha(previous), seq=previous["seq"]+1 if previous else 1,
                 receipt=instruction["receipt"])
    if device_pool.active(scope):
        event["workload_sha256"] = record["budget"]["workload_sha256"]
    return event


def apply(directory, record, instruction=None, closing=None, *, stage=False):
    """每台机器只写本地镜像。先在所有机器预写同一指令，全部成功后才切换。"""
    fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return _apply(directory, record, instruction, closing, stage)
    finally:
        os.close(fd)


def _unseen(directory, event):
    """03§4.2：同一研究账本中逐代查重。只在切批时读取已有编号记录，不另建状态库。"""
    expected = event["previous"]
    for seq in range(event["seq"]-1, 0, -1):
        path = directory / str(seq)
        valid(not path.is_symlink() and path.is_file(), "历史登记缺失")
        prior = json.loads(path.read_bytes())
        valid(sha(prior) == expected and prior["seq"] == seq and prior["scope"] == event["scope"]
              and re.fullmatch("[0-9a-f]{64}", prior.get("workload_sha256", "")), "历史登记链异常")
        valid(prior["workload_sha256"] != event["workload_sha256"], "同一训练方案已经登记，禁止换批重复执行")
        expected = prior["previous"]
    valid(expected == sha(None), "历史登记起点不符")


def _apply(directory, record, instruction, closing, stage):
    """只有经过独立认证的控制平面能写此目录。以排他创建防止两个进程同时消费一次授权。"""
    path = directory / "active"
    valid(directory.name == record["budget"]["budget_id"] and directory.resolve() == directory
          and directory.stat().st_uid == os.geteuid() and not directory.stat().st_mode & 0o022,
          "预算目录身份不符")
    previous = json.loads(path.read_bytes()) if path.exists() else None
    # 每个目录只允许部署端单写。中断时，后续事件必须先重放已认证的同一条指令。
    if previous:
        valid(path.read_bytes() == (directory / str(previous["seq"])).read_bytes(), "授权快照缺失或已变化")
    # 03§4.2：受信端已有核验副本，无需研究负责人再签一次登记指令。
    valid((previous is None) == (closing is None), "首次登记与跨版本清账材料不符")
    if instruction is None:
        instruction = dict(authorization=sha(record), action="advance" if previous else "register",
                           scope=binding(record), previous=sha(previous), receipt=sha(closing))
    action = instruction["action"]
    event = transition(previous, action, record, instruction)
    if action == "advance":
        valid(closing is not None and closing["authorization"] == previous["authorization"]
              and closing["generation"] == sha(previous) and re.fullmatch("[0-9a-f]{64}", closing["snapshot"])
              and type(closing["pending"]) is int and closing["pending"] == 0 and closing["closed"] is True
              and closing["totals"] == event["prior"] and sha(closing) == event["receipt"]
              and all(v >= previous["prior"][k] for k, v in event["prior"].items())
              and event["authorization"] != previous["authorization"], "旧版未清账或跨版本重置用量")
    if device_pool.active(event["scope"]):
        _unseen(directory, event)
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


def system_record(path):
    """受信投递进程只读取明确指定的独立系统文件，不从候选工作目录取指令。"""
    st = path.lstat()
    valid(path == path.resolve() and stat.S_ISREG(st.st_mode) and st.st_nlink == 1
          and all(p.stat().st_uid == 0 and not p.stat().st_mode & 0o022 for p in [path, *path.parents]),
          "控制记录或父目录可被替换")
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("directory", "approval", "instruction", "closing"):
        parser.add_argument("--"+k, type=Path, required=k in ("directory", "approval"))
    parser.add_argument("--stage", action="store_true", help="只预写下一事件，使旧授权先失效")
    args = parser.parse_args()
    print(json.dumps(apply(args.directory, system_record(args.approval),
                           system_record(args.instruction) if args.instruction else None,
                           system_record(args.closing) if args.closing else None, stage=args.stage)))


if __name__ == "__main__":
    main()
