"""00§4、§5.2：独立维护端的受审树核对。由开发会话起草；必须从既有受信安装运行。

部署端提供固定身份名册和不可由提交者写入的事件目录。只核验，不替审计方出具通过意见。
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import time

from launcher.intake import _trusted
from tools.publish import _git


def check(ok, why):
    if not ok:
        raise ValueError("00§5.2：" + why)


def core_bytes(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()+b"\n"


def fingerprint(obj):
    return hashlib.sha256(core_bytes(obj)[:-1]).hexdigest()


def _version(repo, tree):
    name = "launcher/revision.py"
    if not _git(repo, "ls-tree", tree, "--", name):
        return 0
    raw = _git(repo, "show", tree + ":" + name)
    match = re.fullmatch(rb'""".*?"""\s+REVISION = ([1-9][0-9]*)\s*', raw, re.S)
    check(match and raw.count(b'"""') == 2, "受保护版本文件格式异常")
    return int(match[1])


def _hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def assign(policy, request):
    """同一研究同一预算始终分给同一身份。提交者不能用换提交或修改证据来重抽。"""
    pool = policy["auditors"]
    check(pool and len(set(pool)) == len(pool) and all(type(u) is int and u > 0 for u in pool),
          "独立审计名册无效")
    check(all(type(uid) is int and uid > 0 for uid in
              (policy["maintainer"], policy["publisher"], request["author"])), "执行身份须为非特权账号")
    check(set(pool).isdisjoint([policy["maintainer"], policy["publisher"], request["author"]])
          and len({policy["maintainer"], policy["publisher"], request["author"]}) == 3, "身份冲突")
    check(request["budget"] == policy["budget"] and request["goal"] == policy["goal"], "目标或预算不符")
    return pool[int(fingerprint([policy["goal"], policy["budget"]]), 16) % len(pool)]


def inspect(repo, policy, request, evidence, *, merged=None):
    """在独立镜像上从受信分支读取最新提交。只允许带两个确定父提交的合并。"""
    reviewer = assign(policy, request)
    base, head = request["base"], request["candidate"]
    check(all(re.fullmatch("[0-9a-f]{40}", k) for k in (base, head, request["tree"])), "须使用完整对象编号")
    check(request["contract"] == "1.2" and request["expires"] > time.time()
          and request["expires"] <= policy["expires"], "契约或有效期不符")
    check(all(_hash(request[k]) for k in ("goal", "environment", "data", "recipes", "tests", "classes")),
          "审计范围缺失")
    check(all(request[k] == policy[k] for k in ("environment", "data", "recipes", "classes")), "超出授权范围")
    check(set(evidence) == {"suite", "negative", "isolation", "ascend", "storage", "replay"}
          and all(_hash(v) for v in evidence.values()) and request["tests"] == fingerprint(evidence),
          "验收原件摘要不一致")
    tip = _git(repo, "rev-parse", "--verify", "--end-of-options", policy["target"]+"^{commit}").decode().strip()
    if merged is None:
        check(tip == base, "目标分支已移动")
        current = _git(repo, "rev-parse", "--verify", "--end-of-options", policy["source"]+"^{commit}").decode().strip()
        check(current == head, "候选已移动")
        tree = _git(repo, "merge-tree", "--write-tree", base, head).decode().strip()
    else:
        check(merged == tip, "实际合入不是目标分支当前提交")
        tree, *parents = _git(repo, "show", "-s", "--format=%T %P", tip).decode().split()
        check(parents == [base, head], "合入父提交不符")
    check(tree == request["tree"], "合入树不符")
    check(not _git(repo, "diff", "--name-only", base, tree, "--", "contracts"), "不得自动合入契约变更")
    version = _version(repo, tree)
    prior = _version(repo, base)
    if request.get("kind") == "ordinary":
        # 只认受信登记表里逐个列出的既有普通文件。增删、别名、混合改动按受保护处理。
        paths = _git(repo, "diff", "--no-renames", "--name-only", "-z", base, tree).decode().split("\0")[:-1]
        entries = policy["ordinary"]
        check(fingerprint(entries) == request["classes"] and paths and prior > 0 and version == prior,
              "普通类别未登记或版本变化")
        for path in paths:
            check(path in entries and re.fullmatch(r"(model/[A-Za-z0-9_]+[.]py|recipes/[A-Za-z0-9_-]+[.]json)", path)
                  and all(_git(repo, "ls-tree", ref, "--", path).startswith(b"100644 blob ") for ref in (base, tree)),
                  "改动超出普通类别登记表")
        check(request["revision"] == version, "普通改动的受保护版本不符")
    else:
        check(version == prior+1 == request["revision"], "版本未在受审提交内递增")
    return dict(request=fingerprint(request), auditor=reviewer, tree=tree, revision=version)


def gate(repo, directory, *, merged=None):
    """受保护收件端按系统身份归档回执，拒绝/不足/意见冲突均不能被后来的通过覆盖。"""
    def load(name):
        return json.loads(_trusted(directory / name))

    policy, request = load("policy.json"), load("request.json")
    check(os.geteuid() == policy["maintainer" if merged is None else "publisher"], "执行身份不符")
    evidence = load("evidence.json")
    result = inspect(repo, policy, request, evidence, merged=merged)
    for name, expected in evidence.items():
        check(hashlib.sha256(_trusted(directory / "tests" / name)).hexdigest() == expected,
              "验收原件与独立登记摘要不符")
    if request.get("kind") == "ordinary":
        outcome = load("ordinary.json")
        check(outcome == dict(request=result["request"], policy=fingerprint(policy),
                              tests=request["tests"], verdict="pass", independent_eval=True,
                              canaries=True, unresolved=0), "普通闸门未通过")
        receipt = dict(result, receipt=fingerprint(outcome), environment=request["environment"])
        if merged is not None:
            check(load("before.json") == receipt, "普通闸门与合入前不符")
        return receipt
    case = directory / result["request"]
    check(case == case.resolve() and case.stat().st_uid == 0 and not case.stat().st_mode & 0o022,
          "审计目录不可信")
    check({p.name for p in case.iterdir()} == {"decision.json"}, "缺少唯一意见或另有拒绝记录")
    decision = load(case.relative_to(directory) / "decision.json")
    check(decision == dict(result, verdict="pass", policy=fingerprint(policy)), "审计未通过或意见不属于本次变更")
    receipt = dict(result, receipt=fingerprint(decision), environment=request["environment"])
    if merged is not None:
        check(load("before.json") == receipt, "前置核验回执已改变")
    return receipt


def system_record(path):
    """受信投递进程只读取明确指定的独立系统文件，不从候选工作目录取指令。"""
    st = path.lstat()
    check(path == path.resolve() and stat.S_ISREG(st.st_mode) and st.st_nlink == 1
          and all(p.stat().st_uid == 0 and not p.stat().st_mode & 0o022 for p in [path, *path.parents]),
          "控制记录或父目录可被替换")
    return json.loads(path.read_bytes())


def collect(directory, source):
    """受信投递端取已分配审计身份的只读决定。首次决定永久保留，冲突时封锁本案。"""
    policy, request = [system_record(directory / name) for name in ("policy.json", "request.json")]
    uid = assign(policy, request)
    check(source == source.resolve() and source.parent.stat().st_uid == uid
          and not source.parent.stat().st_mode & 0o022, "独立审计收件目录权限不符")
    fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        st = os.fstat(fd)
        check(stat.S_ISREG(st.st_mode) and st.st_uid == uid and st.st_nlink == 1
              and st.st_size <= 8192 and not st.st_mode & 0o222, "须由分配的身份独立提交已封存意见")
        raw = stream.read(8193)
    decision = json.loads(raw)
    check(raw == core_bytes(decision), "审计意见须使用规范 JSON")
    check(decision["request"] == fingerprint(request) and decision["policy"] == fingerprint(policy)
          and decision["auditor"] == uid and decision["verdict"] in ("pass", "reject", "insufficient"),
          "审计身份、范围或意见无效")
    case = directory / fingerprint(request)
    case.mkdir(mode=0o755, exist_ok=True)
    check(case == case.resolve() and case.stat().st_uid == os.geteuid()
          and not case.stat().st_mode & 0o022, "归档目录不可信")
    path = case / "decision.json"
    if path.exists() and path.read_bytes() == raw:
        return
    try:
        with path.open("xb") as out:
            os.fchmod(out.fileno(), 0o444)
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
    except FileExistsError:
        (case / ("conflict-" + fingerprint(decision))).touch(exist_ok=True)
        raise ValueError("00§5.2：重复或冲突的审计意见，停止放行")
    finally:
        fd = os.open(case, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--merged")
    parser.add_argument("--collect", type=Path)
    args = parser.parse_args()
    if args.collect:
        collect(args.directory, args.collect)
    else:
        print(json.dumps(gate(args.repo, args.directory, merged=args.merged)))


if __name__ == "__main__":
    main()
