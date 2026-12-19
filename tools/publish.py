"""00§5.1@1.1 外网档发布与开发锁生成。

两个子命令：

    python3 -m tools.publish external --repo . --rev <提交> --out <可信目录> [--protected-version <版本>] [--code-out <代码包>]
    python3 -m tools.publish devlock --out <开发锁文件>

`external` 给外网发布人（00§4@1.1）用：从一个已复核的 Git 提交取出契约集六个文件和受保护包，
按本机实际环境生成 `# profile: external` 的 `ENV_LOCK`，再生成 `contracts/SHA256SUMS` 与
`PROTECTED_SHA256SUMS`，写进一个新的可信目录，最后整目录设为只读。这个目录就是
`tools.bundle --release` 和 `rsi.cli preflight --trust-root` 要的那份独立发布副本。

它不往仓库里写任何东西：仓库的 `contracts/` 仍然只读，三份附件只出现在 `--out` 下。
受保护包的版本号默认取该提交里的 `PROTECTED_VERSION`（00§5.2#2@1.3：版本号在受审提交内加一），
不需要人填。显式传 `--protected-version` 时必须与提交里的一致，不一致就拒绝，免得同一提交发出两个版本号。
00§5.2#2@1.3 的独立复核由 `audit` 工作流和分支保护在合入前完成（GOVERNANCE.md），这里只从已合入的提交生成，
不再另设一套审计回执。

`devlock` 生成 DEPLOY.md 里那份本地演练用的开发锁，免得手写表头和传递依赖。它只描述本机，
带 `# profile: development`，不能代替任何一档的 `ENV_LOCK`。

两个子命令共用同一个依赖闭包：从 03§2 白名单出发，沿已安装发行包的 `Requires-Dist` 往下走，
缺少无条件依赖会报错。环境标记（如 `python_version`）只收本机实际装了的包，
条件依赖的完整性和版本约束仍由隔离安装后的 pip check 复核（07§1.3）。
"""

from __future__ import annotations

import argparse
import importlib.metadata
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

from tools.doctor import _load_integrity, repo_root

_REQ_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _installed() -> dict[str, importlib.metadata.Distribution]:
    out: dict[str, importlib.metadata.Distribution] = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name")
        if name:
            out.setdefault(_norm(name), dist)
    return out


def closure(roots: tuple[str, ...]) -> dict[str, str]:
    """白名单依赖及其传递依赖中本机已安装的部分，{规范化名: 版本}。"""
    installed = _installed()
    pins: dict[str, str] = {}
    stack = [_norm(r) for r in roots]
    while stack:
        name = stack.pop()
        if name in pins or name not in installed:
            continue
        dist = installed[name]
        pins[name] = dist.version
        for req in dist.requires or []:
            _, _, marker = req.partition(";")
            if re.search(r"\bextra\s*==", marker) and not re.search(r"\bor\b", marker):
                continue
            m = _REQ_NAME.match(req)
            if not m:
                raise ValueError(f"07§1.3：无法识别 {name} 的依赖名称")
            child = _norm(m.group(1))
            if not marker.strip() and child not in installed:
                raise ValueError(f"07§1.3：{name} 缺少必需的间接依赖 {child}")
            stack.append(child)
    return dict(sorted(pins.items()))


def _lock(head: dict[str, str], pins: dict[str, str]) -> bytes:
    lines = [f"# {k}: {v}" for k, v in head.items()] + [f"{k}=={v}" for k, v in pins.items()]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _check_no_npu(env) -> None:
    """03§2：区分确实没有可见卡和扩展导入失败，不能把探测异常签成无卡。"""
    if env.fields["cann"] is not None:
        raise ValueError("03§2@1.1：已探测到 CANN 但无法确认 NPU，不能写无卡外网档")
    if "torch-npu" in env.packages:
        try:
            importlib.import_module("torch_npu")
            count = importlib.import_module("torch").npu.device_count()
        except Exception as exc:  # noqa: BLE001 — 探测错误必须与零卡区分，不能假定机器没有卡。
            raise ValueError("03§2@1.1：扩展探测失败，无法确认 NPU 数量") from exc
        if count != 0:
            raise ValueError("03§2@1.1：无法确认 NPU 型号，不能写无卡外网档")


def external_lock(integrity) -> bytes:
    """按本机实际环境写外网档 ENV_LOCK（03§2@1.1）。探测不到的字段不编。"""
    env = integrity.actual_environment()
    f = dict(env.fields)
    missing = [k for k in ("os", "arch", "glibc", "python") if not f.get(k)]
    if missing:
        raise ValueError("03§2@1.1：本机探测不到 " + "、".join(missing) + "，不能生成外网档")
    if f["npu"] is not None and f["cann"] is None:
        # 有卡时 CANN 必须写实际版本，探测失败时不使用环境变量或手填值。
        raise ValueError("03§2@1.1：本机有 NPU 但探测不到 CANN 版本，外网档暂不能在 NPU 机器上生成")
    if f["npu"] is None:
        _check_no_npu(env)
        f["npu"] = f["cann"] = integrity.NONE
    roots = tuple(d for d in integrity.WHITELIST_DISTS
                  if d != "torch-npu" or f["npu"] != integrity.NONE or d in env.packages)
    pins = closure(roots)
    absent = [d for d in roots if d not in pins]
    if absent:
        raise ValueError("03§2：白名单依赖未安装 " + "、".join(absent) + "，不能生成外网档")
    return _lock({"profile": "external", **{k: f[k] for k in integrity.ENV_FIELDS}}, pins)


def dev_lock() -> bytes:
    import platform

    from tools.env_policy import DEPENDENCIES

    roots = tuple(_norm(d.dist_name) for d in DEPENDENCIES)
    pins = closure(roots)
    head = {"profile": "development", "os": platform.system(), "arch": platform.machine(),
            "python": platform.python_version()}
    return _lock(head, pins)


def _git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", "--no-replace-objects", "-C", str(repo), *args],
                          stdout=subprocess.PIPE, check=True).stdout


def _blobs(repo: Path, rev: str, paths: list[str]) -> tuple[str, dict[str, bytes]]:
    commit = _git(repo, "rev-parse", "--verify", "--end-of-options", rev + "^{commit}").decode().strip()
    files: dict[str, bytes] = {}
    for row in _git(repo, "ls-tree", "-rz", commit, "--", *paths).split(b"\0"):
        if not row:
            continue
        head, name = row.decode().split("\t", 1)
        mode, kind, oid = head.split()
        if mode not in {"100644", "100755"} or kind != "blob":
            raise ValueError(f"00§5.1：受保护范围内不得有链接或子模块 {name}")
        files[name] = _git(repo, "cat-file", "blob", oid)
    return commit, files


VERSION_FILE = "PROTECTED_VERSION"


def committed_version(repo: Path, rev: str, given: str | None = None) -> str:
    """00§5.2#2@1.3：从受审提交读受保护包版本号。提交里没有就要求显式给出（旧提交）。"""
    _, files = _blobs(repo, rev, [VERSION_FILE])
    body = files.get(VERSION_FILE)
    if body is None:
        if given is None:
            raise ValueError("00§5.2#2：提交里没有 PROTECTED_VERSION，须用 --protected-version 显式给出")
        return given
    version = body.decode("utf-8").strip()
    if given is not None and given != version:
        raise ValueError(f"00§5.2#2：--protected-version {given} 与提交里的 {version} 不一致")
    return version


def _sums(header: str, base: str, files: dict[str, bytes]) -> bytes:
    import hashlib

    rows = [f"# {header}"]
    for name, body in sorted(files.items()):
        rel = name[len(base):] if base else name
        rows.append(f"{hashlib.sha256(body).hexdigest()}  {rel}")
    return ("\n".join(rows) + "\n").encode("utf-8")


def _freeze(root: Path) -> None:
    """整目录只读：rsi.guard.check_publication 拒绝可写的可信副本。"""
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        for f in filenames:
            os.chmod(Path(dirpath) / f, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        os.chmod(dirpath, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)


def _outside(out: Path, repo: Path | None = None) -> None:
    """先解析父目录，不能通过链接将发布副本或锁写入源仓库（00§5.1、§7）。"""
    target = out.resolve()
    roots = [repo_root().resolve()]
    if repo is not None:
        roots.append(Path(_git(repo, "rev-parse", "--show-toplevel").decode().strip()).resolve())
    if out.is_symlink() or any(target.is_relative_to(root) for root in roots):
        raise ValueError("00§5.1、§7：输出须在仓库外且不能是链接")


def device_commit(repo: Path, rev: str) -> str:
    """00§5.3：从发布服务只读的主干镜像固定提交。拒绝待合分支、本地改写及过时事件。"""
    main = _git(repo, "rev-parse", "--verify", "refs/remotes/origin/main^{commit}").decode().strip()
    if (not re.fullmatch("[0-9a-f]{40}", main) or rev not in ("HEAD", main)
            or _git(repo, "rev-parse", "--verify", "HEAD^{commit}").decode().strip() != main
            or _git(repo, "status", "--porcelain", "--untracked-files=all")):
        raise ValueError("00§5.3：发布端须使用与主干事件一致的干净检出")
    return main


def external(repo: Path, rev: str, protected_version: str, out: Path, *, devices=False) -> dict:
    _outside(out, repo)
    integrity = _load_integrity(repo_root())
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", protected_version):
        raise ValueError("00§5.2#2：受保护包版本号格式不对")
    if out.exists() or out.is_symlink():
        raise ValueError("00§5.1：可信目录已存在，不覆盖旧的发布副本")
    cdir = integrity.CONTRACTS_DIR
    commit, files = _blobs(repo, rev, [f"{cdir}/{n}" for n in integrity.CONTRACT_SET_FILES]
                           + list(integrity.PROTECTED_DIRS))
    contract = {n: b for n, b in files.items() if n.startswith(cdir + "/")}
    if set(contract) != {f"{cdir}/{n}" for n in integrity.CONTRACT_SET_FILES}:
        raise ValueError("00§5.1：提交里的契约集不完整")
    head = contract[f"{cdir}/00_constitution.md"].decode("utf-8").splitlines()[:5]
    m = next((integrity._CONTRACT_HEAD.match(ln) for ln in head if ln.startswith("版本 ")), None)
    if m is None:
        raise ValueError("00§7#2：读不到契约集版本")
    protected = {n: b for n, b in files.items() if not n.startswith(cdir + "/") and n != integrity.QUEUE_POLICY}
    # 校验器也在受保护包里。不能用与待发布提交不同的实现给它出具自核结果。
    if protected.get("panel_io/integrity.py") != Path(integrity.__file__).read_bytes():
        raise ValueError("00§5.1：请用与已复核提交一致的核验器生成发布目录")
    lock = external_lock(integrity)
    if devices and (b"# npu: none" in lock or b"# cann: none" in lock
                    or protected_version.startswith("acceptance-")):
        raise ValueError("00§5.3：设备训练发布要求现场昇腾和 CANN，禁止验收包")
    contract[f"{cdir}/{integrity.ENV_LOCK}"] = lock
    out.mkdir(mode=0o700, parents=True)
    try:
        for name, body in {**files, **contract}.items():
            dest = out / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(body)
        (out / cdir / integrity.CONTRACT_SUMS).write_bytes(
            _sums(f"contract-set {m.group(1)}", cdir + "/", contract))
        (out / integrity.PROTECTED_SUMS).write_bytes(_sums(f"protected-package {protected_version}", "", protected))
        report = integrity.check(out, formal=True)
        if report.env.profile != "external":
            raise ValueError("00§5.1：外网发布工具只接受外网档")
    except BaseException:
        # 本次独占新建的目录不留半套附件。已存在的发布目录从未进入本分支。
        import shutil
        shutil.rmtree(out)
        raise
    _freeze(out)
    return {"commit": commit, "out": str(out), "contract_set": report.contract.version,
            "protected_package": report.protected.version, "env_id": report.env.env_id,
            "profile": report.env.profile, "n_locked": report.env.n_packages}


def main(argv: list[str] | None = None) -> int:
    import json

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    ext = sub.add_parser("external", help="外网发布人生成外网档可信目录（00§5.1@1.1）")
    ext.add_argument("--repo", type=Path, required=True)
    ext.add_argument("--rev", default="HEAD")
    ext.add_argument("--devices", action="store_true", help="00§5.3：发布服务自动固定当前主干和现场昇腾环境")
    ext.add_argument("--protected-version", help="可选；默认取该提交里的 PROTECTED_VERSION（00§5.2#2@1.3）")
    ext.add_argument("--out", type=Path, required=True, help="新的可信目录，必须不存在")
    ext.add_argument("--code-out", type=Path, help="可选，用本次核验的同一提交和可信副本同时打代码包")
    ext.add_argument("--serial", type=int, default=1, help="该提交的代码发布序号，默认 1")
    dev = sub.add_parser("devlock", help="生成本地演练用的开发锁")
    dev.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.cmd == "external":
            if args.code_out is not None:
                _outside(args.code_out, args.repo)
                target, trust = args.code_out.resolve(), args.out.resolve()
                if (args.serial < 1 or target.exists() or target.is_relative_to(trust)
                        or trust.is_relative_to(target)):
                    raise ValueError("07§1.6：序号须为正，代码包须是独立于可信目录的新文件")
            rev = device_commit(args.repo, args.rev) if args.devices else args.rev
            version = committed_version(args.repo, rev, args.protected_version)
            result = external(args.repo, rev, version, args.out, devices=args.devices)
            if args.code_out is not None:
                from tools import bundle
                # 不能再解析一次 HEAD。审核后到打包之间主干可能已经前进。
                result["code"] = bundle.build(argparse.Namespace(
                    kind="code", repo=args.repo, rev=result["commit"], release=args.out,
                    serial=args.serial, out=args.code_out))
        else:
            _outside(args.out)
            if args.out.exists():
                raise ValueError("07§1：开发锁文件已存在，不覆盖")
            raw = dev_lock()
            with args.out.open("xb") as stream:
                stream.write(raw)
            result = {"out": str(args.out), "n_locked": raw.count(b"==")}
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"tools.publish：{exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 — IntegrityError 来自按路径加载的模块，类名不可直接引用
        print(f"tools.publish：{exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
