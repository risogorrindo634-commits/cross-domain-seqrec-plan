"""07§1：从 Git 对象与离线 wheel 各建一份可复验的发行包。

开发锁只描述本机演练。正式附件由两位发布方提供，构建器只核验并按原字节带入。
安装器 tools.offline 可单独复制到离线机，无需先安装项目或任何第三方依赖。
"""

from __future__ import annotations

import argparse
import email.parser
import hashlib
import io
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import zipfile

from tools.env_policy import DELIVERED_DIRS, ENTRY_MODULES, delivered_python, host_only
from tools.offline import MANIFEST, canonical, file_hash, safe_name, verify, read_lock


def _git(repo: Path, *args: str, data: bytes | None = None) -> bytes:
    return subprocess.run(["git", "--no-replace-objects", "-C", str(repo), *args],
                          input=data, stdout=subprocess.PIPE, check=True).stdout


def source(repo: Path, ref: str) -> tuple[str, dict[str, bytes], dict[str, str]]:
    """只取交付范围内的 blob。禁止工作区换行转换、符号链接、子模块和未晋级配方。"""
    commit = _git(repo, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()
    rows = _git(repo, "ls-tree", "-rz", commit, "--", *ENTRY_MODULES, *DELIVERED_DIRS)
    ids = {}
    for row in rows.split(b"\0"):
        if not row:
            continue
        head, name = row.decode().split("\t", 1)
        mode, kind, oid = head.split()
        if mode not in {"100644", "100755"} or kind != "blob":
            raise ValueError(f"07§1.5：不得打包链接或子模块 {name}")
        if host_only(name):
            continue
        # 运行账本、凭据与模型文件即使误提交也不能跟随代码发布。
        if not (delivered_python(name) or name == "launcher/queue.json" or re.fullmatch("recipes/[^/]+[.]json", name)
                or (name.startswith(("contracts/", "adapters/")) and name.endswith(".md"))
                or (name.startswith("evaluator/samples/") and name.endswith(".json"))):
            raise ValueError(f"00§6：交付目录有未授权文件 {name}")
        ids[safe_name(name)] = oid
    if not set(ENTRY_MODULES) <= ids.keys():
        raise ValueError("03§1：交付源码缺少入口")
    stream = io.BytesIO(_git(repo, "cat-file", "--batch", data="".join(f"{oid}\n" for oid in ids.values()).encode()))
    files = {}
    for name, expected in ids.items():
        oid, kind, size = stream.readline().decode().split()
        blob = stream.read(int(size))
        if (oid, kind, len(blob), stream.read(1)) != (expected, "blob", int(size), b"\n"):
            raise ValueError(f"07§1.5：Git 对象不完整 {name}")
        files[name] = blob
    return commit, files, ids


def release(root: Path, files: dict[str, bytes] | None) -> bytes:
    """只验证独立发布目录，不在仓库生成信任根。实际环境由安装节点另验。"""
    # 发布构建机未必装有 pandas。沿用 doctor 的只读加载方式，避开包初始化带来的业务依赖。
    from tools.doctor import _load_integrity, repo_root

    trusted = _load_integrity(repo_root())

    if not trusted.verify_contracts(root) or not trusted.verify_protected(root):
        raise ValueError("00§5.1：正式包缺少发布方的双清单或环境锁")
    base = trusted.CONTRACTS_DIR
    lock = root / base / trusted.ENV_LOCK
    trusted.parse_env_lock(lock)
    if files is not None:
        protected = {n for n in files if n != trusted.QUEUE_POLICY and n.split("/")[0] in trusted.PROTECTED_DIRS}
        if protected != trusted.protected_files(root):
            raise ValueError("00§5.2：提交与受保护包文件集不同")
        for name in protected | {f"{base}/{f}" for f in trusted.CONTRACT_SET_FILES}:
            if (root / name).is_symlink() or files.get(name) != (root / name).read_bytes():
                raise ValueError(f"00§5.1：Git 提交与可信发布副本不同 {name}")
        for name in (trusted.PROTECTED_SUMS, f"{base}/{trusted.CONTRACT_SUMS}", f"{base}/{trusted.ENV_LOCK}"):
            if (root / name).is_symlink():
                raise ValueError(f"00§5.1：发布附件不能是符号链接 {name}")
            files[name] = (root / name).read_bytes()
    return lock.read_bytes()


def environment(python_root: Path, wheels: Path, pins: dict[str, str]) -> dict[str, Path]:
    """解释器链接均物化为普通文件，不跟随解释器之外的目标。"""
    base = python_root.resolve(strict=True)
    files = {}
    for p in sorted(base.rglob("*")):
        if "__pycache__" in p.parts or p.suffix in {".pyc", ".pyo"}:
            continue
        if p.is_symlink() and (not p.resolve(strict=True).is_relative_to(base) or not p.is_file()):
            raise ValueError("07§1.4：解释器目录含越界或目录链接")
        if p.is_file():
            files["python/" + p.relative_to(base).as_posix()] = p.resolve()
    if "python/bin/python3" not in files:
        raise ValueError("07§1.4：需要完整、可独立安装的目标解释器")
    versions = {}
    for p in sorted(wheels.iterdir()):
        if p.is_symlink() or not p.is_file() or p.suffix != ".whl":
            raise ValueError("07§1.3：只接受普通 wheel 文件")
        with zipfile.ZipFile(p) as wheel:
            # setuptools 等会捆绑下游库，只认此 wheel 在根层声明的发行信息。
            names = [name for name in wheel.namelist() if name.count("/") == 1 and name.endswith(".dist-info/METADATA")]
            if len(names) != 1:
                raise ValueError(f"07§1.3：wheel 缺失或重复元数据 {p.name}")
            meta = email.parser.BytesParser().parsebytes(wheel.read(names[0]), headersonly=True)
        if not meta["Name"] or not meta["Version"]:
            raise ValueError("07§1.3：wheel 缺少名称或版本")
        name = re.sub("[-_.]+", "-", meta["Name"].lower())
        if name in versions or pins.get(name) != meta["Version"]:
            raise ValueError(f"07§1.3：wheel 重复、未锁定或版本不符 {name}")
        versions[name] = meta["Version"]
        files["wheels/" + p.name] = p
    if versions != pins:
        raise ValueError(f"07§1.3：缺少 wheel {sorted(pins.keys() - versions.keys())}")
    return files


def pack(out: Path, files: dict[str, bytes | Path], meta: dict) -> dict:
    """按路径稳定排序，时间、权限和压缩方式不依赖打包主机。"""
    if out.exists() or out.is_symlink():
        raise ValueError("07§1.7：不得覆盖已有包")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        part = Path(tmp) / "bundle.zip"
        entries = {}
        with zipfile.ZipFile(part, "x") as archive:
            for name, src in sorted(files.items()):
                safe_name(name)
                body = src.read_bytes() if isinstance(src, Path) else src
                mode = 0o755 if isinstance(src, Path) and (src.stat().st_mode & 0o111) else 0o644
                entries[name] = {"sha256": hashlib.sha256(body).hexdigest(), "size": len(body), "mode": mode}
                info = zipfile.ZipInfo(name)
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | mode) << 16
                # wheel 本身已压缩。逐字节保存，避免压缩库版本差异。
                archive.writestr(info, body)
            record = {**meta, "format": 1, "files": entries}
            info = zipfile.ZipInfo(MANIFEST)
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(info, canonical(record))
        digest = file_hash(part)
        verify(part, digest)
        os.link(part, out)
    return {**meta, "sha256": digest, "manifest_sha256": hashlib.sha256(canonical(record)).hexdigest(),
            "files": len(files)}


def build(args: argparse.Namespace) -> dict:
    meta = {"kind": args.kind}
    if args.kind == "code":
        if args.serial < 1:
            raise ValueError("07§1.6：发布序号必须是正整数")
        commit, files, ids = source(args.repo, args.rev)
        meta.update(commit=commit, version=f"{commit[:7]}-{args.serial}", blobs=ids)
    else:
        files = {}
    if args.release:
        raw = release(args.release, files if args.kind == "code" else None)
        meta.update(profile="release", lock="runtime.lock")
    else:
        raw = args.dev_lock.read_bytes()
        meta.update(profile="development", lock="development.lock")
    fields, pins = read_lock(raw, meta["profile"])
    if args.release:
        meta["release_profile"] = fields["profile"]
    meta.update(env_id=hashlib.sha256(raw).hexdigest())
    if args.kind == "env":
        files.update(environment(args.python_root, args.wheels, pins))
    files[meta["lock"]] = raw
    result = pack(args.out, files, meta)
    result.pop("blobs", None)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="kind", required=True)
    code = sub.add_parser("code")
    code.add_argument("--repo", type=Path, required=True)
    code.add_argument("--rev", default="HEAD")
    code.add_argument("--serial", type=int, default=1)
    env = sub.add_parser("env")
    env.add_argument("--python-root", type=Path, required=True)
    env.add_argument("--wheels", type=Path, required=True)
    for cmd in [code, env]:
        source_group = cmd.add_mutually_exclusive_group(required=True)
        source_group.add_argument("--dev-lock", type=Path, help="本地开发锁，仅演练")
        source_group.add_argument("--release", type=Path, help="发布方提供的可信只读副本")
        cmd.add_argument("--out", type=Path, required=True)
    try:
        print(canonical(build(parser.parse_args(argv))).decode())
        return 0
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        print(f"07§1：打包被拒绝，{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
