"""07§1：仅依赖标准库的离线校验、安装、切换与执行工具。摘要从可信通道另行传入。"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile


MANIFEST = "bundle.json"
INSTALLED = ".installed.json"


def canonical(payload) -> bytes:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def file_hash(path: Path) -> str:
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def safe_name(name: str) -> str:
    p = PurePosixPath(name)
    if (not p.parts or p.is_absolute() or ".." in p.parts or p.as_posix() != name
            or any(c in name for c in "\0\\:") or name in {MANIFEST, INSTALLED}):
        raise ValueError(f"07§6：非法归档路径 {name!r}")
    return name


_LOCK_FIELDS = frozenset({"os", "arch", "glibc", "python", "npu", "cann", "profile"})


def read_lock(raw: bytes, profile: str) -> tuple[dict, dict]:
    fields, pins = {}, {}
    for line in raw.decode().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            field = re.fullmatch(r"#\s*([a-z]+):\s*(\S+(?:\s+\S+)*)\s*", line)
            if field and field.group(1) in _LOCK_FIELDS:
                key, value = field.groups()
                if key in fields:
                    raise ValueError("03§2：平台信息重复")
                fields[key] = value
            continue
        found = re.fullmatch(r"([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+!-]+)", line.strip())
        if not found:
            raise ValueError("07§1.3：只接受逐项精确锁定，不允许安装参数或网络来源")
        name = re.sub("[-_.]+", "-", found[1].lower())
        if name in pins:
            raise ValueError(f"07§1.3：锁定项重复 {name}")
        pins[name] = found[2]
    # 归档类型 release 沿用已安装目录的协议。00§5.1 的发布档位由锁声明，两者不可混用。
    if not pins or not {"os", "arch", "python"} <= fields.keys():
        raise ValueError("03§2：锁中需有平台、解释器与依赖")
    if profile == "development":
        if fields.get("profile") != "development":
            raise ValueError("03§2：开发锁必须显式声明开发用途")
    elif profile == "release":
        if fields.get("profile") not in {"external", "intranet"} or not _LOCK_FIELDS <= fields.keys():
            raise ValueError("00§5.1、03§2：正式锁须显式声明 external 或 intranet 档位及完整平台信息")
        absent = fields["npu"] == "none"
        if (absent != (fields["cann"] == "none") or (absent and fields["profile"] != "external")
                or any(fields[k] == "none" for k in ("os", "arch", "python", "glibc"))):
            raise ValueError("03§2：仅无卡外网档允许 npu 与 cann 同时为 none")
    else:
        raise ValueError("03§2：未知的离线包类型")
    return fields, pins


def _verify(archive: zipfile.ZipFile) -> dict:
    infos = archive.infolist()
    names = {i.filename for i in infos}
    if len({n.casefold() for n in names}) != len(infos) or MANIFEST not in names:
        raise ValueError("07§6：归档缺清单或含重复路径")
    if any(i.compress_type != zipfile.ZIP_STORED or i.file_size != i.compress_size
           or not stat.S_ISREG(i.external_attr >> 16) for i in infos):
        raise ValueError("07§6：只允许未压缩的普通文件")
    raw = archive.read(MANIFEST)
    record = json.loads(raw)
    if (canonical(record) != raw or record.get("format") != 1 or record["kind"] not in {"code", "env"}
            or set(record["files"]) != names - {MANIFEST}):
        raise ValueError("07§1.5：归档与清单不一致")
    if record["kind"] == "code":
        if (not re.fullmatch("[0-9a-f]{7}-[1-9][0-9]*", record["version"])
                or not record["commit"].startswith(record["version"][:7])):
            raise ValueError("07§1.6：代码版本非法")
    for name, expected in record["files"].items():
        info = archive.getinfo(safe_name(name))
        mode = stat.S_IMODE(info.external_attr >> 16)
        with archive.open(info) as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if mode not in (0o755, 0o644) or expected != {"size": info.file_size, "sha256": digest, "mode": mode}:
            raise ValueError(f"07§1.5：文件与清单不符 {name}")
    lock = archive.read(safe_name(record["lock"]))
    fields, _ = read_lock(lock, record["profile"])
    if record["profile"] == "release" and record.get("release_profile") != fields["profile"]:
        raise ValueError("00§5.1：离线包标注的发布档位与锁不符")
    if hashlib.sha256(lock).hexdigest() != record["env_id"]:
        raise ValueError("03§2：环境编号与锁的原始字节不匹配")
    return record


@contextmanager
def _checked(path: Path, digest: str):
    if path.is_symlink() or not path.is_file():
        raise ValueError("07§6：归档必须为普通文件")
    with path.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != digest:
            raise ValueError("07§1.5：归档摘要与预期不符")
        with zipfile.ZipFile(fp) as archive:
            yield archive, _verify(archive)


def verify(path: Path, digest: str) -> dict:
    with _checked(path, digest) as (_, record):
        return record


def _child(cmd: list[str | Path], *, cwd: Path, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(["env", "-u", "PYTHONPATH", "-u", "PYTHONHOME", *cmd], cwd=cwd,
                          capture_output=capture, check=True)


def _install_env(folder: Path, record: dict) -> None:
    base = folder / "python/bin/python3"
    lock = folder / record["lock"]
    fields, pins = read_lock(lock.read_bytes(), record["profile"])
    actual = _child([base, "-IB", "-c", "import json,platform as p;print(json.dumps([p.system(),"
                     "p.machine(),p.python_version(),p.libc_ver()[1]]))"], cwd=folder, capture=True)
    for key, value in zip(("os", "arch", "python", "glibc"), json.loads(actual.stdout)):
        if key in fields and fields[key] != value:
            raise ValueError(f"03§2：目标平台与锁不符 {key}")
    # 解释器和虚拟环境必须在最终路径上安装。只有全部校验通过才写标记。
    _child([base, "-IB", "-m", "venv", "venv"], cwd=folder)
    py = folder / "venv/bin/python3"
    pip = [py, "-IB", "-m", "pip", "--isolated", "--disable-pip-version-check"]
    _child([*pip, "install", "-q", "--no-deps", "--no-index", "--only-binary=:all:",
            "--find-links", folder / "wheels", "--no-cache-dir", "--no-compile", "-r", lock], cwd=folder)
    try:
        _child([*pip, "check"], cwd=folder, capture=True)
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"07§1.3：离线依赖不闭合 {exc.stdout.decode(errors='replace')}") from exc
    packages = _child([*pip, "list", "--format=json"], cwd=folder, capture=True)
    installed = {re.sub("[-_.]+", "-", p["name"].lower()): p["version"] for p in json.loads(packages.stdout)}
    if any(installed.get(k) != v for k, v in pins.items()):
        raise ValueError("07§1.3：实际安装版本与离线锁不符")


def _plain(root: Path, name: str) -> Path:
    path = root / (INSTALLED if name == INSTALLED else safe_name(name))
    if path.resolve() != path:
        raise ValueError("07§1.7：安装路径不允许别名或链接")
    return path


def install(path: Path, digest: str, root: Path) -> Path:
    root = root.resolve()
    with _checked(path, digest) as (archive, record):
        env = record["kind"] == "env"
        folder = _plain(root, "envs/" + record["env_id"] if env else "releases/" + record["version"])
        folder.mkdir(parents=True, exist_ok=False)
        try:
            for name, entry in record["files"].items():
                dest = folder / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as stream, dest.open("xb") as fp:
                    shutil.copyfileobj(stream, fp)
                dest.chmod(entry["mode"])
                if file_hash(dest) != entry["sha256"]:
                    raise ValueError("07§1.5：写入后文件摘要不符")
            if env:
                _install_env(folder, record)
            (folder / INSTALLED).write_bytes(canonical(record))
        except BaseException:
            # 仅回收这次排他创建的版本，已安装的同名目录绝不触碰。
            shutil.rmtree(folder)
            raise
    if not env:
        # 启动器的子进程会尝试写字节码。代码目录必须保持只读，正式部署再由独立账号挂载。
        for entry in folder.rglob("*"):
            entry.chmod(0o555 if entry.is_dir() else 0o444)
        folder.chmod(0o555)
    return folder


def _pair(root: Path, version: str) -> tuple[Path, Path, dict]:
    if not re.fullmatch("[0-9a-f]{7}-[1-9][0-9]*", version):
        raise ValueError("07§1.7：版本号不合法")
    folder = _plain(root, "releases/" + version)
    record = json.loads(_plain(folder, INSTALLED).read_bytes())
    if record["kind"] != "code" or record["version"] != version:
        raise ValueError("07§1.7：代码安装记录无效")
    env_id = record["env_id"]
    env = _plain(root, "envs/" + env_id)
    marker = _plain(env, INSTALLED)
    if not marker.is_file():
        raise ValueError(f"07§1.2：请先安装环境包 {env_id}")
    other = json.loads(marker.read_bytes())
    fields, _ = read_lock(_plain(folder, record["lock"]).read_bytes(), record["profile"])
    if record["profile"] == "release" and record.get("release_profile") != fields["profile"]:
        raise ValueError("00§5.1：已安装代码包的发布档位与锁不符")
    if (other["kind"] != "env" or other["env_id"] != env_id or other["profile"] != record["profile"]
            or other.get("release_profile") != record.get("release_profile")
            or file_hash(_plain(env, other["lock"])) != env_id
            or file_hash(_plain(folder, record["lock"])) != env_id):
        raise ValueError("03§2：代码与环境安装记录不一致")
    files = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file() or p.is_symlink()}
    if files != set(record["files"]) | {INSTALLED}:
        raise ValueError("07§1.5：代码目录文件集发生变化")
    for name, entry in record["files"].items():
        if file_hash(_plain(folder, name)) != entry["sha256"]:
            raise ValueError(f"07§1.5：代码文件已改变 {name}")
    return folder, env / "venv/bin/python3", record


def switch(root: Path, version: str) -> None:
    root = root.resolve()
    folder, py, record = _pair(root, version)
    cmd = [py, "-EsB", "-m", "tools.doctor", "--integrity-only"]
    if record["profile"] == "release":
        cmd.append("--strict")
    _child(cmd, cwd=folder)
    link = root / "current"
    if link.exists() and not link.is_symlink():
        raise ValueError("07§1.7：current 不是版本链接，拒绝覆盖")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        target = Path(tmp) / "current"
        target.symlink_to(folder)
        target.replace(link)


def run(root: Path, command: str, args: list[str]) -> int:
    root = root.resolve()
    current = root / "current"
    if not current.is_symlink():
        raise ValueError("07§1.7：还没有切换代码版本")
    folder, py, record = _pair(root, current.resolve().name)
    if current.resolve() != folder:
        raise ValueError("07§1.7：当前代码版本指向异常")
    # 只转发给固定工具。业务入口始终走启动器，不能从这里调用裸训练。
    modules = {"doctor": "tools.doctor", "selftest": "tools.selftest", "samples": "evaluator.cli",
               "train": "launcher", "predict": "launcher"}
    if command in ("train", "predict", "samples"):
        args = [command, *args]
    has_work_root = any(a == "--work-root" or a.startswith("--work-root=") for a in args)
    if command == "doctor" and not has_work_root and "--integrity-only" not in args:
        raise ValueError("07§1.7：请显式提供 --work-root，禁止在安装目录探测写入")
    if record["profile"] == "release" and command in ("train", "predict"):
        args.insert(1, "--formal")
    # 版本头写到 stderr，避免污染 doctor --json / selftest --json 的标准输出。
    header = {k: record[k] for k in ("version", "profile", "env_id", "release_profile") if k in record}
    print(canonical(header).decode(), file=sys.stderr, flush=True)
    proc = subprocess.run(
        ["env", "-u", "PYTHONPATH", "-u", "PYTHONHOME", py, "-EsB", "-m", modules[command], *args],
        cwd=folder,
        check=False,
    )
    return proc.returncode


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="op", required=True)
    for kind in ("verify", "install"):
        cmd = sub.add_parser(kind)
        cmd.add_argument("--bundle", required=True, type=Path)
        cmd.add_argument("--sha256", required=True)
        if kind == "install":
            cmd.add_argument("--root", required=True, type=Path)
    use = sub.add_parser("switch")
    use.add_argument("--root", required=True, type=Path)
    use.add_argument("--version", required=True)
    execute = sub.add_parser("run")
    execute.add_argument("--root", required=True, type=Path)
    execute.add_argument("command", choices=["doctor", "selftest", "samples", "train", "predict"])
    execute.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        if args.op == "run":
            return run(args.root, args.command, args.args)
        if args.op == "switch":
            switch(args.root, args.version)
        elif args.op == "install":
            print(install(args.bundle, args.sha256, args.root))
        else:
            print(verify(args.bundle, args.sha256)["env_id"])
    except (KeyError, ValueError, RuntimeError, OSError, TypeError, zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
        print(f"07§1：离线操作失败，{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
