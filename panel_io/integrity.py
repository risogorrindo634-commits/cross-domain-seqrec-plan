"""00§5.1 的双清单哈希核对。

**受保护组件。** 本模块属于受保护包（00§5.1、03§5）。按 00§5.2#1@1.1，只有受保护组件维护者
能采纳修改；本版的外网档支持由开发会话起草，须经一名非起草者的评审人复核、通过验收样例后由
维护者采纳。运行中的 RSI 代理不能起草。

两份清单分开管理，评测器和 RSI 驱动每次启动都核对两份（00§5.1 保护方式 1）：

- `contracts/SHA256SUMS`：契约集 00–05 六个文件和 `ENV_LOCK`，连同契约集版本；
- 受保护包根目录下的 `PROTECTED_SHA256SUMS`：受保护包的全部文件，连同受保护包版本。

清单格式（契约没有规定，本模块的决定，见 PR 说明）：与 `sha256sum` 输出兼容，另加一行
版本注释。

    # contract-set 1.0
    <64 位小写十六进制>  00_constitution.md
    ...

    # protected-package 3
    <64 位小写十六进制>  evaluator/__init__.py
    ...

`SHA256SUMS` 里的路径相对 `contracts/`；`PROTECTED_SHA256SUMS` 里的路径相对受保护包根目录。
清单不登记自己（00§5.1：清单不计算自身哈希）。

清单缺失时怎么办，契约没有给开发期的出路，这里按项目负责人的决定：

- 清单**存在**：必须完全一致，否则抛 `IntegrityError`，任何模式都拒绝运行（00§2#7）；
- 清单**缺失**：开发模式下照常运行，但结果标为 `development`，只作开发用途，不能用于正式判定
  （`contracts/README.md` 的启用条件）；正式模式（`formal=True`）下直接拒绝。

`ENV_LOCK` 另做一项：与实际环境逐项核对（03§2：启动器每次启动核对，不一致就拒绝运行）。
格式也是本模块的决定，与 `pip install --no-deps -r` 兼容（07§1.3），档位和平台信息写成注释：

    # profile: intranet
    # os: Linux
    # arch: aarch64
    # glibc: 2.34
    # python: 3.11.9
    # npu: Ascend910B4
    # cann: 8.0.RC2
    numpy==1.26.4
    ...

档位 `profile` 必须写，取 `external`（外网档）或 `intranet`（回网档），见 00§5.1@1.1。没有 NPU 的
外网档把 `npu`、`cann` 写成 `none`，核对时实际也必须探测不到 NPU；写了具体型号或版本而实际
探测不到，仍报「无法确认」并拒绝运行。
六个平台字段都必须写；依赖只能写 `名字==版本`，白名单九项中除标准库外的八项必须在列。
逐项核对：平台字段与实际值完全相等；锁里每个包都已安装且版本完全相等。实际环境里锁外的包
不算错（03§2 的白名单约束的是 import，`doctor` 另查），只在报告里列出数目。
`ENV_LOCK` 缺失与清单缺失同样处理：开发模式标 `development`，正式模式拒绝。

`env_id` 是 `ENV_LOCK` 原字节的 SHA-256（03§2），写进报告。

尚未覆盖：登记工具、只读挂载的可信发布副本的位置（00§5.1）。
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import importlib.util
import platform
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

#: 00§7：本代码支持的契约集。只读清单仍须独立核实，不能从来件推导支持范围。
TARGET_CONTRACT_SET = "1.5"

#: 契约集的六个文件（00§3）加环境锁（00§5.1）。SHA256SUMS 必须恰好登记这七项。
CONTRACT_SET_FILES: tuple[str, ...] = (
    "00_constitution.md",
    "01_data_contract.md",
    "02_eval_contract.md",
    "03_runtime_contract.md",
    "04_research_contract.md",
    "05_transfer_contract.md",
)
ENV_LOCK = "ENV_LOCK"
CONTRACTS_DIR = "contracts"
CONTRACT_SUMS = "SHA256SUMS"
PROTECTED_SUMS = "PROTECTED_SHA256SUMS"

#: 受保护包的范围（项目负责人的决定，加上启动器）。登记工具还不存在，存在后要加进来。
PROTECTED_DIRS: tuple[str, ...] = ("launcher", "evaluator", "panel_io", "adapters")

#: 不参与核对的派生文件：解释器缓存。别的文件一律要登记，多一个也算不一致。
_IGNORED_DIRS = frozenset({"__pycache__"})
_IGNORED_SUFFIXES = (".pyc", ".pyo")

_LINE = re.compile(r"^([0-9a-f]{64}) [ *](.+)$")
_HEADER = {"contract": "contract-set", "protected": "protected-package"}
_VERSION = re.compile(r"^# (contract-set|protected-package) (\S+)$")
_CONTRACT_HEAD = re.compile(r"^版本 (\S+) ·")

#: ENV_LOCK 必须写明的平台字段（03§2：操作系统、架构、glibc、NPU 型号、CANN 版本、Python 版本）。
ENV_FIELDS: tuple[str, ...] = ("os", "arch", "glibc", "python", "npu", "cann")

#: 00§5.1@1.1 的两个发布档位。外网档只用于公开数据上的正式判定，回网和上线只认回网档。
PROFILES: tuple[str, ...] = ("external", "intranet")

#: 只有这两项可以写 `none`，表示该环境没有 NPU（03§2@1.1）。
NONE_ALLOWED: tuple[str, ...] = ("npu", "cann")
NONE = "none"

#: 03§2 依赖白名单里标准库以外的八项，按发行包名。`tests/test_integrity.py` 核对它与
#: `tools.env_policy.DEPENDENCIES` 一致；这里不 import tools，受保护包不依赖模型包外的代码。
WHITELIST_DISTS: tuple[str, ...] = (
    "numpy", "pandas", "pyarrow", "torch", "torch-npu", "scikit-learn", "lightgbm", "safetensors",
)

_ENV_FIELD = re.compile(r"^#\s*([a-z]+):\s*(\S+(?:\s+\S+)*)\s*$")
_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;#]+)$")

Status = Literal["verified", "development"]


class IntegrityError(RuntimeError):
    """哈希不一致、清单格式不对或正式模式缺清单。按 00§5.1 保护方式 3，本轮判定作废。"""


@dataclass(frozen=True)
class ListResult:
    """一份清单的核对结果。`version` 只有核对通过时才有。"""

    name: str
    present: bool
    version: str | None
    n_files: int


@dataclass(frozen=True)
class EnvResult:
    """ENV_LOCK 与实际环境的核对结果。`env_id` 只有核对通过时才有。"""

    present: bool
    env_id: str | None
    n_packages: int
    n_unlocked_installed: int
    profile: str | None = None


@dataclass(frozen=True)
class Environment:
    """实际环境。测试里可以直接构造，正式运行由 `actual_environment()` 探测。"""

    fields: dict[str, str | None]
    packages: dict[str, str]


@dataclass(frozen=True)
class IntegrityReport:
    status: Status
    contract: ListResult
    protected: ListResult
    env: EnvResult
    notes: tuple[str, ...] = field(default=())

    def to_json(self) -> dict:
        return asdict(self)


def repo_root() -> Path:
    """仓库根目录，按本文件的位置推，不读环境变量（03§1）。"""
    return Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_relpath(raw: str, where: str) -> str:
    """清单里的路径只能是相对、正斜杠、不含 `..` 的普通路径。"""
    if raw.startswith("/") or "\\" in raw or re.match(r"^[A-Za-z]:", raw):
        raise IntegrityError(f"00§5.1：{where} 含有非相对路径 {raw!r}")
    parts = raw.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise IntegrityError(f"00§5.1：{where} 含有不规范的路径 {raw!r}")
    return raw


def parse_sums(path: Path, kind: Literal["contract", "protected"]) -> tuple[str, dict[str, str]]:
    """读一份清单，返回（版本, {相对路径: 摘要}）。格式不对直接报错，不做修补（00§2#7）。"""
    where = path.name
    try:
        text = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise IntegrityError(f"00§5.1：{where} 不是 UTF-8") from exc
    version: str | None = None
    entries: dict[str, str] = {}
    for no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        if line.startswith("#"):
            m = _VERSION.match(line)
            if m:
                if m.group(1) != _HEADER[kind]:
                    raise IntegrityError(f"00§5.1：{where} 第 {no} 行的版本类型应为 {_HEADER[kind]}")
                if version is not None:
                    raise IntegrityError(f"00§5.1：{where} 登记了两次版本")
                version = m.group(2)
            continue
        m = _LINE.match(line)
        if not m:
            raise IntegrityError(f"00§5.1：{where} 第 {no} 行格式不对")
        rel = _safe_relpath(m.group(2), where)
        if rel in entries:
            raise IntegrityError(f"00§5.1：{where} 重复登记 {rel}")
        entries[rel] = m.group(1)
    if version is None:
        raise IntegrityError(f"00§5.1：{where} 缺少版本行（# {_HEADER[kind]} <版本>）")
    if not entries:
        raise IntegrityError(f"00§5.1：{where} 没有登记任何文件")
    return version, entries


def _compare(base: Path, entries: dict[str, str]) -> list[str]:
    bad: list[str] = []
    for rel, want in sorted(entries.items()):
        p = base / rel
        if p.is_symlink():
            bad.append(f"{rel}：是符号链接")
        elif not p.is_file():
            bad.append(f"{rel}：缺失")
        elif sha256_file(p) != want:
            bad.append(f"{rel}：摘要不符")
    return bad


def verify_contracts(root: Path) -> ListResult | None:
    """核对 `contracts/SHA256SUMS`。清单不存在返回 None，由调用方决定开发或拒绝。"""
    cdir = root / CONTRACTS_DIR
    if cdir.is_symlink():
        raise IntegrityError("00§5.1：contracts 目录不能是符号链接")
    sums = cdir / CONTRACT_SUMS
    if sums.is_symlink():
        raise IntegrityError("00§5.1：contracts/SHA256SUMS 不能是符号链接")
    if not sums.exists():
        return None
    version, entries = parse_sums(sums, "contract")
    expected = set(CONTRACT_SET_FILES) | {ENV_LOCK}
    missing = sorted(expected - set(entries))
    extra = sorted(set(entries) - expected)
    problems = [f"{x}：清单未登记" for x in missing] + [f"{x}：不属于契约集" for x in extra]
    problems += _compare(cdir, entries)
    if not problems:
        # 六个文件的头部必须都写着清单登记的契约集版本（00§7#2：版本号同步改）。
        for name in CONTRACT_SET_FILES:
            heads = [ln for ln in (cdir / name).read_text(encoding="utf-8").splitlines()[:5] if ln.startswith("版本 ")]
            m = _CONTRACT_HEAD.match(heads[0]) if heads else None
            if not m or m.group(1) != version:
                got = m.group(1) if m else "无"
                problems.append(f"{name}：头部版本 {got} 与清单登记的契约集版本 {version} 不符")
    if problems:
        raise IntegrityError("00§5.1：contracts/SHA256SUMS 核对失败，拒绝运行：" + "；".join(problems))
    return ListResult(CONTRACT_SUMS, True, version, len(entries))


# 00§5.1：只排除不可执行的队列策略，新增启动器模块默认纳入信任内核。
QUEUE_POLICY = "launcher/queue.json"


def protected_files(root: Path) -> set[str]:
    """磁盘上受保护包的全部文件（相对根目录），去掉解释器缓存。"""
    out: set[str] = set()
    for d in PROTECTED_DIRS:
        base = root / d
        if base.is_symlink():
            raise IntegrityError(f"00§5.1：受保护包目录 {d} 不能是符号链接")
        if not base.is_dir():
            continue
        for p in base.rglob("*"):
            rel_parts = p.relative_to(root).parts
            if any(part in _IGNORED_DIRS for part in rel_parts):
                continue
            if p.is_dir() and not p.is_symlink():
                continue
            if p.name.endswith(_IGNORED_SUFFIXES):
                continue
            if "/".join(rel_parts) == QUEUE_POLICY:
                if p.is_symlink():
                    raise IntegrityError("00§5.1：队列策略不能是符号链接")
                continue
            out.add("/".join(rel_parts))
    return out


def verify_protected(root: Path) -> ListResult | None:
    """核对受保护包根目录下的 `PROTECTED_SHA256SUMS`。多文件、少文件、改文件都算不一致。"""
    sums = root / PROTECTED_SUMS
    if sums.is_symlink():
        raise IntegrityError("00§5.1：PROTECTED_SHA256SUMS 不能是符号链接")
    if not sums.exists():
        return None
    version, entries = parse_sums(sums, "protected")
    outside = sorted(r for r in entries if r == QUEUE_POLICY or r.split("/", 1)[0] not in PROTECTED_DIRS)
    on_disk = protected_files(root)
    unlisted = sorted(on_disk - set(entries))
    problems = [f"{r}：不在受保护包范围内" for r in outside]
    problems += [f"{r}：未登记" for r in unlisted]
    problems += _compare(root, entries)
    if problems:
        raise IntegrityError("00§5.1：PROTECTED_SHA256SUMS 核对失败，拒绝运行：" + "；".join(problems))
    return ListResult(PROTECTED_SUMS, True, version, len(entries))


def normalize_dist(name: str) -> str:
    """发行包名按 PEP 503 规范化：大小写和 `-_.` 不区分。"""
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_env_lock(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """读 ENV_LOCK，返回（档位与平台字段, {规范化包名: 版本}）。格式不对直接报错（00§2#7）。"""
    try:
        text = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise IntegrityError("03§2：ENV_LOCK 不是 UTF-8") from exc
    fields: dict[str, str] = {}
    pins: dict[str, str] = {}
    for no, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            m = _ENV_FIELD.match(line)
            if m and m.group(1) in (*ENV_FIELDS, "profile"):
                if m.group(1) in fields:
                    raise IntegrityError(f"03§2：ENV_LOCK 重复写了 {m.group(1)}")
                fields[m.group(1)] = m.group(2)
            continue  # 其余注释照 07§1.3 用来记已知冲突，不参与核对
        m = _PIN.match(line)
        if not m:
            raise IntegrityError(f"03§2：ENV_LOCK 第 {no} 行不是 `名字==版本` 形式的精确版本")
        name = normalize_dist(m.group(1))
        if name in pins:
            raise IntegrityError(f"03§2：ENV_LOCK 重复锁定 {m.group(1)}")
        pins[name] = m.group(2)
    if fields.get("profile") not in PROFILES:
        raise IntegrityError("03§2@1.1：ENV_LOCK 须写明档位 `# profile: external` 或 `# profile: intranet`")
    missing_fields = [f for f in ENV_FIELDS if f not in fields]
    if missing_fields:
        raise IntegrityError("03§2：ENV_LOCK 缺少平台字段 " + "、".join(missing_fields))
    bad_none = [f for f in ENV_FIELDS if fields[f] == NONE and f not in NONE_ALLOWED]
    if bad_none:
        raise IntegrityError("03§2@1.1：只有 npu、cann 可以写 none，" + "、".join(bad_none) + " 必须写实际值")
    if (fields["npu"] == NONE) != (fields["cann"] == NONE):
        raise IntegrityError("03§2@1.1：npu 与 cann 须同时为 none 或同时写实际值")
    if fields["profile"] == "intranet" and fields["npu"] == NONE:
        raise IntegrityError("03§2@1.1：回网档须写明内网的 NPU 型号和 CANN 版本")
    # 03§2@1.1：没有 NPU 的外网档不装 torch_npu，也就不锁它。
    required = [d for d in WHITELIST_DISTS if not (d == "torch-npu" and fields["npu"] == NONE)]
    missing_deps = [d for d in required if d not in pins]
    if missing_deps:
        raise IntegrityError("03§2：ENV_LOCK 没有锁定白名单依赖 " + "、".join(missing_deps))
    return fields, pins


def _detect_npu() -> str | None:
    """第一张卡的型号。没有 torch_npu 或看不到卡时返回 None。"""
    if importlib.util.find_spec("torch_npu") is None:
        return None
    try:
        torch = importlib.import_module("torch")
        importlib.import_module("torch_npu")
        npu = getattr(torch, "npu", None)
        if npu is None or not npu.is_available() or npu.device_count() == 0:
            return None
        return str(npu.get_device_name(0))
    except Exception:  # noqa: BLE001 — 探测不到就是不一致，由调用方报错
        return None


def _detect_cann() -> str | None:
    """03§2：只认可本进程加载的 CANN、工具包和运行时共同报告的版本。"""
    try:
        probe = importlib.import_module("torch_npu.npu.utils").get_cann_version
        versions = [probe(name) for name in ("CANN", "TOOLKIT", "RUNTIME")]
    except Exception:  # 扩展加载失败、旧接口或任一组件不可查都不能算通过。
        return None
    value = versions[0]
    if (all(type(v) is str and v == value for v in versions)
            and re.fullmatch(r"[1-9][0-9]*\.[0-9]+\.[0-9]+(?:[.-]?(?:RC|alpha|beta)[0-9]+)?", value)):
        return value
    return None


def actual_environment() -> Environment:
    """探测实际环境。只读，不联网（03§2）。"""
    lib, libver = platform.libc_ver()
    packages: dict[str, str] = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name")
        if name:
            packages.setdefault(normalize_dist(name), dist.version)
    return Environment(
        fields={
            "os": platform.system(),
            "arch": platform.machine(),
            "glibc": libver if lib == "glibc" and libver else None,
            "python": platform.python_version(),
            "npu": _detect_npu(),
            "cann": _detect_cann(),
        },
        packages=packages,
    )


def verify_env_lock(root: Path, actual: Environment | None = None) -> EnvResult | None:
    """ENV_LOCK 与实际环境逐项核对（03§2）。ENV_LOCK 不存在返回 None。"""
    cdir = root / CONTRACTS_DIR
    if cdir.is_symlink():
        raise IntegrityError("03§2：contracts 目录不能是符号链接")
    path = cdir / ENV_LOCK
    if path.is_symlink():
        raise IntegrityError("03§2：contracts/ENV_LOCK 不能是符号链接")
    if not path.exists():
        return None
    fields, pins = parse_env_lock(path)
    env = actual_environment() if actual is None else actual
    problems: list[str] = []
    for key in ENV_FIELDS:
        got = env.fields.get(key)
        if fields[key] == NONE:
            # 03§2@1.1：锁写 none 表示没有 NPU；实际探测到卡说明环境与锁不符。
            if got is not None:
                problems.append(f"{key}：锁定 none，实际 {got}")
        elif got is None:
            problems.append(f"{key}：锁定 {fields[key]}，实际无法确认")
        elif got != fields[key]:
            problems.append(f"{key}：锁定 {fields[key]}，实际 {got}")
    for name, want in sorted(pins.items()):
        got = env.packages.get(name)
        if got is None:
            problems.append(f"{name}：锁定 {want}，实际未安装")
        elif got != want:
            problems.append(f"{name}：锁定 {want}，实际 {got}")
    if problems:
        raise IntegrityError("03§2：实际环境与 ENV_LOCK 不一致，拒绝运行：" + "；".join(problems))
    unlocked = len(set(env.packages) - set(pins))
    return EnvResult(True, sha256_file(path), len(pins), unlocked, fields["profile"])


def check(root: Path | None = None, *, formal: bool = False, actual: Environment | None = None) -> IntegrityReport:
    """核对两份清单和 ENV_LOCK。不一致一律抛错；缺失时开发模式标 development，正式模式抛错。"""
    root = repo_root() if root is None else root
    contract = verify_contracts(root)
    protected = verify_protected(root)
    env = verify_env_lock(root, actual)
    missing = [
        n
        for n, r in (
            (f"{CONTRACTS_DIR}/{CONTRACT_SUMS}", contract),
            (PROTECTED_SUMS, protected),
            (f"{CONTRACTS_DIR}/{ENV_LOCK}", env),
        )
        if r is None
    ]
    if missing and formal:
        raise IntegrityError(
            "00§5.1、03§2：正式运行缺少 " + "、".join(missing) + "，拒绝运行（contracts/README.md 启用条件）"
        )
    notes: tuple[str, ...] = ()
    if missing:
        notes = ("00§5.1、03§2：缺少 " + "、".join(missing) + "：只作开发用途，不能用于正式判定（contracts/README.md 启用条件）",)
    return IntegrityReport(
        status="development" if missing else "verified",
        contract=contract or ListResult(CONTRACT_SUMS, False, None, 0),
        protected=protected or ListResult(PROTECTED_SUMS, False, None, 0),
        env=env or EnvResult(False, None, 0, 0),
        notes=notes,
    )


def require(who: str, *, root: Path | None = None, formal: bool = False) -> IntegrityReport:
    """入口在启动时调用。核对失败以退出码 2 结束；开发模式的提示写到 stderr，不污染 stdout。"""
    try:
        report = check(root, formal=formal)
    except IntegrityError as exc:
        print(f"{who}：{exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    for note in report.notes:
        print(f"{who}：{note}", file=sys.stderr)
    return report
