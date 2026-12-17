"""00§5.1 的双清单哈希核对。

**受保护组件。** 本模块属于受保护包（00§5.1、03§5）。按 00§5.2#1，它只能由受保护组件
维护者修改；本版由 Agent 起草，须经维护者和另一名评审人复核后再采用，不得原样提交。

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

尚未覆盖：启动器（本仓还没有）、登记工具、`ENV_LOCK` 与实际环境的逐项核对（03§2）、
只读挂载的可信发布副本的位置（00§5.1）。
"""

from __future__ import annotations

import hashlib
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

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

#: 受保护包的范围（项目负责人的决定）。启动器和登记工具还不存在，存在后要加进来。
PROTECTED_DIRS: tuple[str, ...] = ("evaluator", "panel_io", "adapters")

#: 不参与核对的派生文件：解释器缓存。别的文件一律要登记，多一个也算不一致。
_IGNORED_DIRS = frozenset({"__pycache__"})
_IGNORED_SUFFIXES = (".pyc", ".pyo")

_LINE = re.compile(r"^([0-9a-f]{64}) [ *](.+)$")
_HEADER = {"contract": "contract-set", "protected": "protected-package"}
_VERSION = re.compile(r"^# (contract-set|protected-package) (\S+)$")
_CONTRACT_HEAD = re.compile(r"^版本 (\S+) ·")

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
class IntegrityReport:
    status: Status
    contract: ListResult
    protected: ListResult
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
    sums = cdir / CONTRACT_SUMS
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


def protected_files(root: Path) -> set[str]:
    """磁盘上受保护包的全部文件（相对根目录），去掉解释器缓存。"""
    out: set[str] = set()
    for d in PROTECTED_DIRS:
        base = root / d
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
            out.add("/".join(rel_parts))
    return out


def verify_protected(root: Path) -> ListResult | None:
    """核对受保护包根目录下的 `PROTECTED_SHA256SUMS`。多文件、少文件、改文件都算不一致。"""
    sums = root / PROTECTED_SUMS
    if not sums.exists():
        return None
    version, entries = parse_sums(sums, "protected")
    outside = sorted(r for r in entries if r.split("/", 1)[0] not in PROTECTED_DIRS)
    on_disk = protected_files(root)
    unlisted = sorted(on_disk - set(entries))
    problems = [f"{r}：不在受保护包范围内" for r in outside]
    problems += [f"{r}：未登记" for r in unlisted]
    problems += _compare(root, entries)
    if problems:
        raise IntegrityError("00§5.1：PROTECTED_SHA256SUMS 核对失败，拒绝运行：" + "；".join(problems))
    return ListResult(PROTECTED_SUMS, True, version, len(entries))


def check(root: Path | None = None, *, formal: bool = False) -> IntegrityReport:
    """核对两份清单。不一致一律抛错；缺清单时开发模式标 development，正式模式抛错。"""
    root = repo_root() if root is None else root
    contract = verify_contracts(root)
    protected = verify_protected(root)
    missing = [n for n, r in ((f"{CONTRACTS_DIR}/{CONTRACT_SUMS}", contract), (PROTECTED_SUMS, protected)) if r is None]
    if missing and formal:
        raise IntegrityError(
            "00§5.1：正式运行缺少 " + "、".join(missing) + "，拒绝运行（contracts/README.md 启用条件）"
        )
    notes: tuple[str, ...] = ()
    if missing:
        notes = ("00§5.1：缺少 " + "、".join(missing) + "：只作开发用途，不能用于正式判定（contracts/README.md 启用条件）",)
    return IntegrityReport(
        status="development" if missing else "verified",
        contract=contract or ListResult(CONTRACT_SUMS, False, None, 0),
        protected=protected or ListResult(PROTECTED_SUMS, False, None, 0),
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
