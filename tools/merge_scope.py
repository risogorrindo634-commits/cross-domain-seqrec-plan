"""00§5.1–5.2：主干按完整差异分级，取最严一级，不执行候选代码。

    python3 -m tools.merge_scope --base <基线> --head <候选>
    python3 -m tools.merge_scope --files <路径> ...

仅凭路径不能证明等价。受保护包改动须将 PROTECTED_VERSION 恰好加一。
equivalent 仅表示代码结构等价，自动批准还要求 checks 同输入对照和完整验收通过。
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

if not __package__:  # 兼容直接运行 tools/merge_scope.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.doctor import _load_integrity, repo_root

_integrity = _load_integrity(repo_root())
PROTECTED_DIRS = _integrity.PROTECTED_DIRS
QUEUE_POLICY = _integrity.QUEUE_POLICY

LEVELS = ("ordinary", "protected", "owner")

#: 只由研究负责人合入的路径。目录以 / 结尾，其余按完整路径比较。
OWNER_PATHS: tuple[str, ...] = ("contracts/", ".github/", "tools/merge_scope.py", "AGENTS.md", "tools/check.py")
#: 受保护包之外、同样按受保护改动处理的路径：版本号、发布链和白名单（00§5.2#2@1.3、03§2）。
PROTECTED_EXTRA: tuple[str, ...] = ("PROTECTED_VERSION", "tools/publish.py", "tools/bundle.py", "tools/offline.py",
                                    "tools/env_policy.py", "tools/doctor.py", "pyproject.toml", "tools/mandate.py")
VERSION_FILE = "PROTECTED_VERSION"


def _match(path: str, patterns: tuple[str, ...]) -> bool:
    return any(path.startswith(p) if p.endswith("/") else path == p for p in patterns)


def level(path: str) -> str:
    path = path.removeprefix("./")
    if path == QUEUE_POLICY:
        return "ordinary"
    if _match(path, OWNER_PATHS):
        return "owner"
    if path.split("/", 1)[0] in PROTECTED_DIRS or _match(path, PROTECTED_EXTRA):
        return "protected"
    return "ordinary"


def parse_version(text: str | None) -> int | None:
    """00§5.2#2@1.3：受保护包版本是正整数，每次受审改动加一。格式不对返回 None，按没加处理。"""
    if text is None:
        return None
    text = text.strip()
    return int(text) if re.fullmatch(r"[1-9][0-9]*", text) else None


def bumped(before: str | None, after: str | None) -> bool:
    """新版本须恰好比基线大 1；基线还没有版本文件时，新版本须是 1。降号、不变、跳号都不算。"""
    old, new = parse_version(before), parse_version(after)
    if new is None or (before is not None and old is None):
        return False
    return new == (old or 0) + 1


def classify(paths: list[str], versions: tuple[str | None, str | None] | None = None) -> dict:
    if not paths:
        # 没有改动的 PR 不放行：空差异多半是取差异出错，不是真的没改。
        raise ValueError("AGENTS.md 第七节：读不到改动文件，不判定合并级别")
    files = {p: level(p) for p in sorted(set(paths))}
    overall = max(files.values(), key=LEVELS.index)
    # 00§5.2#2@1.3：改了受保护包就要在同一提交内加版本号，PROTECTED_SHA256SUMS 才对得上号。
    protected = {p.removeprefix("./") for p, v in files.items() if v == "protected"}
    touched = bool(protected.difference(PROTECTED_EXTRA))
    missing = touched and (VERSION_FILE not in protected
                           or versions is not None and not bumped(*versions))
    return dict(level=overall, files=files, version_bump_missing=missing)


def changed(base: str, head: str) -> list[str]:
    return list(_changes(base, head))


def _changes(base: str, head: str) -> dict[str, list[str]]:
    # 不合并改名，保留文件模式和两端对象。NUL 分隔避免带中文、制表符的路径被 Git 转义。
    raw = subprocess.check_output(["git", "diff", "--raw", "-z", "--no-abbrev", "--no-renames",
                                   f"{base}...{head}"]).split(b"\0")[:-1]
    return {path.decode(): meta[1:].decode().split() for meta, path in zip(raw[::2], raw[1::2], strict=True)}


def review(base: str, head: str) -> dict:
    changes = _changes(base, head)
    result = classify(list(changes), versions(base, head))
    # 00§5.1：仅普通队列策略内容可调，不能用链接、移除等方式替换它。
    if QUEUE_POLICY in changes and changes[QUEUE_POLICY][:2] != ["100644", "100644"]:
        result["files"][QUEUE_POLICY] = "protected"
        result["level"] = max(result["files"].values(), key=LEVELS.index)
    if result["level"] == "protected" and not result["version_bump_missing"]:
        result["equivalent"] = _equivalent(changes)
    return result


def _equivalent(changes):
    """00§5.2：只认原有适配器说明和受保护 Python 文件的等价改写。"""
    if VERSION_FILE not in changes or len(changes) < 2:
        return False
    for path, (old_mode, new_mode, old, new, status) in changes.items():
        if status != "M" or old_mode != new_mode or old_mode not in ("100644", "100755"):
            return False
        if path == VERSION_FILE or (path.startswith("adapters/") and path.endswith(".md")):
            continue
        if path.split("/", 1)[0] not in PROTECTED_DIRS or not path.endswith(".py"):
            return False
        try:
            before, after = (ast.dump(ast.parse(subprocess.check_output(["git", "cat-file", "blob", oid])))
                             for oid in (old, new))
        except (SyntaxError, ValueError, RecursionError):
            return False
        if before != after:
            return False
    return True


def versions(base: str, head: str) -> tuple[str | None, str | None]:
    """取合并基线和候选上的 PROTECTED_VERSION；基线与 changed() 的三点差异一致。"""
    fork = subprocess.run(["git", "merge-base", base, head], check=True, capture_output=True,
                          text=True).stdout.strip()

    def show(ref: str) -> str | None:
        out = subprocess.run(["git", "show", f"{ref}:{VERSION_FILE}"], capture_output=True, text=True)
        return out.stdout if out.returncode == 0 else None
    return show(fork), show(head)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="merge_scope", description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--files", nargs="+")
    group.add_argument("--base")
    parser.add_argument("--head")
    args = parser.parse_args(argv)
    if args.base and not args.head:
        parser.error("--base 需要同时给 --head")
    try:
        if args.files:
            result = classify(args.files)
        else:
            result = review(args.base, args.head)
    except (ValueError, subprocess.CalledProcessError) as exc:
        print(f"merge_scope：{exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
