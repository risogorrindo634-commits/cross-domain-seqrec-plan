"""00§5.2@1.3、AGENTS.md 第七节：按改动文件判定合并级别，供 CI 和审计工作流使用。

    python3 -m tools.merge_scope --base <基线提交> --head <候选提交>
    python3 -m tools.merge_scope --files <路径> [<路径> ...]

输出一行 JSON：每个文件的级别、整体级别（取最严的一级），以及 ``version_bump_missing``：改了受保护包，
但 ``PROTECTED_VERSION`` 没在本次改动里加一。给了 ``--base/--head`` 时按两端文件内容核对，必须是正整数且
恰好比合并基线大 1（00§5.2#2@1.3「版本号在受审提交内加一」）；只给 ``--files`` 时只能看路径。
受保护包只有这一个版本号，审计、发布和 ``PROTECTED_SHA256SUMS`` 都读它。级别从宽到严：

- ``ordinary``：模型、配方、非受保护代码、测试和文档。即 00§5.2#2@1.3 的「经审定的变更类别」：
  `audit` 闸门据此批准，检查全绿后自动合并。
- ``protected``：受保护包（`panel_io.integrity.PROTECTED_DIRS`）、``PROTECTED_VERSION``，以及 1.3 要求
  逐版全量审计的发布链（`tools/publish.py`、`tools/bundle.py`、`tools/offline.py`）和依赖白名单与
  可写白名单及其核查（`pyproject.toml`、`tools/env_policy.py`、`tools/doctor.py`，03§2）。
  逐版全量审计（00§5.2#2@1.3）。授权与预算计量的部署端单写者 `tools/mandate.py`（03§4.2）同样按受保护处理：
  它不在受保护包目录里，但改它就是改写预算计量，00§5.2#10@1.3 不许自动放行。1.3 允许的轻量级要求闸门能用旧实现核对等价，这个闸门还没有，
  按“闸门无法证明等价时转全量审计”处理。
- ``owner``：``contracts/``、``.github/``、本文件、``AGENTS.md``、``tools/check.py``（必需检查跑的就是它）。契约只接受审批版原文同步（00§7），
  闸门和合并规则不能由待审版本自行放行（00§5.2#10@1.3），这一级只由研究负责人合入。

判定只看实际改动的路径，不采信 PR 标题或起草者自述（00§5.2#2@1.3）。重命名按新旧两个路径都算。
审计工作流用基线上的这份文件判定，PR 改不了判定它自己的规则。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path
import subprocess
import sys


def _protected_dirs() -> tuple[str, ...]:
    # 按文件路径加载 integrity，不走 `import panel_io`：包的 __init__ 会带进 pandas，
    # 而审计工作流只装解释器、不装依赖（与 tools.doctor._load_integrity 同理）。
    path = Path(__file__).resolve().parents[1] / "panel_io" / "integrity.py"
    spec = importlib.util.spec_from_file_location("_merge_scope_integrity", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclass 需要能按名字找到模块
    spec.loader.exec_module(module)
    return tuple(module.PROTECTED_DIRS)


PROTECTED_DIRS = _protected_dirs()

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
    touched = any(p.removeprefix("./").split("/", 1)[0] in PROTECTED_DIRS for p in files)
    missing = touched and VERSION_FILE not in {p.removeprefix("./") for p in files}
    if touched and not missing and versions is not None:
        missing = not bumped(*versions)
    return dict(level=overall, files=files, version_bump_missing=missing)


def changed(base: str, head: str) -> list[str]:
    out = subprocess.run(["git", "diff", "--name-status", "--no-renames", f"{base}...{head}"],
                         check=True, capture_output=True, text=True).stdout
    return [line.split("\t", 1)[1] for line in out.splitlines() if "\t" in line]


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
            result = classify(changed(args.base, args.head), versions(args.base, args.head))
    except (ValueError, subprocess.CalledProcessError) as exc:
        print(f"merge_scope：{exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
