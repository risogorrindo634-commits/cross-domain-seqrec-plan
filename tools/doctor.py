"""环境自检。M0 的验收就是这个文件。

检查五类事：

1. **只读挂载**：`contracts/` 在运行期不可写，而且没有任何代码写它。
2. **可写白名单**：运行期只写 `--out` 和 `tools/env_policy.WRITABLE_DIRS`。
   顺带查两条 03 §1 的硬规定：不写死盘符或目录、不从环境变量读数据路径。
3. **依赖白名单**：03 §2 那一行，一个不多。装了白名单外的第三方包不算错，
   但本仓的代码 import 了它就算错。
4. **哈希清单与环境锁**：契约 1.1 的 00§5.1 要求每次启动核对 `contracts/SHA256SUMS` 和
   `PROTECTED_SHA256SUMS`，本仓原先不做哈希核对的例外已取消。按 `panel_io/integrity.py`
   核对：清单在而不一致算失败；清单不在只算警告，本仓只作开发用途（见 AGENTS.md 红线 1），
   `--strict` 下警告也算失败。`ENV_LOCK` 在时还逐项核对实际环境（03§2），不一致算失败。
5. **昇腾**：torch_npu、CANN、算子落回主机的逐项检查。没有 torch_npu 时整段跳过，
   这样 CPU 上也能跑 `doctor` 和全部测试。

用法：

    python -m tools.doctor              # 开发机：只读挂载缺失只报警告
    python -m tools.doctor --strict     # 部署环境：警告也算失败
    python -m tools.doctor --json       # 机器可读，给 rsi/guard.py 用
"""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.util
import json
import os
import platform
import re
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator, Literal

from tools.env_policy import (
    ALLOWED_IMPORTS,
    BUSINESS_PACKAGES,
    ENTRY_MODULES,
    DEPENDENCIES,
    OWN_PACKAGES,
    READONLY_DIRS,
    READONLY_READERS,
    WRITABLE_DIRS,
)

Status = Literal["pass", "warn", "fail", "skip"]

_ABS_PATH = re.compile(r"^(?:/[^\s]|[A-Za-z]:[\\/])")


@dataclass
class Check:
    name: str
    status: Status
    detail: str
    items: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """警告不算失败。要让警告也算，用 --strict，它会先把 warn 改成 fail。"""
        return self.status != "fail"


def repo_root() -> Path:
    """仓库根目录。按本文件的位置推，不读环境变量（03 §1）。"""
    return Path(__file__).resolve().parent.parent


# ------------------------------------------------------------ 静态扫描的零件


def _python_files(root: Path, packages: tuple[str, ...]) -> Iterator[Path]:
    for pkg in packages:
        d = root / pkg
        if d.is_dir():
            yield from sorted(d.rglob("*.py"))


def _business_files(root: Path, *, include_tools: bool = False) -> Iterator[Path]:
    """要扫的业务代码：各个包，加上仓库根上的两个入口（03 §1）。"""
    packages = BUSINESS_PACKAGES + (("tools",) if include_tools else ())
    yield from _python_files(root, packages)
    for name in ENTRY_MODULES:
        path = root / name
        if path.is_file():
            yield path


def _docstring_nodes(tree: ast.AST) -> set[int]:
    """文档字符串的 id 集合，静态扫描要跳过它们，不然每条注释都成了违规。"""
    out: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                if isinstance(body[0].value.value, str):
                    out.add(id(body[0].value))
    return out


def _toplevel_imports(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
    return names


def _is_stdlib(name: str) -> bool:
    """只认标准库。装不上的名字**不**当标准库放过。

    早一版这里写的是"find_spec 找不到就放过"，结果 `import requests` 在没装它的开发机上
    静默通过，等挪到装了它的机器上才炸。白名单检查的意义就是在最早的地方拦住，所以宁可
    对没见过的名字吵一声。
    """
    return name in sys.stdlib_module_names


# ------------------------------------------------------------------ 各项检查


def check_python() -> Check:
    want = (3, 11)
    got = sys.version_info[:2]
    status: Status = "pass" if got >= want else "fail"
    return Check(
        "python 版本",
        status,
        f"{platform.python_version()} on {platform.machine()}（要求 ≥ {want[0]}.{want[1]}）",
    )


def check_dependencies(*, cpu_release: bool = False) -> Check:
    missing_required: list[str] = []
    missing_optional: list[str] = []
    items: list[str] = []
    for dep in DEPENDENCIES:
        # 03§2：仅当已核验的外网档确为无卡、未锁该扩展且本机未安装时才略过。
        # 扩展存在但导入异常仍应报错；不能用无卡档掩盖损坏的安装。
        if cpu_release and dep.import_name == "torch_npu" and importlib.util.find_spec("torch_npu") is None:
            items.append("- torch_npu：无卡外网档不要求安装（03§2）")
            continue
        try:
            mod = importlib.import_module(dep.import_name)
        except Exception:
            items.append(f"- {dep.import_name}: 缺（{dep.note}）")
            (missing_required if dep.required else missing_optional).append(dep.import_name)
            continue
        version = getattr(mod, "__version__", "未报版本")
        items.append(f"- {dep.import_name}: {version}")
    if missing_required:
        return Check(
            "依赖白名单（03 §2）",
            "fail",
            "必需依赖缺失：" + "、".join(missing_required),
            items,
        )
    if missing_optional:
        return Check(
            "依赖白名单（03 §2）",
            "warn",
            f"{len(missing_optional)} 项按需依赖未装（"
            + "、".join(missing_optional)
            + "），只影响对应里程碑",
            items,
        )
    return Check("依赖白名单（03 §2）", "pass", "当前档位所需依赖均可 import", items)


def check_imports(root: Path) -> Check:
    """本仓代码不得 import 白名单外的第三方包（03 §2、§5）。"""
    bad: list[str] = []
    for path in _business_files(root, include_tools=True):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for name in sorted(_toplevel_imports(tree)):
            if name in ALLOWED_IMPORTS or name in OWN_PACKAGES or _is_stdlib(name):
                continue
            bad.append(f"- {path.relative_to(root)}: import {name}")
    if bad:
        return Check("只 import 白名单内的依赖", "fail", f"{len(bad)} 处越界 import", bad)
    return Check("只 import 白名单内的依赖", "pass", "没有白名单外的 import")


def check_no_writes_to_readonly(root: Path) -> Check:
    """静态扫描：没有任何代码提到只读目录下的路径。

    口径故意放得很粗：只读目录的名字一旦出现在业务代码的字符串字面量里就报出来，
    由人看一眼是读还是写。写一个"真的在写吗"的判定器要跟踪变量，不如让它吵一点。

    `tools/` 不在扫描范围内：策略本身就要写出这些目录的名字，扫它只会得到假阳性。
    `env_policy.READONLY_READERS` 里的文件也跳过：它们按 00§5.1 读 `contracts/`，
    `tests/test_integrity.py` 另外静态检查它们不写任何文件。
    """
    hits: list[str] = []
    for path in _business_files(root):
        if path.relative_to(root).as_posix() in READONLY_READERS:
            continue
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        skip = _docstring_nodes(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) or id(node) in skip:
                continue
            if not isinstance(node.value, str):
                continue
            if any(node.value.startswith(d) or f"/{d}/" in node.value for d in READONLY_DIRS):
                hits.append(f"- {path.relative_to(root)}:{node.lineno}: 字面量 {node.value!r}")
    if hits:
        return Check(
            "没有代码写只读目录",
            "warn",
            "有代码提到了只读目录的路径，逐条看一眼是读还是写",
            hits,
        )
    return Check("没有代码写只读目录", "pass", f"只读目录：{'、'.join(READONLY_DIRS)}")


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def check_readonly_mount(root: Path) -> Check:
    """运行期探测：contracts/ 真的不可写。开发机上是可写的，所以默认只报警告。"""
    writable: list[str] = []
    for name in READONLY_DIRS:
        d = root / name
        if not d.is_dir():
            return Check("只读挂载", "fail", f"{name}/ 不存在；M0 要求契约原文在仓里")
        # 00§5.1：只读检查本身也不能创建文件。目录不可写时仍须核对已有文件。
        if d.is_symlink() or os.access(d, os.W_OK) or any(
            p.is_symlink() or os.access(p, os.W_OK) for p in d.rglob("*")
        ):
            writable.append(name)
    if writable:
        return Check(
            "只读挂载",
            "warn",
            "这些目录现在可写：" + "、".join(writable) + "。开发机正常；部署环境要挂成只读",
            ["按 00§7，运行 RSI 的环境里 contracts/ 必须是只读挂载，不靠纪律靠挂载"],
        )
    return Check("只读挂载", "pass", "、".join(READONLY_DIRS) + " 不可写")


def check_writable_allowlist(root: Path) -> Check:
    """可写白名单：白名单内的目录能建能写，白名单外的源码目录不碰。"""
    bad: list[str] = []
    for name in WRITABLE_DIRS:
        d = root / name
        try:
            if d.resolve() != root.resolve() / name:
                raise OSError("03§1：白名单目录不能通过软链接指向别处")
            d.mkdir(parents=True, exist_ok=True)
            # 并发自检不能互删探针，也不能覆盖工作目录里的同名文件。
            with tempfile.NamedTemporaryFile(dir=d, prefix=".doctor_") as probe:
                probe.write(b"x")
        except OSError as exc:
            bad.append(f"- {name}/: 写不了（{exc.__class__.__name__}）")
    if bad:
        return Check("可写白名单", "fail", "白名单内的目录写不了", bad)
    return Check("可写白名单", "pass", "可写：" + "、".join(f"{d}/" for d in WRITABLE_DIRS) + " 加 --out")


def check_no_hardcoded_paths(root: Path) -> Check:
    """03 §1：不写死任何盘符或目录，不从环境变量读数据路径。"""
    hits: list[str] = []
    for path in _business_files(root):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        skip = _docstring_nodes(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip:
                if _ABS_PATH.match(node.value):
                    hits.append(f"- {path.relative_to(root)}:{node.lineno}: 绝对路径 {node.value!r}")
            if isinstance(node, ast.Attribute) and node.attr == "environ":
                hits.append(f"- {path.relative_to(root)}:{node.lineno}: 读 os.environ")
            if isinstance(node, ast.Call) and _call_name(node) in {"getenv"}:
                hits.append(f"- {path.relative_to(root)}:{node.lineno}: 读环境变量")
    if hits:
        return Check("不写死路径、不读环境变量（03 §1）", "fail", f"{len(hits)} 处", hits)
    return Check("不写死路径、不读环境变量（03 §1）", "pass", "业务代码里没有绝对路径和环境变量")


#: 03 §2 禁止 CUDA 专属算子和自定义算子；这几个是已知会在昇腾上静默落回主机的疑点。
#: 这张表本身就是项目产出之一（风险 3），发现一个记一个。
NPU_OPS_TO_PROBE: tuple[tuple[str, str], ...] = (
    ("scaled_dot_product_attention", "融合注意力；本仓一律显式写 matmul + softmax"),
    ("nan_to_num", "数值列清洗"),
    ("searchsorted", "分段线性嵌入要查分段点"),
    ("index_select", "枚举列查表仍用它，昇腾语义组取值使用对应矩阵"),
    ("cumsum", "指标与配对比较；分段点从 CDF 上读"),
    ("index_add", "主机分段直方图和非昇腾的按组池化，昇腾组内求和已改用矩阵乘法"),
    ("cummax", "把分段点撑开到至少 MIN_BIN_WIDTH，常数列上不除以 0（M4）"),
    ("einsum", "分段线性嵌入和注意力池化的按列缩并（M4）"),
)


def check_npu() -> list[Check]:
    if importlib.util.find_spec("torch_npu") is None:
        return [Check("昇腾环境", "skip", "没有 torch_npu，整段跳过；CPU 上这是正常的")]
    checks: list[Check] = []
    try:
        torch = importlib.import_module("torch")
        importlib.import_module("torch_npu")
    except Exception as exc:  # pragma: no cover - 只在 NPU 机器上走到
        return [Check("昇腾环境", "fail", f"torch_npu 装了但 import 失败：{exc}")]
    npu = getattr(torch, "npu", None)
    count = npu.device_count() if npu is not None and npu.is_available() else 0
    checks.append(
        Check(
            "昇腾设备",
            "pass" if count else "fail",
            f"可见 {count} 张卡",
        )
    )
    probed: list[str] = []
    for op, why in NPU_OPS_TO_PROBE:
        have = hasattr(torch, op) or hasattr(getattr(torch, "nn", None), op)
        probed.append(f"- {op}: {'有' if have else '没有'}（{why}）")
    checks.append(Check("算子逐项检查", "pass", "逐项记录，落回主机的要记进风险表", probed))
    return checks


def _load_integrity(root: Path):
    """按文件路径加载 `panel_io/integrity.py`。

    不走 `import panel_io`：包的 `__init__` 会带进 pandas，而 doctor 要在环境包装好之前也能跑
    （07§1.9）。integrity 本身只用标准库。
    """
    path = root / "panel_io" / "integrity.py"
    spec = importlib.util.spec_from_file_location("_doctor_integrity", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"找不到 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclass 需要能按名字找到模块
    spec.loader.exec_module(module)
    return module


def check_integrity(root: Path) -> Check:
    """00§5.1 的双清单哈希核对。清单缺失只算警告（开发用途），--strict 下变成失败。"""
    return _inspect_integrity(root)[0]


def _inspect_integrity(root: Path) -> tuple[Check, bool]:
    """仅核对成功后读取档位。开发目录中的未核验锁不能改变依赖要求。"""
    name = "哈希清单与环境锁（00§5.1、03§2）"
    try:
        mod = _load_integrity(root)
    except Exception as exc:  # noqa: BLE001 — 加载失败本身就是要报的问题
        return Check(name, "fail", f"加载核对模块失败：{exc}"), False
    try:
        report = mod.check(root)
        cpu = False
        if report.status == "verified" and report.env.profile == "external":
            path = root / mod.CONTRACTS_DIR / mod.ENV_LOCK
            fields, pins = mod.parse_env_lock(path)
            if mod.sha256_file(path) != report.env.env_id:
                return Check(name, "fail", "核验期间环境锁发生变化（03§2）"), False
            cpu = fields["npu"] == fields["cann"] == mod.NONE and "torch-npu" not in pins
    except (OSError, mod.IntegrityError) as exc:
        return Check(name, "fail", str(exc)), False
    items = [
        f"{r.name}：版本 {r.version}，{r.n_files} 个文件" if r.present else f"{r.name}：缺失"
        for r in (report.contract, report.protected)
    ]
    env = report.env
    items.append(
        f"ENV_LOCK：env_id {env.env_id[:12]}，锁定 {env.n_packages} 个包，与实际环境一致"
        if env.present
        else "ENV_LOCK：缺失，未核对实际环境（03§2）"
    )
    if report.status == "development":
        return Check(name, "warn", "；".join(report.notes), items), False
    return Check(name, "pass", "两份清单与磁盘一致，实际环境与 ENV_LOCK 一致", items), cpu


def run_checks(root: Path | None = None, *, strict: bool = False, work_root: Path | None = None) -> list[Check]:
    root = root or repo_root()
    integrity, cpu = _inspect_integrity(root)
    checks = [
        check_python(),
        check_dependencies(cpu_release=cpu),
        check_imports(root),
        check_readonly_mount(root),
        check_no_writes_to_readonly(root),
        check_writable_allowlist(work_root or root),
        check_no_hardcoded_paths(root),
        integrity,
        *check_npu(),
    ]
    if strict:
        checks = [
            Check(c.name, "fail", c.detail, c.items) if c.status == "warn" else c for c in checks
        ]
    return checks


_MARK = {"pass": "✓", "warn": "!", "fail": "✗", "skip": "-"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="环境自检（M0）")
    parser.add_argument("--strict", action="store_true", help="警告也算失败，部署环境用这个")
    parser.add_argument("--json", action="store_true", help="机器可读输出")
    parser.add_argument("--root", type=Path, default=None, help="仓库根，默认按本文件位置推")
    parser.add_argument("--work-root", type=Path, help="07§1.7：写入探针的工作目录，允许代码只读安装")
    parser.add_argument("--integrity-only", action="store_true", help="只返回 00§5.1 双清单及 03§2 环境核对 JSON")
    args = parser.parse_args(argv)

    if args.integrity_only:
        root = args.root or repo_root()
        try:
            # RSI 只读机器可读的原始核验结果，不重复实现清单解析或依赖检查。
            mod = _load_integrity(repo_root())
            result = mod.check(root, formal=args.strict)
        except (ValueError, OSError, RuntimeError) as exc:
            print(exc, file=sys.stderr)
            return 1
        print(json.dumps(result.to_json(), ensure_ascii=False))
        return 0

    checks = run_checks(args.root, strict=args.strict, work_root=args.work_root)
    failed = [c for c in checks if not c.ok]

    if args.json:
        payload = {
            "ok": not failed,
            "strict": args.strict,
            "checks": [asdict(c) for c in checks],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for c in checks:
            print(f"{_MARK[c.status]} {c.name}: {c.detail}")
            for item in c.items:
                print(f"    {item}")
        print()
        print("doctor: 全部通过" if not failed else f"doctor: {len(failed)} 项没过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
