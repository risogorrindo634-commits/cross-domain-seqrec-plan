"""环境策略：依赖白名单、只读路径、可写白名单。

这个文件是 `tools/doctor.py` 的唯一事实来源，单独拆出来是为了让测试能直接读它，
也为了改白名单时只改一处。

依赖白名单来自契约 03 §2，一字不多。要加一项，先改内网契约、重走导出审批，
再改这里——顺序不能反。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# ---------------------------------------------------------------- 依赖白名单

Role = Literal["core", "panel", "model", "gbdt"]


@dataclass(frozen=True)
class Dependency:
    """白名单里的一项。`import_name` 是 import 时写的名字，可能和包名不同。"""

    import_name: str
    dist_name: str
    role: Role
    required: bool
    note: str


# 03 §2：Python 标准库、numpy、pandas、pyarrow、torch、torch_npu、
# scikit-learn、lightgbm、safetensors。
DEPENDENCIES: tuple[Dependency, ...] = (
    Dependency("numpy", "numpy", "core", True, "数组与指标计算"),
    Dependency("pandas", "pandas", "core", True, "面板表与预测文件"),
    Dependency("pyarrow", "pyarrow", "panel", False, "parquet 读写；缺了只能走内存表"),
    Dependency("torch", "torch", "model", False, "模型层；M3 起必需"),
    Dependency("torch_npu", "torch_npu", "model", False, "昇腾后端；只在 NPU 机器上有"),
    Dependency("sklearn", "scikit-learn", "gbdt", False, "GBDT 上限的参照实现"),
    Dependency("lightgbm", "lightgbm", "gbdt", False, "GBDT 上限"),
    Dependency("safetensors", "safetensors", "model", False, "权重保存，03 §1 禁止 pickle"),
)

ALLOWED_IMPORTS: frozenset[str] = frozenset(d.import_name for d in DEPENDENCIES)

#: 本仓自己的顶层包。03 §5：不 import 包外代码。
OWN_PACKAGES: frozenset[str] = frozenset(
    {"panel_io", "evaluator", "tools", "adapters", "model", "gbdt", "ledger", "rsi", "launcher"}
    #: 两个入口是顶层模块，不是包。`tools/selftest.py` import 它们，白名单检查要认。
    | {m.removesuffix(".py") for m in ("train.py", "predict.py")}
)

#: 两个对外入口（03 §1）。它们在仓库根上，不属于任何包，所以静态扫描要单独带上它们
#: ——入口恰恰是最该查「只从显式参数读取」这条的地方。
ENTRY_MODULES: tuple[str, ...] = ("train.py", "predict.py")

#: 业务代码所在的目录，静态扫描只看这些（tests/ 和 tools/ 另有规矩）。
BUSINESS_PACKAGES: tuple[str, ...] = (
    "launcher",
    "panel_io",
    "evaluator",
    "adapters",
    "model",
    "gbdt",
    "ledger",
    "rsi",
)

# ---------------------------------------------------------------- 路径策略

#: 任何代码都不写这些目录（00§7：RSI 代理对 contracts/ 只读；本仓把它推到全仓）。
READONLY_DIRS: tuple[str, ...] = ("contracts",)

#: 允许在代码里写出只读目录名的业务文件（相对仓库根）。它们必须只读不写：
#: `panel_io/integrity.py` 要按 00§5.1 读 `contracts/SHA256SUMS` 核对契约集。
#: `tests/test_integrity.py` 静态检查这些文件里没有任何写文件的调用，豁免只针对「提到」不针对「写」。
READONLY_READERS: tuple[str, ...] = ("panel_io/integrity.py",)

#: 可写白名单。除了命令行 `--out` 指定的目录，运行期只写这几处（03 §1）。
#: 其余路径一律只读。注意：这是"相对仓库根"的名字，部署时由挂载决定实际位置。
# ledger 是导入路径。运行日志、搜索历史和草稿一律放在外部工作目录。
WRITABLE_DIRS: tuple[str, ...] = ("out", "runs", "recipes/auto", "tmp")

#: 交付进内网的目录（00§6）。rsi/ 不随包走。两个入口是顶层文件，见 ENTRY_MODULES。
DELIVERED_DIRS: tuple[str, ...] = (
    "contracts",
    "launcher",
    "panel_io",
    "adapters",
    "model",
    "recipes",
    "evaluator",
    "gbdt",
    "ledger",
    "tools",
)


def host_only(name: str) -> bool:
    """07§1.5：仅供宿主使用的相对路径。只排除已声明的位置，不能按文件名过滤。"""
    return name in {"tools/m9_fixture.py", "recipes/README.md"} or name.startswith(("recipes/auto/", "rsi/"))


def delivered_python(name: str) -> bool:
    """03§5、07§1：问题草案从检出与从代码包取到的 Python 源文件范围应相同。"""
    directory, sep, _ = name.partition("/")
    if not sep:
        return name in ENTRY_MODULES
    return (directory in DELIVERED_DIRS and directory not in READONLY_DIRS and directory != "recipes"
            and name.endswith(".py") and not host_only(name))
