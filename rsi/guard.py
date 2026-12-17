"""00§5.1、03§1：只通过外部 CLI 核验发布状态。工作目录从不放在可导入代码内。"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys

from tools.env_policy import DELIVERED_DIRS, ENTRY_MODULES, READONLY_DIRS

from rsi.schema import Blocked, decode, digest, file_hash, identifier, plain, read, require


SOURCE = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Runtime:
    code: Path
    work: Path
    ledger: Path
    integrity: dict
    source_sha256: str
    version: str
    environment: str | None

    def identity(self) -> dict:
        return {"version": self.version, "env_id": self.environment, "integrity": self.integrity["status"],
                "protected_version": self.integrity["protected"]["version"],
                "delivered_source_sha256": self.source_sha256}


def argv(module: str, *args, slot: int | None = None) -> list[str]:
    require(module in {"tools.doctor", "tools.m9_fixture", "tools.selftest", "launcher",
                       "panel_io.cli", "evaluator.cli"}, "03§1：未授权的入口", "POLICY_BLOCKED")
    cmd = ["env", "-u", "PYTHONPATH", "-u", "PYTHONHOME"]
    if slot is not None:
        cmd.append(f"ASCEND_RT_VISIBLE_DEVICES={slot}")
    return [*cmd, sys.executable, "-EsB", "-m", module, *map(str, args)]


def _capture(cmd, code: Path) -> bytes:
    result = subprocess.run(cmd, cwd=code, capture_output=True, timeout=120)
    if result.returncode:
        raise Blocked("00§5.1、03§2：发布核对失败。" + result.stderr.decode(errors="replace")[-500:],
                      "POLICY_BLOCKED")
    return result.stdout


def check_publication(code: Path, trust: Path | None, report: dict) -> None:
    """00§5.1：本地自洽的清单仍须与发布账号提供的独立只读副本一致。"""
    require(trust is not None, "00§5.1：正式启动需要独立发布副本 --trust-root", "POLICY_BLOCKED")
    trust = plain(trust)
    disjoint(code, trust)
    control = Path(READONLY_DIRS[0])
    names = (control / "SHA256SUMS", control / "ENV_LOCK", Path("PROTECTED_SHA256SUMS"))
    require(report["contract"]["name"] == names[0].name and report["protected"]["name"] == names[2].name,
            "00§5.1：发布清单名称异常", "POLICY_BLOCKED")
    for root in (trust, trust / control):
        require(plain(root).is_dir() and not os.access(root, os.W_OK),
                "00§5.1：可信发布目录缺失或可写", "POLICY_BLOCKED")
    for name in names:
        path = plain(trust / name)
        require(path.is_file() and not os.access(path, os.W_OK) and not path.samefile(code / name)
                and file_hash(path) == file_hash(code / name), "00§5.1：发布副本可写、同源或不一致", "POLICY_BLOCKED")


def integrity(code: Path, *, formal: bool, trust: Path | None = None) -> dict:
    strict = ["--strict"] if formal else []
    report = decode(_capture(argv("tools.doctor", "--integrity-only", *strict), code))
    require(report["status"] in ("development", "verified"), "00§5.1：未知发布状态", "POLICY_BLOCKED")
    if formal or report["status"] == "verified":
        require(report["status"] == "verified" and report["protected"]["present"]
                and report["contract"]["present"] and report["env"]["present"],
                "00§5.1：正式启动缺少可信发布附件", "POLICY_BLOCKED")
        check_publication(code, trust, report)
        for file in (code, code / report["protected"]["name"]):
            require(file.exists() and not file.is_symlink() and not os.access(file, os.W_OK),
                    "00§5.1：正式包根目录或受保护清单可写", "POLICY_BLOCKED")
        for name in (*READONLY_DIRS, "launcher", "evaluator", "panel_io", "adapters"):
            root = code / name
            require(root.is_dir() and not root.is_symlink() and not os.access(root, os.W_OK)
                    and not any(p.is_symlink() or os.access(p, os.W_OK) for p in root.rglob("*")),
                    "00§5.1：受保护目录存在可写文件或链接", "POLICY_BLOCKED")
    else:
        require(trust is None, "00§5.1：已指定可信副本，不能降级到开发模式", "POLICY_BLOCKED")
    return report


def code_digest(root: Path) -> str:
    files = [root / entry for entry in ENTRY_MODULES]
    for directory in DELIVERED_DIRS:
        if directory in READONLY_DIRS or directory == "recipes":
            continue
        base = plain(root / directory)
        require(base.is_dir(), f"03§5：交付目录缺失 {directory}")
        for path in base.rglob("*"):
            require(not path.is_symlink(), "00§5：交付目录不接受链接", "POLICY_BLOCKED")
            if path.suffix == ".py":
                files.append(path)
    return digest({p.relative_to(root).as_posix(): file_hash(p) for p in files})


def installed(root: Path) -> tuple[str, str | None]:
    if not (root / ".installed.json").exists():
        # 开发检出也只接受干净工作区。已安装包没有 Git，走下方逐文件核对。
        require((root / ".git").exists(), "07§1.5：需要 Git 检出或安装完成标记", "POLICY_BLOCKED")
        changes = _capture(["git", "status", "--porcelain", "--untracked-files=normal"], root)
        require(not changes, "07§1.5：开发检出有未提交变更", "POLICY_BLOCKED")
        return _capture(["git", "rev-parse", "HEAD"], root).decode().strip(), None
    record = read(root / ".installed.json")
    require(record["kind"] == "code" and record["version"] == root.name, "07§1.2：安装记录与版本目录不符")
    files = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_symlink() or p.is_file()}
    require(files == {".installed.json", *record["files"]}, "07§1.5：代码包文件集不符", "POLICY_BLOCKED")
    for name, entry in record["files"].items():
        require(file_hash(plain(root / name)) == entry["sha256"], "07§1.5：代码包文件不符", "POLICY_BLOCKED")
    env_root = Path(sys.prefix).resolve().parent
    require((env_root / ".installed.json").is_file(), "07§1.2：须使用配套离线包的解释器", "POLICY_BLOCKED")
    env = read(env_root / ".installed.json")
    require(env["kind"] == "env" and env["profile"] == record["profile"]
            and env["env_id"] == env_root.name and Path(sys.prefix).resolve() == env_root / "venv"
            and env["env_id"] == record["env_id"] == file_hash(env_root / env["lock"])
            == file_hash(root / record["lock"]), "07§1.2：解释器与代码包环境编号不匹配", "POLICY_BLOCKED")
    return record["version"], record["env_id"]


def disjoint(*roots: Path) -> None:
    for i, root in enumerate(roots):
        plain(root)
        for other in roots[:i]:
            require(not (root.is_relative_to(other) or other.is_relative_to(root)),
                    "03§1：工作区、日志、代码和输入必须分开", "POLICY_BLOCKED")


def start(code: Path, work: Path, ledger: Path, *, formal: bool = False, trust: Path | None = None) -> Runtime:
    code, work, ledger = map(plain, (code, work, ledger))
    disjoint(code, work, ledger)
    disjoint(SOURCE, work, ledger)
    if trust is not None:
        disjoint(plain(trust), work, ledger)
    report = integrity(code, formal=formal, trust=trust)
    version, env_id = installed(code)
    if report["status"] == "verified":
        require(env_id and env_id == report["env"]["env_id"], "03§2：代码包与审批锁不符", "POLICY_BLOCKED")
    return Runtime(code, work, ledger, report, code_digest(code), version, env_id)


def development(runtime: Runtime, policy: dict) -> None:
    """没有独立登记服务时，不能用本机测试密钥替评审人签批或自行放行。"""
    require(runtime.integrity["status"] == "development" and policy["scope"] == "synthetic"
            and policy["mode"] == "supervised" and policy["backend"] == "cpu",
            "00§4–5：开发入口只允许受监督的 CPU 合成演练", "POLICY_BLOCKED")


def panel_spec(root: Path, name: str, role: str, task: str) -> dict:
    """只核对视图与回执，不打开标签表、完整面板或原始未来区间。"""
    parts = name.split("/")
    require(role in ("train", "inference") and len(parts) == 2, "01§5：非法视图角色或标识", "POLICY_BLOCKED")
    identifier(parts[0])
    identifier(task)
    view = plain(root / identifier(parts[1]))
    receipt = read(view / "receipt.json")
    meta = read(view / "meta.json")
    require(receipt["role"] == role and receipt["validated"] == name == f"{meta['dataset']}/{meta['anchor']}",
            "01§5：视图标识与角色不符", "PREMISE_FAILED")
    names = {"meta.json", "static.parquet"}
    names.add("labels.parquet" if role == "train" else f"eval_users/{task}.parquet")
    actual = set()
    for p in view.rglob("*"):
        rel = p.relative_to(view).as_posix()
        require(not p.is_symlink(), "01§4：视图含链接", "PREMISE_FAILED")
        if p.is_dir() or rel == "receipt.json":
            continue
        require(rel in names or (p.parent == view / "features" and p.suffix == ".parquet"),
                f"03§1.1：视图有未授权的文件 {rel}", "PREMISE_FAILED")
        actual.add(rel)
    require(names <= actual == set(receipt["files"]) and any(p.startswith("features/") for p in actual),
            "01§10：视图文件集已改变", "PREMISE_FAILED")
    for rel in actual - {"labels.parquet"}:
        require(file_hash(view / rel) == receipt["files"][rel], "01§10：视图内容已改变", "PREMISE_FAILED")
    require(len(meta["tasks"]) == 1 and meta["tasks"][0]["name"] == task
            and not {"n_population", "positive_rate", "test_labels"} & meta["tasks"][0].keys(),
            "01§5：任务或元数据投影越界", "PREMISE_FAILED")
    t = meta["tasks"][0]
    require(meta["feature_end"] < t["label_start"] <= t["label_end"] <= t["available_at"],
            "01§9：标签可用期错误", "PREMISE_FAILED")
    # 不同锚点的静态列可用期会沿时间轴移动。逐期核对截止期，结构摘要只比较定义。
    require(all(col["available_at"] <= meta["feature_end"] for col in meta["static"]),
            "01§7：静态列尚不可用", "PREMISE_FAILED")
    require(all(record["max_period"] <= meta["feature_end"] for record in meta.get("fitted", [])),
            "01§9：面板拟合使用了未来区间", "PREMISE_FAILED")
    columns = [meta["columns"], [{k: v for k, v in c.items() if k != "available_at"} for c in meta["static"]]]
    return {"panel": name, "view_sha256": digest(receipt), "feature_end": meta["feature_end"],
            "available_at": t["available_at"], "columns_sha256": digest(columns),
            "contract_version": meta["contract_version"],
            "eval_users": t["eval_users"]["sha256"] if role == "inference" else None}
