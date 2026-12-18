"""00§5.1、03§1：只通过外部 CLI 核验发布状态。工作目录从不放在可导入代码内。"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import sys

from tools.env_policy import DELIVERED_DIRS, ENTRY_MODULES, READONLY_DIRS, delivered_python, host_only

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
                "release_profile": self.integrity.get("env", {}).get("profile"),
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


def _attachments() -> tuple[Path, ...]:
    control = Path(READONLY_DIRS[0])
    return control / "SHA256SUMS", control / "ENV_LOCK", Path("PROTECTED_SHA256SUMS")


def check_publication(code: Path, trust: Path | None, report: dict | None = None) -> None:
    """00§5.1：本地自洽的清单仍须与发布账号提供的独立只读副本一致。"""
    require(trust is not None, "00§5.1：正式启动需要独立发布副本 --trust-root", "POLICY_BLOCKED")
    trust = plain(trust)
    disjoint(code, trust)
    names = _attachments()
    if report is not None:
        require(report["contract"]["name"] == names[0].name and report["protected"]["name"] == names[2].name,
                "00§5.1：发布清单名称异常", "POLICY_BLOCKED")
    for root in (trust, trust / names[0].parent):
        require(plain(root).is_dir() and not os.access(root, os.W_OK),
                "00§5.1：可信发布目录缺失或可写", "POLICY_BLOCKED")
    for name in names:
        path = plain(trust / name)
        target = plain(code / name)
        require(path.is_file() and target.is_file() and not os.access(path, os.W_OK) and not path.samefile(target)
                and file_hash(path) == file_hash(target), "00§5.1：发布附件缺失、可写、同源或不一致", "POLICY_BLOCKED")


def _readonly(code: Path) -> None:
    # 先看权限。只核对受保护目录会漏掉启动时最先导入的 tools 包。
    require(not os.access(code, os.W_OK) and all((code / name).is_dir() for name in
            (*READONLY_DIRS, "launcher", "evaluator", "panel_io", "adapters", "tools"))
            and not any(p.is_symlink() or os.access(p, os.W_OK) for p in code.rglob("*")),
            "00§5.1、07§1.7：发布目录不完整、可写或含链接", "POLICY_BLOCKED")


def _integrity(code: Path, *, formal: bool, trust: Path | None) -> dict:
    if formal:
        check_publication(code, trust)
        _readonly(code)
    strict = ["--strict"] if formal else []
    report = decode(_capture(argv("tools.doctor", "--integrity-only", *strict), code))
    require(report["status"] in ("development", "verified"), "00§5.1：未知发布状态", "POLICY_BLOCKED")
    if formal:
        require(report["status"] == "verified" and report["protected"]["present"]
                and report["contract"]["present"] and report["env"]["present"],
                "00§5.1：正式启动缺少可信发布附件", "POLICY_BLOCKED")
        check_publication(code, trust, report)
    else:
        require(trust is None and report["status"] == "development",
                "00§5.1：开发检出与正式发布不可混用", "POLICY_BLOCKED")
    return report


def code_digest(root: Path) -> str:
    """07§1.5：只绑定可交付的 Python 实现。宿主演练器独立更新，不改变候选或问题编号。"""
    root = plain(root)
    files = [root / entry for entry in ENTRY_MODULES]
    for directory in DELIVERED_DIRS:
        if directory in READONLY_DIRS or directory == "recipes":
            continue
        base = plain(root / directory)
        require(base.is_dir(), f"03§5：交付目录缺失 {directory}")
        for path in base.rglob("*"):
            require(not path.is_symlink(), "00§5：交付目录不接受链接", "POLICY_BLOCKED")
            if delivered_python(path.relative_to(root).as_posix()):
                files.append(path)
    return digest({p.relative_to(root).as_posix(): file_hash(p) for p in files})


def installed(root: Path) -> tuple[str, str | None, str]:
    root = plain(root)
    marker = plain(root / ".installed.json")
    if not marker.exists():
        # 开发检出也只接受干净工作区。已安装包没有 Git，走下方逐文件核对。
        require((root / ".git").exists(), "07§1.5：需要 Git 检出或安装完成标记", "POLICY_BLOCKED")
        changes = _capture(["git", "status", "--porcelain", "--untracked-files=normal"], root)
        require(not changes, "07§1.5：开发检出有未提交变更", "POLICY_BLOCKED")
        return _capture(["git", "rev-parse", "HEAD"], root).decode().strip(), None, "development"
    record = read(marker)
    locks = {"development": "development.lock", "release": "runtime.lock"}
    require(record["kind"] == "code" and record["format"] == 1 and record["version"] == root.name
            and re.fullmatch("[0-9a-f]{7}-[1-9][0-9]*", root.name)
            and isinstance(record["commit"], str) and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", record["commit"])
            and record["commit"].startswith(root.name[:7]) and record["profile"] in locks
            and record["lock"] == locks[record["profile"]] and record["lock"] in record["files"],
            "07§1.2、§1.6：安装记录与版本目录不符", "POLICY_BLOCKED")
    present = [(root / p).is_file() for p in _attachments()]
    require(all(flag == (record["profile"] == "release") for flag in present),
            "00§5.1：安装类型与三份发布附件不一致，禁止降级", "POLICY_BLOCKED")
    files = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_symlink() or p.is_file()}
    require(files == {".installed.json", *record["files"]}, "07§1.5：代码包文件集不符", "POLICY_BLOCKED")
    for name, entry in record["files"].items():
        require(not host_only(name) and (not name.endswith(".py") or delivered_python(name)),
                "07§1.5：安装包夹带宿主文件或交付范围外的 Python 代码", "POLICY_BLOCKED")
        require(file_hash(plain(root / name)) == entry["sha256"], "07§1.5：代码包文件不符", "POLICY_BLOCKED")
    env_root = Path(sys.prefix).resolve().parent
    require((env_root / ".installed.json").is_file(), "07§1.2：须使用配套离线包的解释器", "POLICY_BLOCKED")
    env = read(env_root / ".installed.json")
    require(env["kind"] == "env" and env["format"] == 1 and env["profile"] == record["profile"]
            and env["lock"] == record["lock"] and env["lock"] in env["files"]
            and env["env_id"] == env_root.name and Path(sys.prefix).resolve() == env_root / "venv"
            and env["files"][env["lock"]]["sha256"] == env["env_id"] == record["env_id"]
            == file_hash(env_root / env["lock"])
            == file_hash(root / record["lock"]), "07§1.2：解释器与代码包环境编号不匹配", "POLICY_BLOCKED")
    if record["profile"] == "release":
        require(record.get("release_profile") in ("external", "intranet")
                and env.get("release_profile") == record["release_profile"],
                "00§5.1：代码包、环境包的发布档位缺失或不一致", "POLICY_BLOCKED")
        require(file_hash(root / _attachments()[1]) == record["env_id"],
                "03§2：发布附件与实际安装环境锁不匹配", "POLICY_BLOCKED")
    return record["version"], record["env_id"], record["profile"]


def preflight(code: Path, *, formal: bool = False, trust: Path | None = None) -> tuple[dict, str, str | None]:
    """07§1.5：先在宿主核对安装记录和独立发布副本，再允许从目标代码目录启动核验器。"""
    code = plain(code)
    version, env_id, profile = installed(code)
    release = profile == "release"
    require(release or (not formal and trust is None),
            "00§5.1：正式预检需要配套安装的发布包与可信发布副本", "POLICY_BLOCKED")
    report = _integrity(code, formal=release, trust=trust)
    if release:
        require(report["env"]["env_id"] == env_id, "03§2：实际环境锁与代码包不匹配", "POLICY_BLOCKED")
        require(report["env"].get("profile") == read(code / ".installed.json")["release_profile"],
                "00§5.1：实际核验档位与安装记录不一致", "POLICY_BLOCKED")
    return report, version, env_id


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
    report, version, env_id = preflight(code, formal=formal, trust=trust)
    return Runtime(code, work, ledger, report, code_digest(code), version, env_id)


def development(runtime: Runtime, policy: dict) -> None:
    """没有独立登记服务时，不能用本机测试密钥替研究负责人授权、替独立审计方签批或自行放行。"""
    require(runtime.integrity["status"] == "development" and policy["scope"] == "synthetic"
            and policy["mode"] == "supervised" and policy["backend"] == "cpu",
            "00§4–5：开发入口只允许受监督的 CPU 合成演练", "POLICY_BLOCKED")


def view_folder(anchor: str, count: int, *, stripped=False) -> str:
    """01§5：路径只从登记标识、任务数量和两种已知输入形态推导。"""
    identifier(anchor)
    require(type(count) is int and count > 0 and type(stripped) is bool,
            "01§5：视图投影数量或输入形态不符", "POLICY_BLOCKED")
    prefix = "slim-" if stripped else ""
    return prefix + (anchor if count == 1 else f"tasks{count}-{anchor}")


def panel_spec(root: Path, name: str, role: str, task: str, *, roster_sha256=None, projected_tasks=None,
               stripped=False) -> dict:
    """只核对视图与回执，不打开标签表、完整面板或原始未来区间。"""
    parts = name.split("/")
    require(role in ("train", "inference") and len(parts) == 2, "01§5：非法视图角色或标识", "POLICY_BLOCKED")
    identifier(parts[0])
    identifier(task)
    anchor = identifier(parts[1])
    tasks = [task] if projected_tasks is None else projected_tasks
    require(isinstance(tasks, list) and tasks and tasks[0] == task and all(identifier(k) for k in tasks)
            and len(set(tasks)) == len(tasks) and (role == "train" or len(tasks) == 1),
            "01§5、§8：投影的主辅任务、顺序或角色错误", "POLICY_BLOCKED")
    # 同一锚点的主任务视图沿用原目录。多任务目录只能由登记的监督数量和锚点推导。
    require(not stripped or projected_tasks is not None,
            "01§5：剥离曲目只允许已核准的显式任务投影", "POLICY_BLOCKED")
    view = plain(root / view_folder(anchor, len(tasks), stripped=stripped))
    for item in (view / "receipt.json", view / "meta.json"):
        require(not item.is_symlink() and item.is_file() and item.stat().st_nlink == 1,
                "01§4：视图回执与元数据须独立，禁止链接", "PREMISE_FAILED")
    receipt = read(view / "receipt.json")
    meta = read(view / "meta.json")
    require(set(receipt) == {"role", "validated", "files"} and isinstance(receipt["files"], dict)
            and all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in receipt["files"].values()),
            "01§10：视图回执缺少文件摘要或包含额外字段", "PREMISE_FAILED")
    require(receipt["role"] == role and receipt["validated"] == name == f"{meta['dataset']}/{meta['anchor']}",
            "01§5：视图标识与角色不符", "PREMISE_FAILED")
    require(isinstance(meta.get("static"), list), "01§7：静态列定义格式错误", "PREMISE_FAILED")
    names = {"meta.json"}
    if meta["static"]:
        names.add("static.parquet")
    names.add("labels.parquet" if role == "train" else f"eval_users/{task}.parquet")
    actual = set()
    for p in view.rglob("*"):
        rel = p.relative_to(view).as_posix()
        require(not p.is_symlink(), "01§4：视图含链接", "PREMISE_FAILED")
        if p.is_dir():
            require(rel == "features" or (role == "inference" and rel == "eval_users"),
                    "01§4：视图包含额外目录", "PREMISE_FAILED")
            continue
        require(p.is_file() and (projected_tasks is None or p.stat().st_nlink == 1),
                "01§4：视图有特殊文件或监督投影含硬链接", "PREMISE_FAILED")
        if rel == "receipt.json":
            continue
        require(rel in names or (p.parent == view / "features" and p.suffix == ".parquet"),
                f"03§1.1：视图有未授权的文件 {rel}", "PREMISE_FAILED")
        actual.add(rel)
    require(names <= actual == set(receipt["files"]) and any(p.startswith("features/") for p in actual),
            "01§10：视图文件集已改变", "PREMISE_FAILED")
    for rel in actual - {"labels.parquet"}:
        require(file_hash(view / rel) == receipt["files"][rel], "01§10：视图内容已改变", "PREMISE_FAILED")
    require(isinstance(meta["tasks"], list) and all(isinstance(t, dict) for t in meta["tasks"])
            and [t.get("name") for t in meta["tasks"]] == tasks
            and not {"n_population", "positive_rate", "test_labels"} & meta["tasks"][0].keys(),
            "01§5：任务或元数据投影越界", "PREMISE_FAILED")
    t = meta["tasks"][0]
    if meta["contract_version"] == "1.1":
        # 01§5：模型连名单的登记统计都不应看到。名单 ID 摘要由准备端单独交给宿主，
        # 不能以 parquet 文件字节代替它，不能从完整面板或标签目录补齐。
        required = {"contract_version", "schema_version", "dataset", "anchor", "period_unit", "n_periods",
                    "feature_start", "feature_end", "columns", "static", "tasks"}
        require(required <= set(meta) <= required | {"fitted"} and meta["schema_version"] == "panel-2"
                and all(set(spec) == {"name", "label_start", "label_end", "available_at"} for spec in meta["tasks"]),
                "01§5：1.1 视图仅可见白名单元数据与任务时间边界", "PREMISE_FAILED")
        require(isinstance(meta["columns"], list) and meta["columns"]
                and all(isinstance(col, dict) and set(col) <= {"name", "kind", "transform", "n_values", "group",
                                                               "window", "reveal_lag", "negatives"}
                        for col in meta["columns"])
                and all(isinstance(c, dict) and set(c) <= {"name", "kind", "transform", "n_values", "available_at"}
                        for c in meta["static"])
                and isinstance(meta.get("fitted", []), list)
                and all(isinstance(r, dict) and set(r) <= {"name", "max_period", "sha256"}
                        for r in meta.get("fitted", [])), "01§5：列或拟合记录含投影之外的字段", "PREMISE_FAILED")
        require((role == "train" and roster_sha256 is None) or
                (role == "inference" and isinstance(roster_sha256, str)
                 and re.fullmatch("[0-9a-f]{64}", roster_sha256)), "01§8：应评清单摘要缺失或角色不符",
                "PREMISE_FAILED")
        require(all(type(value) is int for value in (meta["n_periods"], meta["feature_start"], meta["feature_end"]))
                and all(type(spec[k]) is int for spec in meta["tasks"]
                        for k in ("label_start", "label_end", "available_at"))
                and 0 < meta["n_periods"] == meta["feature_end"] - meta["feature_start"] + 1,
                "01§5：周期范围或可用期类型不符", "PREMISE_FAILED")
    else:
        require(roster_sha256 is None and projected_tasks is None,
                "01§5：旧版投影不接受外部清单或新的多任务排布", "PREMISE_FAILED")
        roster_sha256 = t["eval_users"]["sha256"] if role == "inference" else None
    require(all(meta["feature_end"] < spec["label_start"] <= spec["label_end"] <= spec["available_at"]
                <= t["available_at"] for spec in meta["tasks"]),
            "01§9：标签可用期错误", "PREMISE_FAILED")
    # 不同锚点的静态列可用期会沿时间轴移动。逐期核对截止期，结构摘要只比较定义。
    require(all(col["available_at"] <= meta["feature_end"] for col in meta["static"]),
            "01§7：静态列尚不可用", "PREMISE_FAILED")
    require(all(record["max_period"] <= meta["feature_end"] for record in meta.get("fitted", [])),
            "01§9：面板拟合使用了未来区间", "PREMISE_FAILED")
    columns = [meta["columns"], [{k: v for k, v in c.items() if k != "available_at"} for c in meta["static"]]]
    info = {"panel": name, "view_sha256": digest(receipt), "feature_end": meta["feature_end"],
            "available_at": t["available_at"], "columns_sha256": digest(columns),
            "contract_version": meta["contract_version"], "eval_users": roster_sha256}
    if projected_tasks is not None:
        # 01§5：监督投影不同，整份回执摘要必然不同。保留主任务和已核验的实际特征摘要，
        # 另核对准备端提供的同源声明。编排器永远不从监督文件推导人群或标签。
        files = {k: v for k, v in receipt["files"].items() if k not in ("meta.json", "labels.parquet")}
        info.update(input_sha256=digest([dict(meta, tasks=[t]), files]), meta_sha256=digest(meta),
                    task_order=tasks.copy(),
                    auxiliary={s["name"]: s["available_at"] for s in meta["tasks"][1:]})
    return info
