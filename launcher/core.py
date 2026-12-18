"""启动器的核心：挂载清单、读取记录、签名、计数、封存（03§1.1）。

**受保护组件**，见 `launcher/__init__.py`。

替方案拍的决定（契约没写，见 PR 说明）：

- **签名**：HMAC-SHA256。标准库没有非对称签名，依赖白名单（03§2）里也没有。核对方需要同一把密钥。
  M9 执行账号调用 evaluator.access 核验回执，密钥权限 0600。独立评测账号只收核验结果和只读预测。
- **只接受隔离视图**：`--panel` 必须是准备端 `panel_io.views.export_view` 导出、带回执的视图。
  训练视图只含 train 标签，推理视图不含标签。完整面板（含 test 标签或 eval 统计）一律拒绝。
- **辅助任务显式给出**：训练视图里有哪些任务列，就按「可见即已读」全部记进读取记录。
  训练只用主任务时，其余列会被评测器判为未申报（03§1：读取记录有、自报没有，与越界同样处理）。
  要避免这一点，准备端导出视图时只导出登记过的任务列，这是准备端的事，不在启动器里做。
- **登记目录**：`<registry>/runs/<run_id>.json` 保存读取记录副本，`<registry>/trials.jsonl`
  逐行记试验和卡时。登记目录由启动器账号写，代理账号只读（00§5.1 保护方式 2，靠部署保证）。

尚未做到（靠部署补，见 PR 说明）：

- 「只读挂载」「标签库不可见」「密钥对运行账号不可读」都需要操作系统层面的账号和挂载隔离，
  标准库做不到。启动器在这里只做路径层面的检查：子进程只拿到显式参数，`-E -s` 启动，
  工作目录是 `--out`，不继承 `PYTHONPATH` 和用户 site 目录（07§1.8）。
- 运行时断网（03§2）同样要部署层面保证。
"""

from __future__ import annotations

import fcntl
import hashlib
import hmac
import json
import os
import re
import stat
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

from panel_io import integrity
from panel_io.meta import PanelMeta
from panel_io.views import verify_view, view_digest

ACCESS_LOG = "access_log.json"
RUNS_DIR = "runs"
TRIALS_FILE = "trials.jsonl"
LOG_FORMAT = 1

#: 子进程能 import 的代码。代码摘要覆盖它们，加上两个入口（03§1.1 第 5 条：代码摘要）。
#: 预测用评测器读取清单。独立树与单网共用入口，运行任何一臂都须覆盖两个后端。
CODE_DIRS: tuple[str, ...] = ("model", "ledger", "panel_io", "adapters", "evaluator", "gbdt")
ENTRY_FILES: tuple[str, ...] = ("train.py", "predict.py")

Role = Literal["train", "predict"]

#: 允许经 `--` 转发给入口的运行期选项白名单（03§1.1）。
#: 只放行不影响输入面板、父模型、配方、种子、卡数、输出路径和账本开关的参数，防止后置参数覆盖启动器校验。
_EXTRA_BOOL_FLAGS: dict[Role, frozenset[str]] = {
    "train": frozenset({"--quiet", "--require-npu"}),
    "predict": frozenset({"--quiet", "--require-npu"}),
}
_EXTRA_INT_FLAGS: dict[Role, dict[str, int]] = {
    "train": {"--device-cache-mib": 0},
    "predict": {"--batch-size": 1},
}
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class LaunchError(RuntimeError):
    """启动前的检查不过或读取记录核对失败。报错引契约章节，不做修补（00§2#7）。"""


def normalize_extra_args(role: Role, extra_args: Sequence[str]) -> list[str]:
    """按角色白名单校验并规范化 `--` 转发参数（03§1.1）。

    绝不允许任意透传参数：`argparse` 中后出现的 `--panel` / `--init` / `--model` / `--recipe` /
    `--seed` / `--devices` / `--out` / `--unsafe-read` 会覆盖或追加启动器已核验的输入。
    """
    if role not in _EXTRA_BOOL_FLAGS:
        raise LaunchError("03§1：启动器只接受 train 或 predict")
    allowed_bool = _EXTRA_BOOL_FLAGS[role]
    allowed_int = _EXTRA_INT_FLAGS[role]
    out: list[str] = []
    items = list(extra_args)
    i = 0
    while i < len(items):
        token = items[i]
        if not isinstance(token, str):
            raise LaunchError(f"03§1.1：转发参数必须是字符串，收到 {token!r}")
        if token.partition("=")[0] in out:
            raise LaunchError("03§1.1：同一转发参数只能指定一次")
        if token in allowed_bool:
            out.append(token)
            i += 1
            continue
        flag, eq, raw_val = token.partition("=")
        if flag in allowed_int:
            if not eq:
                if i + 1 >= len(items):
                    raise LaunchError(f"03§1.1：转发参数 {flag} 缺少整数值")
                raw_val = items[i + 1]
                i += 2
            else:
                i += 1
            if not isinstance(raw_val, str) or not re.fullmatch(r"[0-9]+", raw_val):
                raise LaunchError(f"03§1.1：转发参数 {flag} 只接受非负整数，收到 {raw_val!r}")
            try:
                val = int(raw_val)
            except ValueError as exc:
                raise LaunchError(f"03§1.1：转发参数 {flag} 的整数过长") from exc
            if val < allowed_int[flag]:
                raise LaunchError(f"03§1.1：转发参数 {flag} 不能小于 {allowed_int[flag]}，收到 {val}")
            out.extend([flag, str(val)])
            continue
        raise LaunchError(
            f"03§1.1：禁止通过转发参数传入 {token!r}；仅允许白名单运行选项"
            f" {sorted(allowed_bool | allowed_int.keys())}"
        )
    return out


# ------------------------------------------------------------------ 签名与摘要


def canonical(obj: Any) -> bytes:
    """签名用的规范序列化：键排序、无多余空白、保留非 ASCII。"""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sign(payload: dict[str, Any], key: bytes) -> str:
    body = {k: v for k, v in payload.items() if k != "signature"}
    return hmac.new(key, canonical(body), hashlib.sha256).hexdigest()


def valid_signature(record: dict[str, Any], key: bytes) -> bool:
    """03§1.1：审批、账本和读取记录按同一规范验签。"""
    sig = record.get("signature")
    return isinstance(sig, str) and bool(re.fullmatch("[0-9a-f]{64}", sig)) and hmac.compare_digest(sig, sign(record, key))


@contextmanager
def locked_directory(path: Path, *, blocking=True):
    """持锁至原子投递和目录同步结束，单轮发令冲突时立即退出。"""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield fd
    finally:
        os.close(fd)


def record_digest(log: Any) -> str:
    """一份读取记录（含签名）的摘要，父记录按它引用。"""
    return hashlib.sha256(canonical(log)).hexdigest()


def read_key(path: Path) -> bytes:
    """读签名密钥。只许属主读写，空文件拒绝（03§1.1 第 3 条）。"""
    try:
        st = path.stat()
    except FileNotFoundError as exc:
        raise LaunchError(f"03§1.1：签名密钥 {path} 不存在") from exc
    if not stat.S_ISREG(st.st_mode) or path.is_symlink():
        raise LaunchError("03§1.1：签名密钥必须是普通文件")
    if st.st_mode & 0o077:
        raise LaunchError("03§1.1：签名密钥对属主以外可读写，拒绝使用（权限应为 0600 或更严）")
    key = path.read_bytes()
    if len(key) < 32:
        raise LaunchError("03§1.1：签名密钥太短，至少 32 字节")
    return key


def tree_digests(base: Path, *, skip: tuple[str, ...] = ()) -> dict[str, str]:
    """目录下全部文件的摘要（相对路径 → sha256）。符号链接直接拒绝。"""
    if base.is_symlink() or not base.is_dir():
        raise LaunchError("03§1.1：产物目录不存在或为符号链接")
    out: dict[str, str] = {}
    for p in sorted(base.rglob("*")):
        rel = p.relative_to(base).as_posix()
        if p.is_symlink():
            raise LaunchError(f"03§1.1：{base} 下有符号链接 {rel}")
        if p.is_dir():
            continue
        if not p.is_file() or p.stat().st_nlink != 1:
            raise LaunchError("03§1.1：产物须为普通文件，不能有硬链接或特殊文件")
        if rel not in skip:
            out[rel] = integrity.sha256_file(p)
    return out


def code_digest(root: Path) -> str:
    """子进程可见代码的摘要：入口加各包的 .py 文件，按路径排序后整体取 sha256。"""
    h = hashlib.sha256()
    files = [root / f for f in ENTRY_FILES]
    for d in CODE_DIRS:
        base = root / d
        if base.is_symlink() or not base.is_dir():
            raise LaunchError(f"03§1.1：代码包 {d} 缺失或为符号链接")
        paths = sorted(base.rglob("*"))
        if any(p.is_symlink() for p in paths):
            raise LaunchError(f"03§1.1：代码包 {d} 中含符号链接")
        files.extend(p for p in paths if p.suffix == ".py" and p.is_file())
    for p in files:
        if p.is_symlink() or not p.is_file():
            raise LaunchError("03§1.1：代码文件缺失或为符号链接")
        h.update(p.relative_to(root).as_posix().encode() + b"\0")
        h.update(integrity.sha256_file(p).encode() + b"\n")
    return h.hexdigest()


# ------------------------------------------------------------------ 挂载清单


def _inside(child: Path, parent: Path) -> bool:
    child, parent = child.resolve(), parent.resolve()
    return child == parent or parent in child.parents


def _label_tasks(view: Path) -> list[str]:
    """训练视图的 labels.parquet 里实际有哪些任务列（可见即已读，不看代码用了哪几列）。"""
    import pyarrow.parquet as pq

    names = pq.read_schema(view / "labels.parquet").names
    return [n for n in names if n not in ("user_id", "split")]


def panel_mounts(view: Path, role: Literal["train", "inference"], *, task: str | None = None) -> list[dict]:
    """一份视图交给子进程后可见的全部内容，每项带截止期（01§9）。

    `role="train"` 的视图：特征按 `feature_end`，每个标签列按该任务的 `available_at`。
    `role="inference"` 的视图：特征，加本任务的应评清单（清单不是标签，不记截止期之外的东西）。
    """
    if view.is_symlink() or not view.is_dir():
        raise LaunchError(f"01§4：{view} 不是面板目录")
    meta = PanelMeta.load(view, allow_view=True)
    try:
        ok = verify_view(view, meta.panel_id, role)
    except ValueError as exc:
        raise LaunchError(f"01§8：{view} 不是合格的隔离视图：{exc}") from exc
    if not ok:
        raise LaunchError(f"01§8、03§1.1：{view} 没有准备端回执，启动器只接受隔离视图")
    base = {"panel": meta.panel_id, "dataset": meta.dataset, "view_sha256": view_digest(view)}
    mounts = [{**base, "reads": "features", "cutoff": meta.feature_end}]
    if role == "train":
        for name in _label_tasks(view):
            if name not in meta.tasks:
                raise LaunchError(f"01§8：{view} 的 labels 里有 meta 未登记的列 {name}")
            mounts.append(
                {**base, "reads": f"labels:{name}", "cutoff": meta.tasks[name].available_at, "split": "train"}
            )
    elif task is not None:
        mounts.append({**base, "reads": f"eval_users:{task}", "cutoff": meta.feature_end})
    return mounts


# ------------------------------------------------------------------ 父记录


def _safe_run_id(value: Any) -> str:
    if not isinstance(value, str) or not _RUN_ID_RE.fullmatch(value):
        raise LaunchError(f"03§1.1：非法的 run_id {value!r}")
    return value


def load_log(run_dir: Path) -> dict[str, Any]:
    path = run_dir / ACCESS_LOG
    if path.is_symlink() or not path.is_file():
        raise LaunchError(f"03§1.1：{run_dir} 没有 {ACCESS_LOG}，不是经启动器产生的产物")
    return _read_record(path)


def _read_record(path: Path) -> dict[str, Any]:
    """03§1.1：把损坏或字段有歧义的记录转成可审计的前提失败。"""
    def unique(pairs):
        data = {}
        for name, value in pairs:
            if name in data:
                raise LaunchError("03§1.1：读取记录有重复字段")
            data[name] = value
        return data

    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    except (ValueError, OSError, RecursionError) as exc:
        raise LaunchError("03§1.1：读取记录无法解析") from exc
    if not isinstance(data, dict):
        raise LaunchError("03§1.1：读取记录须为对象")
    return data


def verify_record(log: dict[str, Any], key: bytes, registry: Path, *, _depth: int = 0) -> None:
    """只核对记录本身：签名、登记目录副本一致、父记录链（03§1.1 第 5 条）。"""
    if _depth > 64:
        raise LaunchError("03§1.1：继承链过长或成环")
    if not valid_signature(log, key):
        raise LaunchError("03§1.1：读取记录签名不符")
    rid = _safe_run_id(log.get("run_id"))
    copy = registry / RUNS_DIR / f"{rid}.json"
    if copy.is_symlink() or not copy.is_file() or canonical(_read_record(copy)) != canonical(log):
        raise LaunchError("03§1.1：读取记录与登记目录里的副本不一致或副本缺失")
    for parent in log.get("parents", []):
        pid = _safe_run_id(parent.get("run_id"))
        pcopy = registry / RUNS_DIR / f"{pid}.json"
        if pcopy.is_symlink() or not pcopy.is_file():
            raise LaunchError(f"03§1.1：父记录 {pid} 缺失")
        plog = _read_record(pcopy)
        if (record_digest(plog) != parent.get("record_sha256") or plog.get("run_id") != pid
                or plog.get("artifacts") != parent.get("artifacts")):
            raise LaunchError(f"03§1.1：父记录 {pid} 已变动")
        verify_record(plog, key, registry, _depth=_depth + 1)


def verify_access_log(run_dir: Path, key: bytes, registry: Path) -> dict[str, Any]:
    """评测器用：核对一个产物目录的读取记录、产物摘要和整条继承链。返回记录本身。

    换权重、换预测或缺失任一父记录都拒绝（03§1.1 第 5 条）。
    """
    log = load_log(run_dir)
    verify_record(log, key, registry)
    if tree_digests(run_dir, skip=(ACCESS_LOG,)) != log.get("artifacts"):
        raise LaunchError("03§1.1：产物与读取记录登记的摘要不一致（权重或预测被换过）")
    return log


def _inherit(parent_dir: Path, key: bytes, registry: Path) -> tuple[dict, list[dict]]:
    """--init / --model 的父产物：先完整核对，再把它连同它自己的继承链并进来（03§1.1 第 2 条）。"""
    plog = verify_access_log(parent_dir, key, registry)
    if plog.get("role") != "train" or plog.get("exit_code") != 0:
        raise LaunchError(f"03§1.1：{parent_dir} 不是成功完成的训练产物")
    ref = {"run_id": plog["run_id"], "record_sha256": record_digest(plog), "artifacts": plog["artifacts"]}
    chain = [{"run_id": plog["run_id"], "mounts": plog["mounts"]}, *plog.get("inherited", [])]
    return ref, chain


# ------------------------------------------------------------------ 自报对照


def _sort_key(item: tuple[Any, ...]) -> tuple[tuple[str, str], ...]:
    """类型安全的排序键：防止自报里含 None 或混杂类型在排序时抛 TypeError。"""
    return tuple((type(v).__name__, "" if v is None else str(v)) for v in item)


def compare_self_report(mounts: list[dict], data_usage: list[dict]) -> dict[str, list]:
    """把训练代码自填的 data_usage 与挂载清单逐项比（03§1.1 末段）。

    只比本次挂载（不含 inherited）。键是（面板, 读什么, 截止期）。同一输入多种用途只算一次。
    结果只记录，不在这里判：判定由评测器按 02§6 前提 2 做。
    """
    mounted = {(m["panel"], m["reads"], m["cutoff"]) for m in mounts if not m["reads"].startswith("eval_users:")}
    declared = {
        (u.get("panel"), u.get("reads"), u.get("cutoff"))
        for u in data_usage
        if isinstance(u, dict) and u.get("use") != "inherited"
    }
    return {
        "undeclared": [list(k) for k in sorted(mounted - declared, key=_sort_key)],
        "not_mounted": [list(k) for k in sorted(declared - mounted, key=_sort_key)],
    }


# ------------------------------------------------------------------ 运行


@dataclass
class LaunchRequest:
    role: Role
    out: Path
    key: Path
    registry: Path
    task: str
    panels: list[Path]
    seed: int | None = None
    pretrain_panels: list[Path] = field(default_factory=list)
    init: Path | None = None
    model: Path | None = None
    recipe: Path | None = None
    devices: int = 1
    question_id: str | None = None
    formal: bool = False
    extra_args: list[str] = field(default_factory=list)


def _check_paths(req: LaunchRequest) -> None:
    """输出、密钥、登记目录、输入互不包含（03§1：产物只写 --out；00§5.1：密钥不可见）。"""
    inputs = [*req.panels, *req.pretrain_panels, *(p for p in (req.init, req.model, req.recipe) if p)]
    if any(p.is_symlink() for p in (req.out, req.registry, req.registry / RUNS_DIR,
                                   req.registry / TRIALS_FILE, *inputs)):
        raise LaunchError("03§1.1：输入、输出和登记路径不能是符号链接")
    if req.out.exists() and (not req.out.is_dir() or any(req.out.iterdir())):
        raise LaunchError("03§1.1：--out 必须是不存在或空的目录，防止夹带未登记的文件")
    for p in inputs:
        if _inside(req.out, p) or _inside(p, req.out):
            raise LaunchError(f"03§1：--out 与输入 {p} 互相包含")
    if _inside(req.out, req.registry):
        raise LaunchError("00§5.1：--out 不能放在登记目录里")
    for secret in (req.key, req.registry):
        for p in [req.out, *inputs]:
            if _inside(secret, p):
                raise LaunchError(f"00§5.1：{secret} 位于子进程可见的 {p} 之内")


def _command(req: LaunchRequest, root: Path, extra_args: Sequence[str]) -> list[str]:
    """子进程命令：只带显式参数。`-E -s -B` 不读 PYTHON* 环境变量、用户 site 且不写字节码（07§1.8）。"""
    cmd = [sys.executable, "-E", "-s", "-B", str(root / f"{req.role}.py")]
    if req.role == "train":
        for p in req.panels:
            cmd += ["--panel", str(p)]
        for p in req.pretrain_panels:
            cmd += ["--pretrain-panel", str(p)]
        cmd += ["--task", req.task, "--out", str(req.out), "--seed", str(req.seed), "--devices", str(req.devices)]
        if req.init:
            cmd += ["--init", str(req.init)]
        if req.recipe:
            cmd += ["--recipe", str(req.recipe)]
    else:
        cmd += ["--model", str(req.model), "--panel", str(req.panels[0]), "--task", req.task, "--out", str(req.out)]
    return cmd + list(extra_args)


def _record_trial(registry: Path, entry: dict[str, Any]) -> None:
    """登记目录里追加一行试验记录，带文件锁，失败的也记（03§4.2）。"""
    path = registry / TRIALS_FILE
    with path.open("a", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
        fcntl.flock(fh, fcntl.LOCK_UN)


def _seal(out: Path) -> None:
    """进程退出后封存：产物改成只读（03§1.1 第 5 条）。"""
    for p in out.rglob("*"):
        if p.is_file() and not p.is_symlink():
            p.chmod(0o444)


def launch(req: LaunchRequest, *, root: Path | None = None) -> dict[str, Any]:
    """经启动器运行一次 train 或 predict，返回签好名的读取记录。子进程失败也返回记录。"""
    return _launch(req, root=root)


def _launch(req, *, root=None, sandbox=None):
    """03§1.1：仅独立服务持有隔离执行器，公开入口不接受计费或执行覆盖。"""
    root = integrity.repo_root() if root is None else root
    # 子进程的工作目录是 --out，所以全部路径先变成绝对路径（不解析符号链接，符号链接另有检查）。
    absolute = lambda p: None if p is None else Path(os.path.abspath(p))  # noqa: E731
    req.out, req.key, req.registry = absolute(req.out), absolute(req.key), absolute(req.registry)
    req.panels = [absolute(p) for p in req.panels]
    req.pretrain_panels = [absolute(p) for p in req.pretrain_panels]
    req.init, req.model, req.recipe = absolute(req.init), absolute(req.model), absolute(req.recipe)
    report = integrity.require("launcher", root=root, formal=req.formal)
    key = read_key(req.key)
    if req.role == "train" and type(req.seed) is not int:
        raise LaunchError("03§1：train 必须给 --seed")
    if req.role == "predict" and (req.model is None or len(req.panels) != 1):
        raise LaunchError("03§1：predict 需要 --model 和一个 --panel")
    if type(req.devices) is not int or req.devices < 1:
        raise LaunchError("03§1：--devices 至少为 1")
    extra_args = normalize_extra_args(req.role, req.extra_args)
    if req.recipe is not None and (req.recipe.is_symlink() or not req.recipe.is_file()):
        raise LaunchError(f"03§1：--recipe 必须是存在的普通文件：{req.recipe}")
    _check_paths(req)
    (req.registry / RUNS_DIR).mkdir(parents=True, exist_ok=True)

    if req.role == "train":
        mounts = [m for p in req.panels for m in panel_mounts(p, "train")]
        mounts += [m for p in req.pretrain_panels for m in panel_mounts(p, "inference")]
        parent_dir = req.init
    else:
        mounts = panel_mounts(req.panels[0], "inference", task=req.task)
        parent_dir = req.model
    parents, inherited = [], []
    if parent_dir is not None:
        ref, chain = _inherit(parent_dir, key, req.registry)
        parents, inherited = [ref], chain

    # 启动前先对代码和配方取摘要，退出后复核运行期间未被篡改（03§1.1 第 5 条）。
    code_before = code_digest(root)
    recipe_before = integrity.sha256_file(req.recipe) if req.recipe else None

    run_id = uuid.uuid4().hex
    req.out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    t0 = time.monotonic()
    cmd = _command(req, root, extra_args)
    devices = req.devices if sandbox is None else sandbox.devices
    proc = (subprocess.run(cmd, cwd=req.out, check=False) if sandbox is None
            else sandbox.run(cmd, req, root))
    wall = time.monotonic() - t0
    card_hours = round(devices * wall / 3600.0, 6)

    # 03§4.2：只要启动过 train，不论产物校验是否异常，都必须在登记目录记下本次试验和卡时。
    trial_recorded = False
    try:
        if code_digest(root) != code_before:
            raise LaunchError("03§1.1：运行期间业务代码发生变化")
        if req.recipe is not None:
            if req.recipe.is_symlink() or not req.recipe.is_file() or integrity.sha256_file(req.recipe) != recipe_before:
                raise LaunchError("03§1.1：运行期间配方文件发生变化")

        # 先排除能指向目录外部的文件，再改权限，避免影响输入或登记目录里的原件。
        artifacts = tree_digests(req.out)
        if (req.out / ACCESS_LOG).exists():
            raise LaunchError("03§1.1：子进程不能预先写入启动器的读取记录")
        _seal(req.out)
        self_report: dict[str, Any] = {"checked": False}
        report_file = req.out / "train_report.json"
        if req.role == "train" and proc.returncode == 0 and report_file.is_file() and not report_file.is_symlink():
            try:
                payload = json.loads(report_file.read_text(encoding="utf-8"))
                usage = payload.get("data_usage") if isinstance(payload, dict) else None
                if isinstance(usage, list):
                    self_report = {"checked": True, **compare_self_report(mounts, usage)}
            except (ValueError, OSError):
                self_report = {"checked": False}

        log: dict[str, Any] = {
            "format": LOG_FORMAT,
            "run_id": run_id,
            "role": req.role,
            "question_id": req.question_id,
            "task": req.task,
            "seed": req.seed,
            "devices": devices,
            "extra_args": extra_args,
            "code_sha256": code_before,
            "recipe_sha256": recipe_before,
            "env_id": report.env.env_id,
            "integrity": report.status,
            "mounts": mounts,
            "parents": parents,
            "inherited": inherited,
            "started_at": started,
            "wall_seconds": round(wall, 3),
            "card_hours": card_hours,
            "exit_code": proc.returncode,
            "artifacts": artifacts,
            "self_report": self_report,
        }
        log["signature"] = sign(log, key)
        text = json.dumps(log, ensure_ascii=False, indent=2, sort_keys=True)
        (req.registry / RUNS_DIR / f"{run_id}.json").write_text(text, encoding="utf-8")
        (req.out / ACCESS_LOG).write_text(text, encoding="utf-8")
        (req.out / ACCESS_LOG).chmod(0o444)
        return log
    finally:
        if req.role == "train" and not trial_recorded:
            _record_trial(
                req.registry,
                {
                    "run_id": run_id,
                    "question_id": req.question_id,
                    "exit_code": proc.returncode,
                    "card_hours": card_hours,
                    "started_at": started,
                    "parent": parents[0]["run_id"] if parents else None,
                },
            )
            trial_recorded = True
