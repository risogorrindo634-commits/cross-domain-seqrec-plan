"""M9§4：跨进程只传规范 JSON，限制字段、数值和路径别名。"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile


# 00§7：编排端独立安装，不从训练包导入，也不跟随来件改版本。验收时与六份契约头和受保护端对账。
TARGET_CONTRACT_SET = "1.4"


class Blocked(ValueError):
    """向编排侧返回固定类别，具体原因仅保存在宿主侧。"""

    def __init__(self, reason: str, code: str = "SCHEMA_INVALID", *, run_id: str | None = None):
        super().__init__(reason)
        self.code = code
        self.run_id = run_id


def require(ok, reason: str, code: str = "SCHEMA_INVALID") -> None:
    if not ok:
        raise Blocked(reason, code)


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path: Path) -> str:
    path = plain(path)
    require(path.is_file() and not path.is_symlink(), f"03§5.1：文件缺失或含链接 {path}", "PREMISE_FAILED")
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"03§5：JSON 字段重复 {key}")
        result[key] = value
    return result


def decode(raw: bytes):
    try:
        value = json.loads(raw, object_pairs_hook=_unique)
        canonical(value)  # 连 1e999 这类溢出为无穷的写法也必须拒绝。
        return value
    except (ValueError, RecursionError) as exc:
        raise Blocked("03§5：JSON 重复字段、非有限值或格式错误") from exc


def read(path: Path) -> dict:
    path = plain(path)
    require(path.is_file() and not path.is_symlink(), f"03§1：不是普通文件 {path}")
    data = decode(path.read_bytes())
    require(isinstance(data, dict), "03§5：JSON 顶层必须是对象")
    return data


def plain(path: Path) -> Path:
    # 系统临时目录本身可能使用别名，调用方应显式传入规范路径。
    path = path.absolute()
    require(path == path.resolve(), f"00§5.1：禁止通过链接或上级目录访问 {path}", "POLICY_BLOCKED")
    return path


def save(path: Path, value, *, replace=False) -> None:
    body = value if isinstance(value, bytes) else canonical(value) + b"\n"
    path = plain(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fp:
        tmp = Path(fp.name)
        try:
            fp.write(body)
            fp.flush()
            os.fsync(fp.fileno())
            if replace:
                tmp.replace(path)
            else:
                # link 的创建是排他的。幂等重放只接受相同字节。
                try:
                    os.link(tmp, path)
                except FileExistsError:
                    require(not path.is_symlink() and path.is_file() and path.read_bytes() == body,
                            f"03§5.1：冻结内容冲突 {path}", "PREMISE_FAILED")
        finally:
            tmp.unlink(missing_ok=True)


def fields(value, keys: str) -> None:
    require(isinstance(value, dict) and set(value) == set(keys.split()), f"03§5：只允许并须填齐 {keys}")


def identifier(text) -> str:
    require(isinstance(text, str) and re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,79}", text),
            "03§1：标识符只能包含英文字母、数字、下划线和连字符")
    return text


def number(value, *, integer=False, minimum=0):
    require(type(value) in ((int,) if integer else (int, float)) and abs(value) <= 2**53
            and math.isfinite(value) and value >= minimum, "03§4：数值必须有限且在允许范围内")
    return value


def words(value) -> list[str]:
    require(isinstance(value, list) and all(isinstance(s, str) and s.strip() for s in value),
            "04§4：须提供非空文本组成的列表")
    return value


def recipe(obj: dict) -> None:
    require(isinstance(obj, dict) and set(obj) <= {"name", "note", "model", "train"} and all(isinstance(obj.get(k), dict)
            for k in ("train", "model")), "03§5：配方只接受模型与训练配置")
    number(obj["train"].get("epochs"), integer=True, minimum=1)

    def walk(item):
        if isinstance(item, dict):
            for key, child in item.items():
                require(key not in {"early_stop", "early_stopping", "patience", "unsafe_read", "init",
                                    "pretrain_panel", "split", "tree", "teacher", "fusion", "gbdt", "out"},
                        f"04§2、06§3#2：配方字段越界 {key}", "POLICY_BLOCKED")
                walk(child)
        elif isinstance(item, list):
            for child in item:
                walk(child)

    walk(obj)
    canonical(obj)
