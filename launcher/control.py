"""03§4.2@1.2：研究负责人对授权的暂停与撤销，由独立执行端在发起新任务前核对。

**受保护组件。** 本模块属于受保护包（00§5.1、03§5）。本版由开发会话起草（00§5.2#1@1.2），
须经独立审计方逐版审计、通过验收样例后由维护者采纳，不得原样提交。

研究负责人决定暂停、恢复或撤销后，部署方经受信只读通道投递一份状态文件。通道与复核确认相同
（`launcher.intake._trusted`：root 所有、执行账号不可写、父目录同样受保护），执行账号只读。
路径只从 `--control` 显式参数来（03§1）。文件内容为规范 JSON 加一个换行::

    {"authorization_sha256": "<本次审批原件的摘要>", "schema_version": "m9-authority-control-v1",
     "state": "active"}

- `active`：照常发起新任务。
- `paused`：停发新任务，在途任务照常结算。文件改回 `active` 即恢复，执行端不需要重启，
  也不需要另行审批（03§4.2@1.2：暂停可由研究负责人恢复）。
- `revoked`：停发，并由执行端在自己的签名账本里记下撤销。之后即使文件改回 `active`，
  这份授权也不再启动新任务（03§4.2@1.2：撤销后不得再启动）。要继续研究须重新授权。

文件缺失、来源不可信、不是规范字节、字段多出或缺少、状态未知，或绑定的不是本次审批，
都按证据缺失停发（03§4.2），不猜测、不回退到 `active`。
"""

import json
from pathlib import Path

from launcher import core

SCHEMA = "m9-authority-control-v1"
STATES = ("active", "paused", "revoked")


def _read(path: Path) -> bytes:
    """受信只读投递。与复核确认共用同一套检查，避免两处判断分叉。"""
    from launcher.intake import _trusted
    return _trusted(path)


def state(path: Path | None, authorization_sha256: str) -> str:
    """返回本次授权的当前状态；任何不能确认的情形都抛 `LaunchError`，由调用方停发。"""
    if path is None:
        raise core.LaunchError("03§4.2@1.2：缺少授权状态文件（--control），停发新任务")
    try:
        raw = _read(Path(path))
    except FileNotFoundError as exc:
        raise core.LaunchError("03§4.2@1.2：授权状态文件不存在，停发新任务") from exc
    try:
        doc = json.loads(raw)
    except ValueError as exc:
        raise core.LaunchError("03§4.2@1.2：授权状态文件不是 JSON") from exc
    if not isinstance(doc, dict) or raw != core.canonical(doc) + b"\n":
        raise core.LaunchError("03§4.2@1.2：授权状态文件须为规范 JSON 加一个换行")
    if set(doc) != {"schema_version", "authorization_sha256", "state"} or doc["schema_version"] != SCHEMA:
        raise core.LaunchError("03§4.2@1.2：授权状态文件字段或版本不符")
    if doc["authorization_sha256"] != authorization_sha256:
        raise core.LaunchError("03§4.2@1.2：授权状态文件绑定的不是本次审批")
    if doc["state"] not in STATES:
        raise core.LaunchError("03§4.2@1.2：未知的授权状态 " + repr(doc["state"]))
    return doc["state"]
