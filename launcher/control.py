"""03§4.2@1.2：研究负责人对授权的暂停与撤销，由独立执行端在发起新任务前核对。

**受保护组件。** 本模块属于受保护包（00§5.1、03§5）。本版由开发会话起草（00§5.2#1@1.2），
须经独立审计方逐版审计、通过验收样例后由维护者采纳，不得原样提交。

不新增参数，平时也不需要任何文件。研究负责人决定暂停或撤销时，部署方在**审批原件所在目录**
放一个标记文件。目录由已有的 `--approval` 显式参数推出（03§1），不写死路径、不读环境变量。

- 没有标记：照常运行。
- `paused`：停发新任务，在途任务照常结算。删掉即恢复，执行端不需要重启或另行审批。
- `revoked`：停发，并由执行端记进自己的签名原件。之后删掉标记也不再启动，须重新授权
  （03§4.2@1.2：撤销后不得再启动）。两个都在时按撤销处理。

标记与审批原件同等可信（见 `launcher.service.verify`）：普通文件、单链接、不属于执行账号、执行账号不可写。
达不到就是不能确认的授权状态，按 00§2#7 停发新任务；执行账号自己伪造的标记因此既不能停掉授权，
也不能被当作撤销记成终态。标记的内容不读，空文件即可。
"""

import os
from pathlib import Path
import stat

from launcher import core

PAUSED, REVOKED = "paused", "revoked"


def _trusted(path: Path) -> bool:
    info = path.lstat()
    return (stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid != os.geteuid()
            and not os.access(path, os.W_OK))


def state(approval: Path) -> str:
    """返回 `active`、`paused` 或 `revoked`；标记不可信时抛 `LaunchError`，由调用方停发。"""
    folder = Path(approval).parent
    for name in (REVOKED, PAUSED):
        path = folder / name
        if os.path.lexists(path):
            if not _trusted(path):
                raise core.LaunchError(f"03§4.2@1.2：{name} 标记须与审批原件同等只读投递，无法确认授权状态，停发新任务")
            return name
    return "active"
