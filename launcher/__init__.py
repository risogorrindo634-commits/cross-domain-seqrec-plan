"""受保护的启动器（03§1.1）。

**受保护组件。** 本包属于受保护包（00§5.1、03§5）。按 00§5.2#1，它只能由受保护组件维护者
修改；本版由 Agent 起草，须经维护者和另一名评审人复核后再采用，不得原样提交。

`train` 和 `predict` 只有经启动器运行，产物才能用于判定和登记（03§1.1）。启动器做五件事：

1. 只把显式参数给出的数据交给子进程，并且只接受准备端导出的隔离视图（`panel_io.views`）：
   训练视图只含 train 标签，推理视图不含任何标签；
2. 按「可见即视为已读」生成读取记录 `access_log.json`；
3. 用启动器持有的密钥签名，写进 `--out`，并在登记目录里留副本；
4. 每启动一次 `train` 记一次试验和卡时，失败的也算；
5. 进程退出后封存输出，签名覆盖产物摘要和父记录摘要。

用法见 `launcher.cli`。
"""

from launcher.core import (
    ACCESS_LOG,
    LaunchError,
    sign,
    verify_access_log,
)

__all__ = ["ACCESS_LOG", "LaunchError", "sign", "verify_access_log"]
