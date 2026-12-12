"""账本。

现在只有一本：`usage.py` 的 `UsageLedger`，登记「这次训练读了哪些数据、读到哪一期」
（契约 03 §1 的 `data_usage`）。

M8 / M9 的试验账本（问题表、试验流水、谱系累计的试验次数与卡时，03 §4.2）以后加在
同一个包里，所以这里按用途分文件，不叫 `ledger.py`。
"""

from ledger.usage import (
    DataUse,
    InheritedUse,
    LedgerError,
    UnsafeRead,
    UsageLedger,
    latest_cutoff_in,
)

__all__ = [
    "DataUse",
    "InheritedUse",
    "LedgerError",
    "UnsafeRead",
    "UsageLedger",
    "latest_cutoff_in",
]
