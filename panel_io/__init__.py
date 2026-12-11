"""面板读写与校验（契约 01）。

模型代码只认这里定义的格式，不知道原始字段的含义（01 §1）。
"""

from panel_io.meta import (
    BackfillNote,
    ColumnSpec,
    EvalUsersSpec,
    FittedArtifact,
    MetaError,
    PanelMeta,
    StaticSpec,
    TaskSpec,
)
from panel_io.tables import FrameSource, PanelIOError, ParquetSource, open_panel
from panel_io.validate import Violation, validate_panel, validate_source

__all__ = [
    "BackfillNote",
    "ColumnSpec",
    "EvalUsersSpec",
    "FittedArtifact",
    "FrameSource",
    "MetaError",
    "PanelIOError",
    "PanelMeta",
    "ParquetSource",
    "StaticSpec",
    "TaskSpec",
    "Violation",
    "open_panel",
    "validate_panel",
    "validate_source",
]
