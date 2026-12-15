"""01 §3、§8：复听周表只服务早期三窗训练与下一窗推理。"""

from panel_io.listens import BASE

TRAIN_ENDS = {"A01": 11, "R13": 13, "R15": 15}
WINDOWS = {**TRAIN_ENDS, "A02": 19}
LAST_FEATURE = max(WINDOWS.values())
WEEKS = LAST_FEATURE + 5
FIELDS = tuple(f"repertoire_{i:03}" for i in range(7 * 4 * 7))
WIDTH = BASE + len(FIELDS)
GROUP = "曲库持续性"
EXTRA = (2, 6, 7, 9, 10, 12, 14)
TASKS = (
    "drop_50",
    "silent_1w",
    "drop_days_50",
    "drop_75",
    *(f"ratio_{k:02}" for k in EXTRA),
)
