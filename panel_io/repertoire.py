"""01 §3、§8：复听周表只服务早期三窗训练与下一窗推理。"""

from panel_io.listens import BASE

TRAIN_ENDS = {"A01": 11, "R13": 13, "R15": 15}
WINDOWS = {**TRAIN_ENDS, "A02": 19}
LAST_FEATURE = max(WINDOWS.values())
WEEKS = LAST_FEATURE + 5
FIELDS = tuple(f"repertoire_{i:03}" for i in range(7 * 4 * 7))
WIDTH = BASE + len(FIELDS)
GROUP = "曲库持续性"
# 档位先于统计量。与前 281 列分开登记，消融时不能误将时距输入原复听编码器。
INTERVAL_BUCKETS = ("start", "tie", "shorter", "matched", "longer")
INTERVAL_COUNTS = ("plays", "qualified", "organic_qualified", "complete", "short", "previous")
INTERVAL_FIELDS = tuple(
    f"interval_{k}_{v}" for k in INTERVAL_BUCKETS for v in INTERVAL_COUNTS
)
INTERVAL_WIDTH = WIDTH + len(INTERVAL_FIELDS)
INTERVAL_GROUP = "相邻时距"
EXTRA = (2, 6, 7, 9, 10, 12, 14)
TASKS = (
    "drop_50",
    "silent_1w",
    "drop_days_50",
    "drop_75",
    *(f"ratio_{k:02}" for k in EXTRA),
)
