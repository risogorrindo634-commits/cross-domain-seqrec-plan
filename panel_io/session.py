"""逐周兴趣、质量及会话布局。"""

BASELINE = 85
INTEREST = 8
QUALITY = 8
SESSIONS = 3
STEPS = 8
CHANNELS = 5
SUMMARY = BASELINE + INTEREST + QUALITY
WIDTH = SUMMARY + SESSIONS * STEPS * CHANNELS


def group(index):
    if index < BASELINE + INTEREST:
        return "复听"
    return "播放质量" if index < SUMMARY else "会话事件"


def check_session(meta, task, mode):
    if mode == "off":
        return
    if (
        task != "drop_50"
        or meta.dataset != "yambda_500m"
        or meta.n_periods != 12
        or meta.period_unit != "week"
        or len(meta.columns) != WIDTH
        or any(
            (c.name, c.kind, c.transform, c.group)
            != (f"c_{i:03}", "numeric", "log1p", group(i))
            for i, c in enumerate(meta.columns[BASELINE:], BASELINE)
        )
    ):
        raise ValueError("01 §3：会话模型要求十二周完整兴趣、质量与事件布局")
