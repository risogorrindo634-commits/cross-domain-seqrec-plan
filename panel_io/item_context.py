"""冻结曲目上下文的列定义和适配器拟合记录。"""

DIM = 16
DAYS = 7
BASE = 85
WIDTH = BASE + DAYS * DIM


def check_days(meta):
    """日行为位置和相对时间单位是分层网络的输入契约。"""
    if (
        meta.dataset != "yambda_500m"
        or meta.n_periods != 12
        or meta.period_unit != "week"
        or len(meta.columns) not in (BASE, WIDTH)
        or any(
            (c.name, c.kind, c.group, c.transform)
            != (f"c_{i:03}", "numeric", "周内日序列" if i < 77 else "会话", "log1p")
            for i, c in enumerate(meta.columns[56:BASE], 56)
        )
    ):
        raise ValueError("01 §3：分层编码器要求 Yambda 的逐日行为与会话列")


def check_context(meta):
    """A03 必须沿用 A02 的冻结向量，不能重新拟合。"""
    check_days(meta)
    expected = {"A01": 11, "A02": 19, "A03": 19}.get(meta.anchor)
    if (
        expected is None
        or meta.dataset != "yambda_500m"
        or meta.n_periods != 12
        or meta.period_unit != "week"
        or len(meta.columns) != WIDTH
        or any(
            (c.name, c.kind, c.group, c.transform)
            != (f"c_{i:03}", "numeric", "日曲目", "none")
            for i, c in enumerate(meta.columns[BASE:], BASE)
        )
        or len(meta.fitted) != 1
        or meta.fitted[0].name != "item_context"
        or meta.fitted[0].max_period != expected
        or expected > meta.feature_end
        or len(meta.fitted[0].sha256 or "") != 64
    ):
        raise ValueError("01 §9：曲目自监督面板的列定义或拟合截止期不符")
    return meta.fitted[0].sha256
