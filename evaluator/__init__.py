"""评测器（契约 02）。

指标层（`metrics` / `paired`）和判定层（`verdict` / `premise`）分开：判定层只吃
`PairedResult`，所以 02 §8 的七个判定样例不碰数据就能跑。
"""

from evaluator.metrics import MetricError, PointMetrics, point_metrics, weighted_ap, weighted_auc
from evaluator.paired import PairedResult, from_interval, paired_bootstrap
from evaluator.verdict import Direction, Expect, Judgement, Verdict, direction, judge, question_verdict, sigma0_from, threshold

__all__ = [
    "Direction",
    "Expect",
    "Judgement",
    "MetricError",
    "PairedResult",
    "PointMetrics",
    "Verdict",
    "direction",
    "from_interval",
    "judge",
    "paired_bootstrap",
    "point_metrics",
    "question_verdict",
    "sigma0_from",
    "threshold",
    "weighted_ap",
    "weighted_auc",
]
