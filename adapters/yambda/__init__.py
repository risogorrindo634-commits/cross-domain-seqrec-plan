"""Yambda（`yandex/yambda`，flat/500m）：原始事件 → 用户 × 周中间表。

原始字段（数据卡）：`uid`、`item_id`、`timestamp`（uint32）、`is_organic`（uint8）、
`event_type`（listen / like / dislike / unlike / undislike）、`played_ratio_pct`、
`track_length_seconds`（后两列只有 listen 有）。文件按 `(uid, timestamp)` 升序。

**时间戳。** 论文 3.3 节：T' = [(T − T_start) / 5] × 5，T_start 是整个数据集第一条事件的
时间。所以它是「距第一条事件的秒数」，5 秒精度，**没有时区、没有日历锚点**。由此：

- 数据集第 0 周从第一条事件那一刻开始，不落在任何固定的星期几上；
- 「24 个小时的占比」「7 天的占比」是相对 T_start 的相位，不是当地钟点和星期；
- 两个数据集的周边界不可能对齐到同一个星期几（方案风险表「日历节律」那一条做不到）。

`--week-offset-seconds` 留了一个旋钮：拿到全量数据后，可以从按小时的活跃度谷底估出
T_start 在一天里的大致相位，再把周边界挪过去。落地时这个值写进中间表的 meta。

数据卡写的是「Delta times, binned into 5s units」，和论文公式（乘回 5、单位是秒）读法
不一样。所以单位不写死：`detect_timestamp_unit` 按最大值看跨度是不是约 11 个月，再查
整除性，两种都对不上就报错，不猜。
"""
