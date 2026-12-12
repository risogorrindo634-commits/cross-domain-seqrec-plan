# 适配器：从公开数据集到面板

两个外部数据集怎么下载、怎么变成 01 契约的面板。方案（`面板格式实验方案.md`）定的是列
和任务，这里是把它落到两份具体数据上的那一层。

## 三步

```bash
# 1. 下载（按 revision 固定版本、校验 sha256、断点续传）
python3 -m adapters.download yambda  --out data/raw
python3 -m adapters.download vk_lsvd --out data/raw

# 2. 落成周表中间表（扫一遍原始数据，之后七个锚点都在这张表上切窗口）
python3 -m adapters.land yambda  --raw data/raw/yambda  --out data/weekly
python3 -m adapters.land vk_lsvd --raw data/raw/vk_lsvd --out data/weekly

# 3. 出锚点面板（写完过 panel_io.validate，再经 UsageLedger 读回一遍）
python3 -m adapters.build_panel yambda  --weekly data/weekly/yambda  --out data/panels
python3 -m adapters.build_panel vk_lsvd --weekly data/weekly/vk_lsvd --out data/panels
```

先看要下多少：`--dry-run`。下完之后重新对账：`--verify`。

中间表分两步而不是一步到面板，是因为一份原始数据要喂七个锚点。一步到底的话，每个锚点都得
把几 GB 原始数据重扫一遍，而且没法保证七次扫出来的是同一份数。

没网络也能跑通整条链路：`python3 -m adapters.sample both --out data/raw` 造一份照数据卡
schema 的小样本，再走第 2、3 步。样本里的数是随机的，只验证格式和算法，任何正例率、方差都
不能当结论。

## 要下的文件

| 数据集 | 文件 | 体积 | 必需 |
| --- | --- | --- | --- |
| Yambda（`yandex/yambda`，Apache-2.0） | `flat/500m/multi_event.parquet` | 3.84 GB | 是 |
| | `embeddings.parquet` | 13.8 GB | 否，只有内容簇（M5）要用 |
| VK-LSVD（`deepvk/VK-LSVD`，Apache-2.0） | `subsamples/ur0.01/train/week_00…24.parquet` | 合计约 2.8 GB | 是 |
| | `subsamples/ur0.01/validation/week_25.parquet` | 约 125 MB | 是 |
| | `metadata/items_metadata.parquet`、`users_metadata.parquet` | 体积是估的 | 是 |
| | `item_embeddings.npz` | 64 维 float16 | 否，同上 |

Yambda 的 500M 子集里五类事件各有一个单独文件（listens 3.68 GB、likes 77.9 MB 等），内容
与 `multi_event.parquet` 完全重复，所以只下合并的那一份。

## 两份数据的硬约束

**Yambda 的 500M 子集是 10 万用户**，不是方案存储估算里假设的 100 万（100 万用户那一档是
5B 子集）。所以面板的行数和体积按方案的表除以 10 看。10 万正好压在 01 §2 的用户数下限上。

**Yambda 没有日历时间。** `timestamp` 是「距数据集第一条事件的秒数」（论文 3.3 节），没有
时区、没有自然周一。所以周边界是「距 T_start 第 k 个 7×86400 秒」，`hour_share_*` 和
`dow_share_*` 是相对 T_start 的相位，不是当地钟点。要对齐真实星期就用
`--week-offset-seconds` 整体平移。数据卡说时间戳按 5 秒分箱，但没说存的是秒还是 5 秒格数，
所以落地时按最大值反推（两种解释差 5 倍，只有一种落在论文说的约 11 个月里），判不出来就
报错，不猜。

**VK-LSVD 一条时间戳都没有**，只有「第几周的文件」和文件内的时序。于是：

* 周期单位只能是周，没有更细的粒度；
* 方案里 38 个靠钟点、会话、间隔算的列在这份数据上算不出来，不是没写，是算不了；
* 多样性和重复率按 `author_id` 算，不按视频 ID。数据集只留每个（用户，视频）的首次交互，
  所以「不同视频数」恒等于交互数，是一列常数。

**VK 的用户属性没进面板。** `train_interactions_rank` 是用全部训练周算出来的，当静态列用
就把未来信息漏进了特征窗口；`geo` 是「最常出现的地点」，同样跨窗口。

## 读取为什么要过账本

模型只能从 `UsageLedger` 读面板（03 §1）。但账本只认面板目录，中间表这一层它管不着。所以
中间表自己记一份读取登记（`WeeklyStore.read` 每次都要给 `purpose` 和 `why`），生成面板时
断言「特征没越过 `feature_end`、标签只落在标签窗口」，登记连同来源信息写进面板目录的
`adapter_reads.json`、`adapter_provenance.json`。面板写完还要经 `UsageLedger` 真读一遍
（`norm_stats` 用途），证明它能从模型那条唯一的读路径上读出来，不只是格式对。

## 方案里「待核实」各项的结果

| 项 | 结果 |
| --- | --- |
| 两份数据的时间跨度和许可 | 都是 Apache-2.0。Yambda 约 11 个月（论文：训练 300 天、间隔 30 分钟、测试 1 天），约 43 周；VK 的 ur0.01 是 26 个周文件（train 0–24 加 validation 25），测试周不公开。确切周数要等真下完按 `weekly_meta.json` 的 `n_weeks` 看 |
| Yambda 嵌入维度 | 数据卡没写，只说 772 万个 track。要下 13.8 GB 的 `embeddings.parquet` 才知道。内容簇是 M5 的事，先没下 |
| 时间戳的时区和精度 | Yambda：相对首事件的秒数，5 秒精度，无时区、无日历锚点（见上）。VK：没有时间戳，精度就是一周 |
| VK 的 item 向量会不会漏行为 | 数据卡写的是「只用内容训练，没有协同信号」，论文补了一句「局部模型 + 截断 SVD」。按数据卡的说法行为泄漏的风险基本排除，但 SVD 在哪个集合上拟合没说，用它的时候仍要当成外来特征对待 |
| VK ur0.01 的行数和体积 | 10 万用户、407,854,360 次交互，train 合计约 2.8 GB |
| 有没有重复周 | 要等真下完。检查已经写好：每周一个与行序无关的指纹，两周指纹相同就报错；VK 另外比对周文件是否逐字节相同。论文说每个（用户，视频）只留首次交互 |

没核实的，就当没核实：上表里凡是写「要等真下完」的，都是沙箱连不上数据集下载源、一个字节
真实数据都没拿到的结果。链路是在 `adapters.sample` 造的样本上跑通的。
