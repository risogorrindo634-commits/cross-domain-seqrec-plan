# 用户状态演化 · 待验证的问题

[方向与进度](https://risogorrindo634-commits.github.io/panel-lab/#pwm/agenda) · [跨周传递的配对结果](yambda-02.md) · [字段组的预登记](grouping.md)

**优先检查字段压缩。** 第二轮 M − S 在三个种子上都改善，但限制跨周注意力的 Lm − Ls 仍有同样量级的差值。保留组均值后，改变跨周消息来源的 B − R 也没有一致优势。第三轮先把同一批字段分成十个语义组、十个均衡组或一个组。不根据某个已经跑完的种子提前决定接下来的结构。

后续候选均以同一历史截止、监督人群和任务为前提。它们没有占用第三轮名额。每个新批次须在真实执行前固定比较方向、等容量参照、成本与停止条件。平均训练内指标，不平均预测。跨期问题须走独立判定。

| 问题 | 借鉴来源 | 对照与否定方式 |
| --- | --- | --- |
| 短期突降和长期下滑是否相同 | [Spotify 的多时间尺度表示](https://github.com/risogorrindo634-commits/AIResearch/blob/1b7dca7eb805c935cd0eae8cbd74213585c6f9af/recsys/case-studies/spotify/README.md#L601-L604) | 固定字段分组和原任务头，比较一周与四周的相邻水平、差分及其交互。若水平对照也能解释提升，就停止差分归因。 |
| 稀疏列是否浪费分段 | [数值嵌入研究](https://arxiv.org/abs/2203.05556) | 训练侧分位数、标准化固定点与按列回退保持相同段数。标量投影另外记容量差异。没有一致改善就不调分段数量。 |
| 历史先压到字段还是组 | [iTransformer](https://arxiv.org/abs/2310.06625) | 现有逐列卷积已经利用局部时间信息。用相同容量检验在字段聚合前增加全历史摘要，不能只把新增参数带来的效果计入。 |
| 快、慢状态是否互补 | [Pinterest 的长期和短期兴趣](https://github.com/risogorrindo634-commits/AIResearch/blob/1b7dca7eb805c935cd0eae8cbd74213585c6f9af/recsys/case-studies/pinterest/README.md#L464-L468) | 两条不同遗忘速度的通道与两条同速通道使用相同参数。若没有稳定优势，保留单一时间尺度。 |
| 当前状态与旧状态的相似程度是否有用 | [阿里的相似度分布与增量状态](https://github.com/risogorrindo634-commits/AIResearch/blob/1b7dca7eb805c935cd0eae8cbd74213585c6f9af/recsys/case-studies/alibaba/README.md#L500-L502) | 在单用户已见历史上比较相似度与单纯时距。第一周没有严格更早的周，必须有合法空状态。相似度若没有额外价值就不扩大检索。 |
| 未来窗口信号能否缓解监督稀疏 | [Netflix 的窗口预测及时间边界](https://github.com/risogorrindo634-commits/AIResearch/blob/1b7dca7eb805c935cd0eae8cbd74213585c6f9af/recsys/case-studies/netflix/README.md#L619-L620) | 暂列工程提案。只容许已经在锚点内揭晓的历史目标，必须有同等训练步数的无辅助损失对照、遮蔽与未来泄漏反例。不通过现有入口发起。 |

## 人工检查能回答什么

在隔离开发副本中，5 种相邻窗口表示已通过昇腾前向、反传、分块和因果检查。单个模型为 115,769 个参数。每个分支的优化器更新次数为 0。后续若更换聚合方案，须重新检查实际提交。人工输入不能判定任何一个结构在真实数据上更好。

数值列的人工反例基于[分位数实现](../../model/norm.py)。在 98% 为零且非零部分连续的人工列上，8 段中有 7 段被撑到最小宽度。在均匀分布的连续列上为 0。二值稀疏列即使换分段，也只有两种输入值。不能据此推断 Yambda 里的稀疏列比例或者分类表现。

下面的复算使用已有模型代码，不生成监督标签，不拟合业务数据。宽度容差仅吸收单精度舍入。

```python
import torch
from model.norm import MIN_BIN_WIDTH, QuantileBins

for x in (torch.cat((torch.zeros(9800), torch.linspace(0.02, 2, 200))),
          torch.linspace(-1, 1, 10000)):
    x = x.reshape(-1, 1, 1)
    z = (x - x.mean()) / x.std(unbiased=False)
    bins = QuantileBins(1, 8)
    bins.accumulate(z, torch.ones_like(z))
    bins.finalize()
    print(int((bins.edges.diff() <= MIN_BIN_WIDTH + 2e-6).sum()))
```

这些问题只借用调研中的机制线索。跨公司或其他任务的收益不作为本项目的证据。[实验编排调研](https://github.com/risogorrindo634-commits/AIResearch/blob/1b7dca7eb805c935cd0eae8cbd74213585c6f9af/recsys/rsi-framework/design.md#L106-L113)给出实验卡的设计思路。现场的验签、计费、数据边界和判定仍以本仓契约为准。
