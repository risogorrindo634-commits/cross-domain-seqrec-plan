"""M4 的模型层：两条轴、分段线性嵌入、跨列混合、线性捷径（技术实现方案 要改的（一））。

一条不变量一个测试，能写成反例的都写成反例：

- 列轴分块与不分块是同一个函数（方案 风险 2 要的那个对照，比的是速度不是模型）；
- 分块之后一次只有一块列令牌活着（M4 第三条验收「700 列下按列轴分块后显存在卡内」背后
  的那条结构保证）；
- 列轴切法全仓只有一份（`panel_io.reader.chunk_slices`）；
- 分段点单调、隔得开，常数列上不除以 0；
- 缺席期（`present = 0`）不走嵌入，走一个学出来的缺席向量（审视（三））；
- 历史标签「未知」和「0」不是同一个输入（01 §6、04 §5.3）；
- 三类周期列、静态列、`present` 都真的连到了 logit 上；
- 捷径是一条不经过混合的通路（04 §2.3），而且能单独消融；
- 每一个参数都落在某一个 `PARAM_GROUPS` 组里，否则 `--init` 会悄悄不继承它；
- `model/` 里没有那几个会在昇腾上静默落回主机的算子（方案 昇腾四件实事（二））。

要 torch，缺了整个文件跳过。
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="M4 的模型层要 torch（03 §2 白名单内）")

from model.batch import TensorBatch  # noqa: E402
from model.columns import ColumnPlan  # noqa: E402
from model.config import PARAM_GROUPS, ModelConfig  # noqa: E402
from model.encoder import peak_token_bytes  # noqa: E402
from model.errors import ModelError  # noqa: E402
from model.net import PanelNet, group_of  # noqa: E402
from model.norm import GRID_LIMIT, MIN_BIN_WIDTH, QuantileBins  # noqa: E402
from panel_io.reader import chunk_slices  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
FINGERPRINT = "0" * 64


def make_plan(*, n_numeric: int = 6, n_enum: int = 2, n_hist: int = 1, n_periods: int = 6) -> ColumnPlan:
    """一份小而全的列清单：三类周期列都有，静态列两类都有，语义组两个。"""
    return ColumnPlan(
        numeric=tuple(f"c_{i:03d}" for i in range(n_numeric)),
        enum=tuple(f"c_{100 + i:03d}" for i in range(n_enum)),
        enum_n_values=tuple(3 + i for i in range(n_enum)),
        hist=tuple(f"h_{i:03d}" for i in range(n_hist)),
        numeric_group_ids=tuple(i % 2 for i in range(n_numeric)),
        enum_group_ids=tuple(0 for _ in range(n_enum)),
        hist_group_ids=tuple(1 for _ in range(n_hist)),
        groups=("计数", "时长"),
        n_static_numeric=1,
        static_enum_n_values=(3,),
        n_periods=n_periods,
    )


def make_batch(plan: ColumnPlan, *, b: int = 5, seed: int = 0, absent: bool = True) -> TensorBatch:
    """造一批张量。形状和字段名跟着 `PanelBatch`，和读取器出来的那一份一致。"""
    g = torch.Generator().manual_seed(seed)
    p = plan.n_periods
    present = torch.ones(b, p, 1)
    if absent:
        present[0, 0, 0] = 0.0  # 第一个用户的第一期缺席
        present[1, 2, 0] = 0.0
    numeric = torch.rand(b, p, plan.n_numeric, generator=g) * 4.0
    numeric = numeric * present  # 缺席期数值列填 0（01 §6）
    enum = torch.stack(
        [
            torch.randint(0, v + 1, (b, p), generator=g)
            for v in (plan.enum_n_values or ())
        ],
        dim=-1,
    ) if plan.n_enum else torch.zeros(b, p, 0, dtype=torch.long)
    hist_known = (torch.rand(b, p, plan.n_hist, generator=g) > 0.3).float()
    hist_value = (torch.rand(b, p, plan.n_hist, generator=g) > 0.5).float() * hist_known
    return TensorBatch(
        user_id=np.array([f"u{i}" for i in range(b)], dtype=object),
        numeric=numeric,
        enum=enum,
        hist_value=hist_value,
        hist_known=hist_known,
        present=present,
        static_num=torch.rand(b, plan.n_static_numeric, generator=g) * 10.0,
        static_enum=torch.randint(0, 4, (b, len(plan.static_enum_n_values)), generator=g),
        label=torch.randint(0, 2, (b,), generator=g).float(),
        pad_mask=torch.ones(b),
    )


def build(plan: ColumnPlan, *, batches=(), seed: int = 0, **kwargs) -> PanelNet:
    """建网 + 拟合统计量与分段点。`kwargs` 直接进 `ModelConfig`。"""
    cfg = ModelConfig(d_model=16, d_col=4, n_layers=1, enc_layers=1, n_heads=2, **kwargs)
    torch.manual_seed(seed)
    net = PanelNet(cfg, FINGERPRINT, plan=plan)
    data = list(batches) or [make_batch(plan, seed=seed)]
    net.norm.fit_from_batches(iter(data))
    net.norm.fit_bins_from_batches(iter(data))
    net.eval()
    return net


# --------------------------------------------------------------- 列轴分块


@pytest.mark.parametrize("chunks", [1, 2, 3, 7, 64])
def test_chunking_is_the_same_function_as_not_chunking(chunks):
    """方案 风险 2：分块的对照比的是速度和显存，不是两个不同的模型。

    跨列混合按列可加（在线 softmax + 组内求和），所以分块只改变浮点加法的顺序。要是哪天
    有人把混合改成需要一次看到全部列的写法（真正的列×列注意力），这条会立刻掉下来。
    """
    plan = make_plan(n_numeric=6)
    data = [make_batch(plan, seed=1)]
    base = build(plan, batches=data, column_chunks=1)
    with torch.no_grad():
        want = base(data[0])
    other = build(plan, batches=data, column_chunks=chunks)
    other.load_state_dict(base.state_dict())
    with torch.no_grad():
        got = other(data[0])
    assert torch.allclose(want, got, atol=1e-5), (
        f"分块 {chunks} 和不分块的输出不一样：最大差 {float((want - got).abs().max()):.3e}"
    )


def test_chunking_never_materialises_the_whole_column_axis(monkeypatch):
    """M4 第三条验收背后的结构保证：一次只有一块列令牌活着。

    分块要是只在外面切、里面还是整块算，显存一点都省不下来——而这件事在 CPU 上看不出来，
    只有上了卡才炸。所以这里直接量「每次调用拿到几列」。
    """
    plan = make_plan(n_numeric=9, n_enum=2, n_hist=1)  # 列令牌轴 12 列
    data = [make_batch(plan, seed=2)]
    net = build(plan, batches=data, column_chunks=4)
    widths: list[int] = []
    original = net.enc.tokens

    def spy(batch, numeric_norm, edges, sl):
        out = original(batch, numeric_norm, edges, sl)
        widths.append(int(out.shape[2]))
        return out

    monkeypatch.setattr(net.enc, "tokens", spy)
    with torch.no_grad():
        net(data[0])
    assert widths, "一块都没算，分块的循环根本没跑"
    assert sum(widths) == plan.n_tokens, f"列令牌漏了或重了：{widths} 对 {plan.n_tokens}"
    assert max(widths) == math.ceil(plan.n_tokens / 4), f"有一块是整条列轴：{widths}"


def test_the_column_split_is_defined_in_exactly_one_place():
    """两层各写一遍切法，迟早切出两种，于是分块的消融结果不可比。"""
    plan = make_plan(n_numeric=9, n_enum=2, n_hist=1)
    net = build(plan, column_chunks=5)
    assert net.enc.chunks(5) == chunk_slices(plan.n_tokens, 5)
    # 读取器切的是数值列那根轴，用的是同一个函数
    from panel_io.reader import PanelReader

    assert chunk_slices(9, 5) == [slice(0, 2), slice(2, 4), slice(4, 5), slice(5, 7), slice(7, 9)]
    assert chunk_slices(3, 1) == [slice(0, 3)]
    assert chunk_slices(0, 4) == [slice(0, 0)]
    with pytest.raises(ValueError, match="chunks"):
        chunk_slices(3, 0)
    assert PanelReader is not None  # 读取器的那一份在 tests/test_reader.py 里查


def test_recomputing_a_chunk_changes_nothing_but_the_memory():
    """`recompute_chunks` 只改中间量留不留，前向和梯度都该和留着的那条路一样。

    块函数里没有 dropout、没有随机性，所以重算出来的是同一个值；要是哪天往块里塞了
    带随机性的东西（dropout、随机掩码），这一条会掉下来，而那正是该知道的时候。
    """
    plan = make_plan(n_numeric=7, n_enum=2, n_hist=1)
    data = [make_batch(plan, seed=11)]
    keep = build(plan, batches=data, column_chunks=3)
    redo = build(plan, batches=data, column_chunks=3, recompute_chunks=True)
    redo.load_state_dict(keep.state_dict())
    grads = []
    for net in (keep, redo):
        net.zero_grad()
        net(data[0]).sum().backward()
        grads.append({n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None})
    assert set(grads[0]) == set(grads[1]), "重算那条路有参数没拿到梯度"
    worst = max(
        float((grads[0][n] - grads[1][n]).abs().max()) for n in grads[0]
    )
    assert worst < 1e-5, f"重算改变了梯度：最大差 {worst:.3e}"


def test_the_chunk_function_only_depends_on_its_own_chunk():
    """重算的前提：一块的贡献只跟这一块有关，不含跨块的跑动状态。

    所以把块的顺序倒过来算，每一块的四个输出一个都不该变（合并时才用到彼此的最大值）。
    """
    from model.mixer import chunk_partials

    plan = make_plan(n_numeric=8, n_enum=0, n_hist=0)
    data = [make_batch(plan, seed=12)]
    net = build(plan, batches=data, column_chunks=4)
    batch, edges = data[0], net.norm.bins.edges
    norm = net.normalized(batch)
    with torch.no_grad():
        forward = [chunk_partials(net.enc, net.mix, batch, norm, edges, sl) for sl in net.column_chunks]
        backward = [
            chunk_partials(net.enc, net.mix, batch, norm, edges, sl)
            for sl in reversed(net.column_chunks)
        ]
    for a, b in zip(forward, reversed(backward)):
        for x, y in zip(a, b):
            assert torch.equal(x, y)


def test_peak_token_bytes_scales_down_with_chunks():
    """估算函数本身：分块把一张列令牌张量整体除以块数。"""
    whole = peak_token_bytes(512, 26, 700, 8, 1)
    assert whole == 512 * 26 * 700 * 8 * 4
    assert peak_token_bytes(512, 26, 700, 8, 4) == 512 * 26 * 175 * 8 * 4
    assert peak_token_bytes(512, 26, 0, 8, 4) == 0


# ------------------------------------------------------------------ 分段点


def test_bin_edges_are_monotone_and_never_divide_by_zero():
    """常数列上所有分位数相等。不撑开就会在 (x − e_t) / (e_{t+1} − e_t) 上除以 0。"""
    bins = QuantileBins(n_cols=3, n_bins=8)
    x = torch.zeros(4, 5, 3)
    x[:, :, 1] = 1.5  # 常数列
    x[:, :, 2] = torch.linspace(-3, 3, 4 * 5).view(4, 5)
    bins.accumulate(x, torch.ones(4, 5, 1))
    bins.finalize()
    edges = bins.edges
    diffs = edges[:, 1:] - edges[:, :-1]
    # 撑开是在 float64 上算的，存成 float32 之后 0.01 会变成 0.00999999，所以留一点余量
    floor = MIN_BIN_WIDTH * (1.0 - 1e-5)
    assert bool((diffs >= floor).all()), f"分段点没撑开：{float(diffs.min()):.3e}"
    assert bool(torch.isfinite(edges).all())


def test_bin_edges_track_the_quantiles():
    """分段点取的是分位数：均匀分布上，中间那个该落在中位数附近。"""
    bins = QuantileBins(n_cols=1, n_bins=4)
    x = torch.linspace(-2.0, 2.0, 4000).view(1, 4000, 1)
    bins.accumulate(x, torch.ones(1, 4000, 1))
    bins.finalize()
    edges = bins.edges[0]
    for i, want in enumerate((-2.0, -1.0, 0.0, 1.0, 2.0)):
        assert abs(float(edges[i]) - want) < 0.05, f"第 {i} 个分段点是 {float(edges[i])}，想要 {want}"


def test_bin_edges_do_not_depend_on_batch_order():
    """直方图的格子是整数计数，相加精确，所以分位数与批序无关（03 §3 的 1e-4 白送一条）。"""
    chunks = [torch.randn(3, 4, 2) for _ in range(5)]
    first, second = QuantileBins(2, 8), QuantileBins(2, 8)
    for c in chunks:
        first.accumulate(c, torch.ones(3, 4, 1))
    for c in reversed(chunks):
        second.accumulate(c, torch.ones(3, 4, 1))
    first.finalize()
    second.finalize()
    assert torch.equal(first.edges, second.edges)


def test_bins_ignore_absent_and_padded_cells():
    """缺席期的 0 和补位行不是观测，不该把分位数拽向 0。"""
    bins = QuantileBins(1, 4)
    x = torch.cat([torch.full((1, 6, 1), 3.0), torch.zeros(1, 6, 1)], dim=1)
    weight = torch.cat([torch.ones(1, 6, 1), torch.zeros(1, 6, 1)], dim=1)
    bins.accumulate(x, weight)
    bins.finalize()
    assert float(bins.edges[0, 0]) > 2.5, f"0 被统计进去了：{bins.edges[0]}"


def test_an_unfitted_embedding_refuses_to_run():
    """n_bins > 0 却没有分段点，是个反例：不许当成「分段点全是 0」接着跑。"""
    from model.embed import PiecewiseLinearEmbedding

    ple = PiecewiseLinearEmbedding(3, 8, 4)
    with pytest.raises(ModelError, match="分段点"):
        ple(torch.zeros(2, 5, 3), torch.ones(2, 5, 1), None)


def test_values_outside_the_grid_are_clamped_not_dropped():
    """归一化之后还在 ±8 之外的是极端离群值，夹进两端的格子，不许丢。"""
    bins = QuantileBins(1, 2)
    x = torch.tensor([[[GRID_LIMIT * 10.0], [-GRID_LIMIT * 10.0]]])
    bins.accumulate(x, torch.ones(1, 2, 1))
    bins.finalize()
    assert float(bins.counts.sum()) == 2.0


# ----------------------------------------------------- 缺席、未知、接线


def test_absent_periods_do_not_go_through_the_embedding():
    """审视（三）：`present = 0` 上数值列填的是 0，嵌入 0 会被读成「这一期真的是 0」。

    反例做法：把缺席那一格的数值改掉，列令牌一点都不该动；再把在席的一格改掉，它必须动。
    只有前半条的话，整条路断掉也能通过。
    """
    plan = make_plan(n_numeric=3, n_enum=0, n_hist=0)
    data = [make_batch(plan, seed=3)]
    net = build(plan, batches=data)
    batch = data[0]
    assert float(batch.present[0, 0, 0]) == 0.0, "这一格本该是缺席的"
    assert float(batch.present[2, 0, 0]) == 1.0, "这一格本该是在席的"

    def tokens_with(row: int, period: int) -> torch.Tensor:
        meddled = batch._replace(numeric=batch.numeric.clone())
        meddled.numeric[row, period, :] = 99.0
        with torch.no_grad():
            return net.enc.tokens(
                meddled, net.normalized(meddled), net.norm.bins.edges, slice(0, plan.n_tokens)
            )

    with torch.no_grad():
        base = net.enc.tokens(
            batch, net.normalized(batch), net.norm.bins.edges, slice(0, plan.n_tokens)
        )
    assert torch.allclose(base, tokens_with(0, 0), atol=1e-6), "缺席期的取值居然影响了列令牌"
    assert not torch.allclose(base, tokens_with(2, 0), atol=1e-6), "在席期的取值没进列令牌"


def test_an_absent_cell_is_not_the_same_as_a_genuine_zero():
    """缺席走学出来的缺席向量，取值 0 走嵌入——两者必须不同（01 §6）。

    这是「嵌入 0 当缺席」那种写法的反例：那样写的话下面两个会一模一样。
    """
    from model.embed import PiecewiseLinearEmbedding

    torch.manual_seed(0)
    ple = PiecewiseLinearEmbedding(2, 4, 3)
    with torch.no_grad():
        ple.absent.normal_(0.0, 1.0)
    edges = torch.tensor([[-2.0, -1.0, 0.0, 1.0, 2.0], [-2.0, -1.0, 0.0, 1.0, 2.0]])
    zeros = torch.zeros(1, 1, 2)
    with torch.no_grad():
        absent = ple(zeros, torch.zeros(1, 1, 1), edges)
        genuine = ple(zeros, torch.ones(1, 1, 1), edges)
    assert torch.allclose(absent[0, 0, 0], ple.absent, atol=1e-6)
    assert torch.allclose(absent[0, 0, 1], ple.absent, atol=1e-6), "缺席向量是所有列共用的一个"
    assert not torch.allclose(absent, genuine, atol=1e-6), "缺席和真的取 0 变成同一个输入了"


def test_present_itself_reaches_the_logit():
    """`present` 必须进输入（审视（三））：改它，logit 要动。"""
    plan = make_plan(n_numeric=3, n_enum=1, n_hist=1)
    data = [make_batch(plan, seed=4)]
    net = build(plan, batches=data)
    batch = data[0]
    flipped = batch._replace(present=torch.ones_like(batch.present))
    with torch.no_grad():
        assert not torch.allclose(net(batch), net(flipped), atol=1e-6)


def test_unknown_history_is_not_the_same_input_as_zero():
    """01 §6 要求未知与负例分开表示；04 §5.3 说把未知当负例是一类真实错误。"""
    plan = make_plan(n_numeric=2, n_enum=0, n_hist=2)
    data = [make_batch(plan, seed=5)]
    net = build(plan, batches=data)
    batch = data[0]
    unknown = batch._replace(
        hist_value=torch.zeros_like(batch.hist_value), hist_known=torch.zeros_like(batch.hist_known)
    )
    negative = batch._replace(
        hist_value=torch.zeros_like(batch.hist_value), hist_known=torch.ones_like(batch.hist_known)
    )
    with torch.no_grad():
        assert not torch.allclose(net(unknown), net(negative), atol=1e-6)


@pytest.mark.parametrize("field", ["numeric", "enum", "hist_value", "static_num", "static_enum"])
def test_every_kind_of_column_reaches_the_logit(field):
    """M3 查过「特征接到了预测头上」，M4 把它按列的种类各查一遍。

    三类周期列加静态列两类，哪一类没接上，这里就掉一条。悄悄不接是最难查的：指标只会
    低一点，不会报错。
    """
    plan = make_plan(n_numeric=3, n_enum=2, n_hist=1)
    data = [make_batch(plan, seed=6)]
    net = build(plan, batches=data)
    batch = data[0]
    value = getattr(batch, field)
    if value.dtype == torch.long:
        changed = torch.zeros_like(value)
    else:
        changed = value + 1.0
    meddled = batch._replace(**{field: changed})
    with torch.no_grad():
        before, after = net(batch), net(meddled)
    assert not torch.allclose(before, after, atol=1e-6), f"{field} 没有连到 logit 上"


# ------------------------------------------------------------------ 捷径


def test_the_shortcut_is_a_path_that_skips_all_mixing():
    """04 §2.3：单周单列靠近阈值的信息要有一条不经过任何混合的通路。

    把捷径的权重清零，logit 的变化量应当正好等于捷径原来那一份。
    """
    plan = make_plan(n_numeric=4, n_enum=1, n_hist=1)
    data = [make_batch(plan, seed=7)]
    net = build(plan, batches=data, use_shortcut=True)
    batch = data[0]
    with torch.no_grad():
        net.skip.weight.normal_(0.0, 1.0)
        net.skip.bias.normal_(0.0, 1.0)
        full = net(batch)
        side = net.shortcut(batch)
        net.skip.weight.zero_()
        net.skip.bias.zero_()
        without = net(batch)
    assert not torch.allclose(side, torch.zeros_like(side), atol=1e-6)
    assert torch.allclose(full - without, side, atol=1e-5)


def test_the_shortcut_only_looks_at_the_anchor_period():
    """方案写的是「锚点期（period = P−1）的原始列」，所以改别的期它不该动。"""
    plan = make_plan(n_numeric=4, n_enum=0, n_hist=0)
    data = [make_batch(plan, seed=8)]
    net = build(plan, batches=data, use_shortcut=True)
    batch = data[0]
    earlier = batch._replace(numeric=batch.numeric.clone())
    earlier.numeric[:, 0, :] += 5.0
    anchor = batch._replace(numeric=batch.numeric.clone())
    anchor.numeric[:, -1, :] += 5.0
    with torch.no_grad():
        assert torch.allclose(net.shortcut(batch), net.shortcut(earlier), atol=1e-6)
        assert not torch.allclose(net.shortcut(batch), net.shortcut(anchor), atol=1e-6)


def test_the_shortcut_can_be_ablated_away():
    """`use_shortcut = false` 的那一版里不该有 skip 参数，否则消融只是个标签。"""
    plan = make_plan()
    net = build(plan, use_shortcut=False)
    assert net.skip is None
    assert not [n for n, _ in net.named_parameters() if n.startswith("skip.")]
    with torch.no_grad():
        assert torch.allclose(net.shortcut(make_batch(plan)), torch.zeros(5), atol=0)


# ------------------------------------------------------------ 两个对照


def test_the_single_projection_control_runs_and_has_no_column_parameters():
    """段 1 的对照：「相对段 0 不到 +0.002 就停下重想输入层」要有个东西可比。"""
    plan = make_plan(n_numeric=5, n_enum=1, n_hist=1)
    data = [make_batch(plan, seed=9)]
    net = build(plan, batches=data, input_layer="projection")
    with torch.no_grad():
        out = net(data[0])
    assert out.shape == (5,)
    assert not [n for n, _ in net.named_parameters() if n.startswith("enc.")], (
        "一次投影的对照里不该有按列的参数，否则它就不是对照了"
    )
    assert [n for n, _ in net.named_parameters() if n.startswith("mix.")]


def test_zero_bins_is_the_scalar_projection_control_not_a_switch_off():
    """`n_bins = 0` 是「每列一个标量投影」的对照，仍然按列建参数，仍然算得出来。"""
    plan = make_plan(n_numeric=4, n_enum=0, n_hist=0)
    data = [make_batch(plan, seed=10)]
    net = build(plan, batches=data, n_bins=0)
    assert net.enc.ple.n_feat == 1
    assert not net.norm.bins.enabled
    with torch.no_grad():
        assert torch.isfinite(net(data[0])).all()


def test_an_unknown_input_layer_is_refused():
    plan = make_plan()
    with pytest.raises(ModelError, match="input_layer"):
        PanelNet(ModelConfig(input_layer="随便写的"), FINGERPRINT, plan=plan)


@pytest.mark.parametrize(
    ("field", "value", "word"),
    [
        ("input_layer", "随便写的", "input_layer"),
        ("n_bins", -1, "n_bins"),
        ("column_chunks", 0, "column_chunks"),
        ("enc_layers", -1, "层数"),
        ("d_col", 0, "d_col"),
    ],
)
def test_load_recipe_refuses_nonsense(tmp_path, field, value, word):
    """recipe 里写错一个数，要在建网之前就报出来，而不是在第三个 epoch 崩。"""
    import json

    from model.config import ConfigError, load_recipe

    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"name": "bad", "model": {field: value}}), encoding="utf-8")
    with pytest.raises(ConfigError, match=word):
        load_recipe(path)


def test_recompute_without_chunks_is_refused(tmp_path):
    """只有一块还重算，是白跑一遍前向而省不下显存——当成写错，别默默照做。"""
    import json

    from model.config import ConfigError, load_recipe

    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps({"name": "bad", "model": {"recompute_chunks": True, "column_chunks": 1}}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="recompute_chunks"):
        load_recipe(path)


# ------------------------------------------------- 参数分组与昇腾算子


@pytest.mark.parametrize("input_layer", ["columns", "projection"])
def test_every_parameter_belongs_to_a_group(input_layer):
    """`PARAM_GROUPS` 认不出来的参数，`--init` 会悄悄不继承它——最难查的一类错。"""
    plan = make_plan()
    net = build(plan, input_layer=input_layer)
    orphans = [n for n, _ in net.named_parameters() if group_of(n) is None]
    assert not orphans, f"这些参数不属于任何组：{orphans}"
    # 反例：随便起个名字就认不出来，所以上面那条断言不是恒真的
    assert group_of("随手加的一层.weight") is None


def test_the_four_groups_all_have_parameters():
    """四个组都要有东西，否则 A1 / A2 那两个消融里有一个是空操作。"""
    plan = make_plan()
    net = build(plan)
    counts = net.param_counts()
    for group in ("projection", "body", "head"):
        assert counts[group] > 0, f"{group} 组是空的"
    assert counts["norm"] == 0, "norm 组只有缓冲区（统计量和分段点），没有可训练参数"
    assert sum(v for k, v in counts.items() if k in PARAM_GROUPS) == net.n_params


#: 方案 昇腾四件实事（二）列的那几个会静默落回主机、或者在 NPU 上走不通的算子。
FORBIDDEN_CALLS = frozenset(
    {
        "scaled_dot_product_attention",
        "TransformerEncoder",
        "TransformerEncoderLayer",
        "MultiheadAttention",
        "Embedding",  # 要 padding_idx 和稀疏梯度，换成 index_select（见 model/embed.py）
        "masked_select",
        "bincount",
        "unique",
    }
)

#: 这几个关键字参数本身就是问题，不论挂在谁身上。
FORBIDDEN_KEYWORDS = frozenset({"padding_idx", "sparse"})


def test_the_model_package_avoids_the_operators_that_fall_back_to_host():
    """注意力自己写 matmul + softmax，查表不用 `nn.Embedding`、不用稀疏梯度。

    扫的是 AST 里真正的调用和关键字，不是文本：这几个名字在文档字符串里出现是在说明
    「为什么不用」，不该被算成用了。它挡的不是今天的代码，是下一个人图省事换回融合算子
    的那一天。
    """
    hits: list[str] = []
    for path in sorted((REPO / "model").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_CALLS:
                hits.append(f"{path.name}:{node.lineno} 用了 {node.attr}")
            elif isinstance(node, ast.Name) and node.id in FORBIDDEN_CALLS:
                hits.append(f"{path.name}:{node.lineno} 用了 {node.id}")
            elif isinstance(node, ast.keyword) and node.arg in FORBIDDEN_KEYWORDS:
                hits.append(f"{path.name}:{node.lineno} 传了 {node.arg}=")
    assert not hits, "；".join(hits)


def test_the_operator_scan_would_catch_a_relapse():
    """上面那条扫描的反例：真写了融合注意力，它得报出来。"""
    tree = ast.parse("y = torch.nn.functional.scaled_dot_product_attention(q, k, v)\n")
    found = [
        n.attr
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute) and n.attr in FORBIDDEN_CALLS
    ]
    assert found == ["scaled_dot_product_attention"]


def test_histogram_remains_on_host():
    bins = QuantileBins(n_cols=4, n_bins=8).to("meta")
    assert bins.edges.device.type == "meta"
    assert bins.counts.device.type == "cpu"
    assert "counts" not in bins.state_dict()


@pytest.mark.parametrize("mode", ["qualified", "multi"])
def test_activity_branch_uses_only_observed_history(mode):
    plan = make_plan(n_periods=12)
    net = build(plan, input_layer="projection", n_bins=0, activity=mode)
    batch = make_batch(plan)
    logits = net(batch)
    changed = batch.numeric.clone()
    changed[0, 0] = 1000
    torch.testing.assert_close(logits, net(batch._replace(numeric=changed, label=None)))
    logits.sum().backward()
    assert net.activity.project[0].weight.grad.abs().sum() > 0
    assert not net.param_counts().get("(未分组)")
    with pytest.raises(ModelError, match="十二周"):
        build(make_plan(n_periods=8), activity=mode)


def test_activity_scales_and_empty_history():
    from model.activity import Activity

    branch = Activity("qualified", 8, 0)
    raw = torch.zeros(2, 12, 3)
    raw[0, :, 2] = torch.tensor([1, 2, 3, 4] * 2 + [5, 0, 0, 0])
    present = torch.ones(2, 12, 1)
    features = branch.features(torch.log1p(raw), present)
    assert torch.isfinite(features).all()
    torch.testing.assert_close(features[0, :3], torch.log1p(torch.tensor([10., 10., 5.])))
    raw[:, :, :2] = 999
    torch.testing.assert_close(features, branch.features(torch.log1p(raw), present))
    with pytest.raises(ModelError):
        Activity("bad", 8, 0)


def test_forecast_cannot_see_its_target():
    from model.activity import WindowEncoder

    encoder = WindowEncoder(16)
    x = torch.zeros(2, 12, 3)
    mask = torch.ones(2, 12, 1)
    pred, target = encoder.historical(x, mask)
    assert pred.shape == target.shape == (2, 5)
    for i in range(5):
        changed = x.clone()
        changed[:, i + 4:i + 8, 2] = torch.log1p(torch.tensor(2.))
        p, y = encoder.historical(changed, mask)
        torch.testing.assert_close(p[:, i], pred[:, i])
        torch.testing.assert_close(y[:, i], torch.full((2,), np.log(9), dtype=torch.float32))
    assert not target.requires_grad


def test_auxiliary_ignores_unusable_and_trains_shared_encoder():
    from model.loop import historical_loss

    plan = make_plan(n_periods=12)
    batch = make_batch(plan, b=3)
    model = build(plan, activity="qualified", window_encoder=True, input_layer="projection", n_bins=0)
    numeric = batch.numeric.clone().requires_grad_(True)
    batch = batch._replace(numeric=numeric, pad_mask=torch.tensor([0., 1., 1.]),
                           label=torch.tensor([1., float("nan"), 0.]))
    loss = historical_loss(model, batch)
    loss.backward()
    assert numeric.grad[:2].abs().sum() == 0
    assert model.window.project[0].weight.grad.abs().sum() > 0
    assert model.window.forecast.weight.grad.abs().sum() > 0
    assert historical_loss(model, batch._replace(label=None)).item() == 0
    with torch.no_grad():
        before = model(batch)
        model.window.forecast.weight.add_(100)
        torch.testing.assert_close(before, model(batch))


def test_cosine_schedule_has_fixed_endpoints():
    from model.config import TrainConfig
    from model.loop import epoch_lr

    cfg = TrainConfig(lr=0.002, epochs=10, cosine_decay=True)
    values = [epoch_lr(cfg, i) for i in range(1, 11)]
    assert values[0] == cfg.lr
    assert values[-1] == pytest.approx(cfg.lr / 10)
    assert all(a > b for a, b in zip(values, values[1:]))
    assert epoch_lr(TrainConfig(epochs=1, cosine_decay=True), 1) == TrainConfig().lr
    assert epoch_lr(TrainConfig(), 6) == TrainConfig().lr


@pytest.mark.parametrize("mode,hinge", [("plain", False), ("gated", False), ("gated", True)])
def test_residual_single_network_gradients(mode, hinge):
    plan = make_plan(n_periods=12)
    batch = make_batch(plan)
    model = build(plan, input_layer="projection", n_bins=0, activity="qualified",
                  hinge=hinge, residual=mode)
    logits = model(batch)
    assert logits.shape == (batch.batch_size,)
    torch.testing.assert_close(logits, model(batch._replace(label=None)))
    logits.sum().backward()
    assert not model.param_counts().get("(未分组)")
    for block in model.residual:
        assert block.up.weight.grad.abs().sum() > 0
        if mode == "gated":
            assert block.gate.weight.grad.abs().sum() > 0
        with torch.no_grad():
            block.down.weight.zero_()
            block.down.bias.zero_()
        x = torch.rand(5, 16)
        torch.testing.assert_close(block(x), x)
    if hinge:
        assert model.hinge.project.weight.grad.abs().sum() > 0


def test_hinge_missing_week_differs_from_observed_zero():
    from model.residual import HingeProjection

    layer = HingeProjection(1, 3)
    with torch.no_grad():
        layer.project.weight.copy_(torch.eye(3))
    x = torch.tensor([[[0.], [0.], [2.], [-2.]]])
    present = torch.tensor([[[0.], [1.], [1.], [1.]]])
    expected = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [3., 2., 1.], [0., 0., 0.]]])
    torch.testing.assert_close(layer(x, present), expected)
    with pytest.raises(ModelError, match="数值列"):
        HingeProjection(0, 3)


def test_residual_recipe_guards(tmp_path):
    import json
    from model.config import ConfigError, load_recipe

    path = tmp_path / "recipe.json"
    for options in ({"residual": "unknown"}, {"hinge": True}, {"hinge": "on"}):
        path.write_text(json.dumps({"model": options}))
        with pytest.raises(ConfigError):
            load_recipe(path)
    with pytest.raises(ModelError, match="投影"):
        build(make_plan(), hinge=True)


def test_daily_order_mask_gradient_and_schema(tmp_path):
    from model.config import ConfigError, load_recipe
    from model.errors import ModelError
    from model.intraweek import DailyEncoder

    x = torch.zeros(1, 12, 85)
    present = torch.ones(1, 12, 1)
    x[0, 0] = 100
    present[0, 0] = 0
    x[0, 1, 56] = 4
    x[0, 11, 76] = 20
    days = DailyEncoder.sequence(x, present)
    assert days[0, 7, 0] == 1 and days[0, 83, 2] == 2 and days.sum() == 3
    cfg = dict(activity="qualified", daily_encoder=True, input_layer="projection", n_bins=0)
    with pytest.raises(ModelError, match="十二周完整"):
        build(make_plan(n_periods=12, n_numeric=77), **cfg)
    plan = make_plan(n_periods=12, n_numeric=85)
    net = build(plan, **cfg)
    net(make_batch(plan)).sum().backward()
    assert net.daily.filters[0].weight.grad.abs().sum() > 0
    assert not net.param_counts().get("(未分组)")
    path = tmp_path / "bad.json"
    path.write_text('{"model":{"daily_encoder":"false"}}')
    with pytest.raises(ConfigError, match="日序列"):
        load_recipe(path)


def test_listen_masks_shared_gradient_and_ablations(tmp_path):
    from dataclasses import replace
    from model.config import ConfigError, load_recipe
    from model.errors import ModelError
    from panel_io.listens import CARDINALITIES, NUMERIC

    plan = make_plan(n_numeric=NUMERIC, n_enum=24, n_hist=0, n_periods=12)
    cfg = dict(input_layer="projection", activity="qualified", n_bins=0)
    with pytest.raises(ModelError, match="曲目"):
        build(plan, listen_mode="item", **cfg)
    plan = replace(plan, enum_n_values=CARDINALITIES)
    batch = make_batch(plan)
    changed = batch._replace(enum=torch.zeros_like(batch.enum))
    for mode in ("flat", "sequence", "item", "compact"):
        net = build(plan, listen_mode=mode, **cfg)
        logits = net(batch)
        if mode not in ("item", "compact"):
            torch.testing.assert_close(logits, net(changed))
            continue
        assert not torch.allclose(logits, net(changed))
        assert not net.param_counts().get("(未分组)")
        logits.sum().backward()
        assert net.listens.items.table.grad.abs().sum() > 0
        if mode == "compact":
            assert net.listens.items.table.shape[1] == 2
            assert net.listens.compact[1].weight.grad.abs().sum() > 0
        assert net.listens.signal.weight.grad.abs().sum() > 0
        empty = batch._replace(numeric=torch.zeros_like(batch.numeric))
        assert not net.listens(empty).any()
        assert not net.listens(batch)[0, 0].any()
    bad = tmp_path / "bad.json"
    bad.write_text('{"model":{"listen_mode":"item"}}')
    with pytest.raises(ConfigError, match="收听模式"):
        load_recipe(bad)


def test_hierarchy_gradient_empty_and_wrong_width():
    from model.errors import ModelError
    from panel_io.item_context import WIDTH, BASE

    options = dict(input_layer="projection", activity="qualified", n_bins=0, use_shortcut=False)
    for mode, width in (("behavior", BASE), ("context", WIDTH)):
        plan = make_plan(n_numeric=width, n_enum=0, n_hist=0, n_periods=12)
        batch = make_batch(plan)
        net = build(plan, hierarchy=mode, **options)
        net(batch).sum().backward()
        assert net.hierarchy.behavior.weight.grad.abs().sum() > 0
        assert not net.hierarchy(batch)[0, 0].any()
        assert not net.param_counts().get("(未分组)")
        if mode == "context":
            assert net.hierarchy.context.weight.grad.abs().sum() > 0
        with pytest.raises(ModelError, match="分层编码器"):
            build(plan, hierarchy="context" if mode == "behavior" else "behavior", **options)


def test_session_order_does_not_bypass_ablation(tmp_path):
    from model.config import ConfigError, load_recipe
    from model.errors import ModelError
    from panel_io.session import WIDTH, SUMMARY, BASELINE, INTEREST

    plan = make_plan(n_numeric=WIDTH,n_enum=0,n_hist=0,n_periods=12)
    batch = make_batch(plan)
    cfg = dict(input_layer="projection",activity="qualified",n_bins=0,use_shortcut=False,hinge=True)
    with pytest.raises(ModelError,match="会话模式"):
        build(make_plan(n_periods=12),behavior="ordered",**cfg)
    altered = batch.numeric.clone()
    altered[:,:,SUMMARY:] = altered[:,:,SUMMARY:].reshape(5,12,3,8,5).flip(3).flatten(2)
    for mode in ("interest","quality","bag","ordered"):
        net=build(plan,behavior=mode,**cfg)
        x=altered.clone()
        if mode=="interest":
            x[:,:,BASELINE+INTEREST:SUMMARY] = 42
        logits=net(batch)
        changed=net(batch._replace(numeric=x))
        if mode=="ordered":
            assert not torch.allclose(logits,changed)
        else:
            torch.testing.assert_close(logits,changed,rtol=1e-5,atol=1e-6)
        logits.sum().backward()
        assert net.behavior.trend[0].weight.grad.abs().sum() > 0
        assert not net.param_counts().get("(未分组)")
        if mode in ("bag","ordered"):
            assert net.behavior.kernel.weight.grad.abs().sum() > 0
            assert not net.behavior.encode_events(torch.zeros_like(x),batch.present).any()
    path=tmp_path/"bad.json"
    path.write_text('{"model":{"behavior":"ordered"}}')
    with pytest.raises(ConfigError,match="会话模式"):
        load_recipe(path)


@pytest.mark.parametrize(("periods", "kernel"), [(1, 1), (2, 5), (12, 3), (7, 7)])
def test_matrix_temporal_conv_matches_weights_and_gradients(monkeypatch, periods, kernel):
    """03 §3：同一套权重覆盖两侧补零、非连续输入和核宽超过序列长的情形。"""
    from model import column_ops
    from model.encoder import ColumnTemporalEncoder

    torch.manual_seed(17)
    layer = ColumnTemporalEncoder(d_col=3, kernel=kernel, n_layers=1).double()
    dw, pw = layer.depthwise[0], layer.pointwise[0]
    x = torch.randn(3, periods, 4, 6, dtype=torch.float64)[..., ::2].requires_grad_()
    grad = torch.randn_like(x)

    def run():
        y = column_ops.temporal_conv(x, dw, pw)
        return (y, *torch.autograd.grad(y, (x, *dw.parameters(), *pw.parameters()), grad))

    expected = run()
    monkeypatch.setattr(column_ops, "_use_matrix", lambda _: True)

    def forbid(*args):
        pytest.fail("03 §3：展开路径不能重新调用卷积内核")

    monkeypatch.setattr(torch.nn.Conv1d, "forward", forbid)
    for a, b in zip(expected, run(), strict=True):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)


def test_matrix_groups_preserve_repeats_and_empty_slots(monkeypatch):
    """重复分组的梯度要累加，空组占位不能让后面的编号前移。"""
    from model import column_ops

    monkeypatch.setattr(column_ops, "_use_matrix", lambda _: True)
    ids = torch.tensor([3, 0, 3, 3, 0])
    table = torch.arange(8, dtype=torch.float64).reshape(4, 2).requires_grad_()
    tokens = torch.arange(120, dtype=torch.float64).reshape(2, 3, 5, 4).requires_grad_()
    ref = tokens.new_zeros(2, 3, 4, 4).index_add(2, ids, tokens)

    def forbid(*args):
        pytest.fail("03 §3：矩阵路径不得回到重复下标的累加")

    monkeypatch.setattr(torch.Tensor, "index_select", forbid)
    monkeypatch.setattr(torch.Tensor, "index_add", forbid)
    entries = column_ops.group_lookup(table, ids)
    torch.testing.assert_close(entries, table[ids])
    entries.sum().backward()
    torch.testing.assert_close(table.grad, table.new_tensor([[2, 2], [0, 0], [0, 0], [3, 3]]))
    result = column_ops.group_sum(tokens, ids, 4)
    torch.testing.assert_close(result, ref)
    assert result[:, :, 1:3].count_nonzero().item() == 0
    result.square().sum().backward()
    torch.testing.assert_close(tokens.grad, 2 * ref.detach()[:, :, ids])


@pytest.mark.parametrize(("chunks", "recompute"), [(1, False), (3, False), (4, True)])
def test_matrix_path_preserves_chunked_net(monkeypatch, chunks, recompute):
    """03 §3、方案风险 2：强制在 CPU 走昇腾分支，检查整网至输出和反向的等价性。"""
    from model import column_ops

    plan = make_plan(n_numeric=7, n_enum=2, n_hist=1)
    data = make_batch(plan, seed=41)
    model = build(plan, batches=[data], column_chunks=chunks, recompute_chunks=recompute)

    def run():
        model.zero_grad()
        y = model(data)
        y.square().sum().backward()
        return {"输出": y.detach(), **{
            k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None
        }}

    ref = run()
    monkeypatch.setattr(column_ops, "_use_matrix", lambda _: True)
    got = run()
    assert ref.keys() == got.keys()
    for name in ref:
        torch.testing.assert_close(got[name], ref[name], rtol=1e-5, atol=1e-5)
