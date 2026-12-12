"""读取器与确定性哈希。

重点不是"能读出来"，是三条容易写错、写错了又看不出来的事：

- `present` 必须进批（审视（三））；
- 历史标签的"未知"和"负例"必须分开（`hist_known` 和 `hist_value` 两个数组）；
- 低资源阶梯的哈希必须和验证集切分的哈希分开（审视（三）的另一半）。
"""

from __future__ import annotations

import numpy as np
import pytest

from panel_io.hashing import SALTS, bucket, keep_fraction
from panel_io.reader import PanelReader, UserFilter
from panel_io.synth import SynthConfig, make_panel


@pytest.fixture
def panel():
    return make_panel(SynthConfig(n_users=40, seed=5))


def _reader(panel, **kw) -> PanelReader:
    return PanelReader(None, panel.meta(), source=panel.source(), **kw)


def test_batch_shapes(panel) -> None:
    meta = panel.meta()
    reader = _reader(panel, batch_size=8)
    batches = list(reader)
    assert len(batches) == len(reader)
    b = batches[0]
    P = meta.n_periods
    assert b.numeric.shape == (8, P, len(meta.columns_of("numeric")))
    assert b.enum.shape == (8, P, len(meta.columns_of("enum")))
    assert b.hist_value.shape == b.hist_known.shape == (8, P, len(meta.columns_of("hist_label")))
    assert b.present.shape == (8, P, 1)
    assert b.enum.dtype == np.int64
    assert b.numeric.dtype == np.float32
    assert sum(x.n_real for x in batches) == reader.n_users


def test_present_is_in_the_batch(panel) -> None:
    """present = 0 的行上数值列是 0、枚举列是保留编码，不喂 present 模型就分不清。"""
    b = next(iter(_reader(panel, batch_size=40)))
    assert set(np.unique(b.present)) <= {0.0, 1.0}
    assert (b.present == 0).any(), "合成面板里应当有缺席的周期"
    absent = b.present[:, :, 0] == 0
    assert np.allclose(b.numeric[absent], 0.0)
    reserved = panel.meta().columns_of("enum")[0].n_values
    assert (b.enum[absent][:, 0] == reserved).all()


def test_unknown_history_label_is_not_a_negative(panel) -> None:
    """01 §6：标签未知是空值，不是 0。两者混掉就抹掉了新模型多出来的那个信号。"""
    b = next(iter(_reader(panel, batch_size=40)))
    assert (b.hist_known == 0).any(), "合成面板里应当有未知的历史标签"
    assert np.allclose(b.hist_value[b.hist_known == 0], 0.0)
    known = b.hist_known == 1
    assert set(np.unique(b.hist_value[known])) <= {0.0, 1.0}


def test_history_label_is_masked_by_availability(panel) -> None:
    """g + reveal_lag > feature_end 的位置一律未知（01 §6）。"""
    meta = panel.meta()
    col = meta.columns_of("hist_label")[0]
    lag = col.reveal_lag or 0
    b = next(iter(_reader(panel, batch_size=40)))
    g = meta.feature_start + np.arange(meta.n_periods)
    masked = (g + lag) > meta.feature_end
    assert masked.any(), "这个配置下应当有被遮掉的周期"
    assert np.allclose(b.hist_known[:, masked, 0], 0.0)


def test_labels_and_split(panel) -> None:
    reader = _reader(panel, task="churn", split="train", batch_size=16)
    b = next(iter(reader))
    assert b.label is not None
    real = b.pad_mask == 1
    assert set(np.unique(b.label[real])) <= {0.0, 1.0}
    labels = panel.labels
    assert labels is not None
    train_users = set(labels.loc[labels["split"] == "train", "user_id"].astype(str))
    assert set(u for u in b.user_id if u) <= train_users


def test_pad_last_keeps_the_shape_fixed(panel) -> None:
    """NPU 上变长批会反复触发重新编译，所以最后一批补齐，补位行用 pad_mask 标出来。"""
    reader = _reader(panel, batch_size=16, pad_last=True)
    last = list(reader)[-1]
    assert last.batch_size == 16
    assert last.n_real == reader.n_users % 16 or last.n_real == 16
    assert (last.user_id[last.pad_mask == 0] == "").all()

    ragged = list(_reader(panel, batch_size=16, pad_last=False))[-1]
    assert ragged.batch_size == ragged.n_real


def test_order_fingerprint_follows_the_seed(panel) -> None:
    """03 §3：读取顺序由种子决定并写入报告。"""
    a = _reader(panel, batch_size=8, seed=0, shuffle=True)
    b = _reader(panel, batch_size=8, seed=0, shuffle=True)
    c = _reader(panel, batch_size=8, seed=1, shuffle=True)
    assert a.order_fingerprint() == b.order_fingerprint()
    assert a.order_fingerprint() != c.order_fingerprint()
    assert _reader(panel, batch_size=8, shuffle=False).order_fingerprint() != a.order_fingerprint()


def test_user_filter_is_nested(panel) -> None:
    """1% ⊂ 10% ⊂ 100%：阶梯之间的差异不该混进"换了一批人"的影响。"""
    users = [u for u in panel.features["user_id"].unique()]
    one = {u for u in users if keep_fraction(u, 0.01, "ladder")}
    ten = {u for u in users if keep_fraction(u, 0.10, "ladder")}
    assert one <= ten <= set(users)


def test_ladder_and_val_split_use_different_hashes() -> None:
    """三套哈希共用一个函数会出事（审视（三））：10% 的那批人正好就是验证集。"""
    assert SALTS["ladder"] != SALTS["val_split"] != SALTS["eval_group"]
    users = [f"u{i:05d}" for i in range(2000)]
    ladder = {u for u in users if keep_fraction(u, 0.1, "ladder")}
    val = {u for u in users if keep_fraction(u, 0.1, "val_split")}
    overlap = len(ladder & val) / max(len(ladder), 1)
    assert 0.0 < overlap < 0.35, f"两套划分几乎重合（{overlap:.2f}），说明盐没起作用"


def test_hashing_rejects_unknown_purpose() -> None:
    with pytest.raises(ValueError):
        bucket("u0", "whatever")  # type: ignore[arg-type]


def test_reader_rejects_unknown_task(panel) -> None:
    with pytest.raises(KeyError):
        _reader(panel, task="not_a_task")


def test_column_chunks_cover_every_column(panel) -> None:
    """宽表要按列轴分块（M4 验收）。两层各算一遍迟早会算出两种切法，所以定义只有一份。"""
    reader = _reader(panel, batch_size=8, column_chunks=2)
    n = len(panel.meta().columns_of("numeric"))
    slices = reader.column_chunk_slices()
    covered = [i for s in slices for i in range(s.start, s.stop)]
    assert covered == list(range(n))
    assert len(_reader(panel, batch_size=8).column_chunk_slices()) == 1


def test_user_filter_dataclass(panel) -> None:
    reader = _reader(panel, batch_size=8, user_filter=UserFilter(fraction=0.5))
    assert 0 < reader.n_users < len(panel.features["user_id"].unique())


# --------------------------------------------------- 验证集切分的补集（M3）


def test_user_filter_complement_partitions_the_users(panel) -> None:
    """01 §8 规则 2 允许在 `train` 里哈希切验证集。两半要不重不漏。

    M3 的 `train.py` 就用这一对读取器切训练集和验证集。补集写错（比如把阈值写成
    `<=`）会让一小批用户同时进两边，而指标上几乎看不出来——验证集里混进训练过的人，
    验证 AUC 只是略微偏高。
    """
    val = UserFilter(fraction=0.3, purpose="val_split")
    train = UserFilter(fraction=0.3, purpose="val_split", complement=True)
    users = [str(u) for u in panel.features["user_id"].unique()]
    in_val = {u for u in users if val.keep(u)}
    in_train = {u for u in users if train.keep(u)}
    assert not (in_val & in_train), "没有人同时在两边"
    assert in_val | in_train == set(users), "没有人掉在外面"
    assert 0 < len(in_val) < len(users), f"40 个用户 30% 应该切出一批人，得到 {len(in_val)}"


def test_complement_still_uses_its_own_salt(panel) -> None:
    """补集也不和低资源阶梯共用哈希（审视（三））。"""
    users = [str(u) for u in panel.features["user_id"].unique()]
    ladder = {u for u in users if UserFilter(fraction=0.3, purpose="ladder").keep(u)}
    val = {u for u in users if UserFilter(fraction=0.3, purpose="val_split").keep(u)}
    assert ladder != val


def test_complement_of_everything_is_empty(panel) -> None:
    everyone = UserFilter(fraction=1.0, purpose="val_split", complement=True)
    assert not any(everyone.keep(str(u)) for u in panel.features["user_id"].unique())
