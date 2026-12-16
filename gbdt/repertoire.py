"""M8 早期三窗的同输入树基线。固定训练轮数，评估进程另读 A02。"""

import hashlib
import tempfile
import time
from pathlib import Path

import numpy as np

from gbdt.repertoire_stats import N_STATS, summarize
from gbdt.yambda import TASK, fit
from ledger.usage import UsageLedger
from model.repertoire_layout import check_repertoire, check_windows
from panel_io.meta import meta_fingerprint
from panel_io.taste import WIDTH as TASTE_WIDTH
from panel_io.hashing import SALTS
from panel_io.reader import UserFilter
from panel_io.repertoire import INTERVAL_WIDTH, TASKS, TRAIN_ENDS, WIDTH
from panel_io.tables import canonical_user_digest
from panel_io.views import verify_view

ROUNDS = (150, 300, 900)
SEEDS = (17, 29, 43)
THREADS = 12
SPLIT = dict(purpose="val_split", fraction=0.25, salt=SALTS["val_split"])
TREE_FILE = "trees.txt"
# 每周一列出席标志，末尾附原基线的四项固定汇总，见 gbdt.yambda。
def feature_width(width, augmented=False):
    if width not in (WIDTH, INTERVAL_WIDTH, TASTE_WIDTH) or type(augmented) is not bool:
        raise ValueError("01 §3：树只接收已登记的复听或播放时距布局")
    return 12 * (width + 1) + 4 + (N_STATS if augmented else 0)


FEATURES = feature_width(WIDTH)
LAYOUTS = tuple(feature_width(w, a) for w in (WIDTH, INTERVAL_WIDTH, TASTE_WIDTH) for a in (False, True))


def check_layout(meta):
    # 宽度只选择候选布局，再逐列检查分组、变换、周期和数据来源。
    mode = "fine" if len(meta.columns) in (INTERVAL_WIDTH, TASTE_WIDTH) else "off"
    taste = "quality" if len(meta.columns) == TASTE_WIDTH else "off"
    check_repertoire(meta, "observed", mode, taste)


def flatten(batch, *, augmented=False):
    """不读取标签，不丢掉面板末尾的复听列。顺序为用户、周期、出席及数值列。"""
    n = batch.n_real
    if (
        batch.label is not None or batch.numeric.ndim != 3 or batch.numeric.shape[1] != 12
        or batch.present.shape != (len(batch.numeric), 12, 1)
        or not np.all(batch.pad_mask[:n] == 1) or not np.all(batch.pad_mask[n:] == 0)
    ):
        raise ValueError("01 §3、§8：树的展平入口只接收去掉标签的完整复听批次")
    expected = feature_width(batch.numeric.shape[2], augmented)
    z = np.concatenate([batch.present[:n], batch.numeric[:n]], axis=2)
    q = np.expm1(z[:, :, 3])
    h = q[:, -4:].sum(1)
    simple = np.column_stack([h, q[:, -1], (h + 1) / (q[:, -8:-4].sum(1) + 1), (q == 0).sum(1)])
    x = np.column_stack([z.reshape(n, -1), simple]).astype(np.float32)
    if augmented:
        x = np.column_stack((x, summarize(batch.numeric[:n, :, :WIDTH], batch.present[:n])))
    if x.shape != (n, expected) or not np.isfinite(x).all():
        raise ValueError("01 §6：复听矩阵列数或数值异常")
    return x


def open_split(ledger, meta, seed, *, development):
    return ledger.open_labels(
        meta, task=TASK, use="finetune", split="train", seed=seed,
        user_filter=UserFilter(fraction=SPLIT["fraction"], purpose=SPLIT["purpose"], complement=not development),
        batch_size=512 if development else 4096,
    )


def training_views(train, ledger):
    """逐窗验证日期、角色和列定义。与网络核对同一份回执，而非仅核对列数。"""
    if {p.name for p in train.iterdir()} != set(TRAIN_ENDS):
        raise ValueError("01 §9：训练根目录只允许 A01、R13、R15")
    metas, views = [], {}
    for anchor in TRAIN_ENDS:
        path = train / anchor
        meta = ledger.register(path)
        check_layout(meta)
        if (
            meta.anchor != anchor or tuple(meta.tasks) != TASKS
            or not verify_view(path, meta.panel_id, "train")
            or (metas and (metas[0].dataset != meta.dataset or metas[0].columns != meta.columns
                               or metas[0].fitted != meta.fitted))
        ):
            raise ValueError("01 §3、§8、§9：早期训练视图的日期、角色、数据规模或列定义不符")
        with (path / "receipt.json").open("rb") as stream:
            views[meta.panel_id] = hashlib.file_digest(stream, "sha256").hexdigest()
        metas.append(meta)
    check_windows(metas)
    return metas, views


def fill(rows, labels, readers, *, augmented=False):
    anchors, seen, cursor = [], set(), 0
    for meta, reader in readers:
        users = []
        for batch in reader:
            n = batch.n_real
            if not n or batch.label.shape != (len(batch.pad_mask),) or not np.isin(batch.label[:n], (0, 1)).all():
                raise ValueError("01 §8：训练批次为空或主任务标签非二值")
            users.extend(batch.user_id[:n])
            rows[cursor:cursor + n] = flatten(batch._replace(label=None), augmented=augmented)
            labels[cursor:cursor + n] = batch.label[:n]
            cursor += n
        if not users or users != sorted(users) or len(users) != len(set(users)) or set(users) != reader.selected_users:
            raise ValueError("01 §8、03 §3：训练用户顺序、覆盖或唯一性不符")
        seen.update(users)
        anchors.append(dict(panel=meta.panel_id, n_train=len(users), sha256=canonical_user_digest(users),
                            cutoff=meta.tasks[TASK].available_at, order_fingerprint=reader.order_fingerprint()))
    if cursor != len(rows) or np.unique(labels).size != 2:
        raise ValueError("01 §8：训练行数不符或缺少一类标签")
    return anchors, len(seen)


def run(train, out, seed, *, augmented=False):
    import lightgbm as lgb

    if seed not in SEEDS or out.resolve().is_relative_to(train.resolve()):
        raise ValueError("03 §1、§3：须使用约定种子，输出与训练目录分开")
    started = time.monotonic()
    ledger = UsageLedger()
    metas, views = training_views(train, ledger)
    size = feature_width(len(metas[0].columns), augmented)
    readers = [(m, open_split(ledger, m, seed, development=False)) for m in metas]
    count = sum(r.n_users for _, r in readers)
    if not count:
        raise ValueError("01 §8：三窗无训练样本")
    out.mkdir(parents=True, exist_ok=False)
    # 数据量由实际入选人数决定。写入分片时只驻留一个批次，临时文件随作用域回收。
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        rows = np.memmap(Path(tmp) / "rows", mode="w+", dtype=np.float32, shape=(count, size))
        labels = np.empty(count, dtype=np.int64)
        anchors, people = fill(rows, labels, readers, augmented=augmented)
        model = fit(rows, labels, seed, 31, ROUNDS[-1], threads=THREADS)
        if model.num_feature() != size or model.current_iteration() != ROUNDS[-1]:
            raise ValueError("03 §1：树模型列宽或实际训练轮数不符，不能把短模型当作完整前缀")
        model.save_model(str(out / TREE_FILE))
        del rows
    return dict(
        task=TASK, seed=seed, device="cpu", params=model.params, rounds=ROUNDS, version=lgb.__version__,
        train_rows=count, train_users=people, views=views, val_split=SPLIT, features=size, augmented=augmented,
        anchors=anchors, data_usage=ledger.to_json(), meta_fingerprint=meta_fingerprint(metas[0]),
        adapter_fitted=[dict(name=a.name, max_period=a.max_period, sha256=a.sha256) for a in metas[0].fitted],
        seconds=time.monotonic() - started,
    )


def predict_prefixes(features, model, out, width=FEATURES):
    """单独加载 LightGBM。矩阵由评估进程在临时目录中按同批用户顺序写入。"""
    import lightgbm as lgb

    tree = lgb.Booster(model_file=str(model))
    if width not in LAYOUTS or tree.num_feature() != width or tree.current_iteration() != ROUNDS[-1]:
        raise ValueError("03 §1：树文件的列数或轮数与报告不符")
    rows = np.memmap(features, mode="r", dtype=np.float32).reshape(-1, width)
    scores = np.empty((len(ROUNDS), len(rows)), dtype=np.float64)
    for i, n in enumerate(ROUNDS):
        for start in range(0, len(rows), 4096):
            group = slice(start, start + 4096)
            scores[i, group] = tree.predict(rows[group], num_iteration=n, num_threads=4)
    with out.open("xb") as fp:
        np.save(fp, scores, allow_pickle=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    for key in ("features", "model", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--width", type=int, choices=LAYOUTS, default=FEATURES)
    predict_prefixes(**vars(parser.parse_args()))
