"""04 §3 独立树对照。只从 train / predict 分派，一次训练只跑一个预先给定的配置。

训练侧选择规则属于轮次计划。这里不接受判定面板、预训练、树网混合或借用已有权重。
特征与标签分别经账本，按分片对齐后写到 --out 内临时矩阵，分箱也只用训练人群。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import platform
import tempfile
import time

import numpy as np

from evaluator.metrics import weighted_ap, weighted_auc
from gbdt.activity import qualified_summary
from model.columns import check_activity
from model.config import CONFIG_FILE, TRAIN_REPORT_FILE, WEIGHTS_FILE, ConfigError, recipe_sha256
from model.errors import ModelError
from panel_io.hashing import SALTS
from panel_io.meta import meta_fingerprint
from panel_io.tables import canonical_user_digest


@dataclass(frozen=True)
class Control:
    """03 §1、04 §3：完整配方显式登记，避免把未知字段或早停误当成有效设置。"""

    estimator: str
    features: str
    joint: bool
    leaves: int
    rounds: int
    min_data_in_leaf: int
    threads: int
    batch_size: int
    val_fraction: float

    @classmethod
    def parse(cls, payload):
        if not isinstance(payload, dict) or set(payload) != set(cls.__dataclass_fields__):
            raise ConfigError("03 §1、04 §3：独立树配方缺项或包含未登记参数")
        item = cls(**payload)
        if item.estimator != "lightgbm" or item.features not in (
                "history", "statistics", "qualified", "qualified_statistics"):
            raise ConfigError("04 §3：仅支持独立 LightGBM 对照和已登记的历史特征族")
        if type(item.joint) is not bool or type(item.val_fraction) is not float or not 0 < item.val_fraction < 1:
            raise ConfigError("01 §8、04 §3：联合开关须为布尔值，留出比例须在 (0,1) 内")
        for name, low, high in (("leaves", 2, 131072), ("rounds", 1, 10000),
                                ("min_data_in_leaf", 1, 2**31 - 1), ("threads", 1, 256),
                                ("batch_size", 1, 65536)):
            value = getattr(item, name)
            if type(value) is not int or not low <= value <= high:
                raise ConfigError(f"04 §3：树对照 {name} 须为 [{low},{high}] 内的整数")
        return item

    def check_request(self, args, panels):
        if (args.init is not None or args.pretrain_panel or args.device_cache_mib or args.devices != 1
                or args.require_npu or args.unsafe_read or not 0 <= args.seed <= 2**31 - 1):
            raise ConfigError("03 §1、04 §3：树对照只接受独立 CPU 拟合和非负 32 位有符号种子")
        # 启动器按整份挂载记账。多任务标签必须在准备端按授权投影，不能事后填补未读用途。
        for meta, path in panels:
            if set(meta.tasks) != {args.task} or not (path / "receipt.json").is_file():
                raise ConfigError("01 §8、03 §1.1：树对照要求只含主任务的独立训练视图")
            self.check_layout(meta, args.task)

    def check_layout(self, meta, task):
        if self.features in ("qualified", "qualified_statistics"):
            # 与单网共用语义检查。列数相同不能证明第三列就是合格次数。
            try:
                check_activity(meta, task, "qualified")
            except ModelError as exc:
                raise ConfigError(str(exc)) from exc

    def parameters(self, seed):
        return dict(objective="binary", metric="binary_logloss", learning_rate=0.05,
                    seed=seed, num_leaves=self.leaves, min_data_in_leaf=self.min_data_in_leaf,
                    feature_fraction=0.8, bagging_fraction=0.9, bagging_freq=1,
                    deterministic=True, force_col_wise=True, device_type="cpu",
                    num_threads=self.threads, verbosity=-1)


def _matrix(batch, family):
    """01 §6：保留所有时间位置、在场标记、历史标签可见性和静态列，不把用户标识作特征。"""
    n = batch.n_real
    parts, categorical = [], []
    width = 0
    for block, category in ((batch.numeric, False), (batch.present, False),
                            (batch.hist_value, False), (batch.hist_known, False),
                            (batch.static_num, False), (batch.enum, True), (batch.static_enum, True)):
        values = block[:n].reshape(n, -1)
        if category:
            if (values < 0).any() or (values > 2**24).any():
                raise ConfigError("01 §6：枚举值不能无损转换为树输入")
            categorical.extend(range(width, width + values.shape[1]))
        parts.append(values.astype(np.float32, copy=False))
        width += values.shape[1]
    if family in ("statistics", "qualified_statistics"):
        # 近期与全窗都按有记录的期数取均值。无记录时保留零及计数，区别于真实零值。
        present = batch.present[:n]
        values = batch.numeric[:n] * present
        counts = present.sum(axis=1)
        short = present[:, -4:].sum(axis=1)
        mean = values.sum(axis=1) / np.maximum(counts, 1)
        recent = values[:, -4:].sum(axis=1) / np.maximum(short, 1)
        variance = (np.square(values - mean[:, None]) * present).sum(axis=1) / np.maximum(counts, 1)
        parts.extend((counts, short, mean, recent, recent - mean, np.sqrt(variance)))
    if family in ("qualified", "qualified_statistics"):
        if batch.numeric.shape[1] != 12 or batch.numeric.shape[2] < 3:
            raise ConfigError("01 §3：合格行为统计需要十二周、至少三个数值通道")
        logs = batch.numeric[:n, :, 2] * batch.present[:n, :, 0]
        if (logs < 0).any():
            raise ConfigError("01 §3：合格次数的对数不能为负")
        parts.append(qualified_summary(logs).astype(np.float32, copy=False))
    x = np.concatenate(parts, axis=1)
    if not np.isfinite(x).all():
        raise ConfigError("01 §6：树特征出现非有限数值")
    return x, categorical


def _collect(path, control, readers, features=None):
    total = sum(r.n_users for r in readers)
    if not total:
        raise ConfigError("01 §8、02 §7：树对照的训练行和留出行都不能为空")
    x, categories, offset = None, None, 0
    y = np.empty(total, dtype=np.float32)
    for i, labels in enumerate(readers):
        # 拟合分箱时从特征读取器取值，标签读取器只给监督信号。留出集不参与分箱。
        pairs = (zip(labels, features[i], strict=True) if features is not None
                 else ((batch, batch) for batch in labels))
        for batch, source in pairs:
            n = batch.n_real
            if source.n_real != n or not np.array_equal(batch.user_id[:n], source.user_id[:n]):
                raise ConfigError("01 §8：拟合分箱的特征和主任务标签用户错位")
            block, indices = _matrix(source, control.features)
            if x is None:
                x = np.memmap(path, dtype=np.float32, mode="w+", shape=(total, block.shape[1]))
                categories = indices
            if block.shape[1] != x.shape[1] or categories != indices or offset + n > total:
                raise ConfigError("01 §6：树对照的列布局或用户数发生变化")
            x[offset:offset+n] = block
            y[offset:offset+n] = batch.label[:n].reshape(n)
            offset += n
    if offset != total or not np.array_equal(np.unique(y), [0, 1]):
        raise ConfigError("01 §8、02 §7：树对照需要完整且正负例均存在的训练与留出行")
    return x, y, categories


def _fit(scratch, control, params, readers, features, val):
    import lightgbm as lgb

    x, y, categories = _collect(scratch / "fit", control, readers, features)
    z, truth, held_categories = _collect(scratch / "val", control, [val])
    if x.shape[1] != z.shape[1] or categories != held_categories:
        raise ConfigError("01 §6：训练与留出特征布局不一致")
    train = lgb.Dataset(x, label=y, categorical_feature=categories)
    valid = train.create_valid(z, label=truth)
    history = {}
    model = lgb.train(params, train, num_boost_round=control.rounds, valid_sets=[train, valid],
                      valid_names=["train", "val"], callbacks=[lgb.record_evaluation(history)])
    rows = [dict(epoch=i+1, train_loss=loss, val_loss=held)
            for i, (loss, held) in enumerate(zip(history["train"]["binary_logloss"],
                                                history["val"]["binary_logloss"], strict=True))]
    if len(rows) != control.rounds:
        raise ConfigError("03 §1：树对照训练轮数不完整")
    scores = model.predict(z, num_threads=control.threads)
    metrics = dict(val_auc=float(weighted_auc(truth, scores)), val_ap=float(weighted_ap(truth, scores)),
                   val_loss=rows[-1]["val_loss"], n_val=len(truth), n_train=len(y))
    return model, rows, metrics


def _layout(meta, task):
    spec = meta.tasks[task]
    return dict(dataset=meta.dataset, meta_fingerprint=meta_fingerprint(meta),
                label_offsets=[spec.label_start - meta.feature_end, spec.label_end - meta.feature_end],
                adapter_fitted=[dict(name=f.name, max_period=f.max_period, sha256=f.sha256) for f in meta.fitted])


def train_control(args, control, readers, features, val, ledger, anchors, population, validated, *, contract, started):
    import lightgbm as lgb
    from safetensors.numpy import save_file

    params = control.parameters(args.seed)
    with tempfile.TemporaryDirectory(dir=args.out) as scratch:
        model, rows, metrics = _fit(Path(scratch), control, params, readers, features, val)
    # 03 §1：仅保存本机库的文本模型字节，不序列化 Python 对象。封存前绑定版本和特征布局。
    raw = model.model_to_string().encode("utf-8")
    save_file({"booster_utf8": np.frombuffer(raw, dtype=np.uint8)}, args.out / WEIGHTS_FILE)
    meta = readers[-1].meta
    details = dict(estimator=control.estimator, task=args.task, seed=args.seed, panel=meta.panel_id,
                   contract_target=contract, panel_contract_versions={r.meta.panel_id: r.meta.contract_version
                                                                    for r in readers},
                   recipe=asdict(control), recipe_sha256=recipe_sha256(asdict(control)), params=params,
                   lightgbm=lgb.__version__, n_features=model.num_feature(), n_trees=model.num_trees(),
                   weight_sha256=hashlib.sha256(raw).hexdigest(), **_layout(meta, args.task))
    n_leaves = sum(t["num_leaves"] for t in model.dump_model()["tree_info"])
    report = dict(**details, panels=[r.meta.panel_id for r in readers], anchors=anchors,
                  train_users=population["users"], training_population=population,
                  validated=validated, pretrain_panels=[], device="cpu", devices=0,
                  val_split=dict(fraction=control.val_fraction, purpose="val_split", salt=SALTS["val_split"],
                                 n_train=population["rows"], n_val=val.n_users,
                                 sha256=canonical_user_digest(val.selected_users)),
                  epochs=rows, metrics=metrics, early_stopping={"enabled": False},
                  model=dict(n_params=n_leaves, parameter_unit="叶值", config_file=CONFIG_FILE,
                             meta_fingerprint=details["meta_fingerprint"]),
                  environment=dict(python=platform.python_version(), numpy=np.__version__, lightgbm=lgb.__version__),
                  memory={"peak_bytes": None}, timing={"total_seconds": time.perf_counter()-started},
                  order_fingerprint=dict(train=[r.order_fingerprint() for r in readers], val=val.order_fingerprint()),
                  ledger=ledger.stamp(), data_usage=ledger.to_json())
    for filename, obj in ((CONFIG_FILE, details), (TRAIN_REPORT_FILE, report)):
        (args.out / filename).write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                                         encoding="utf-8")
    if not args.quiet:
        print(f"04 §3：独立树拟合完成，{model.num_trees()} 棵树，产物在 {args.out}")
    return 0


def predict_control(args, config, ledger, meta, prepared, cutoff):
    import lightgbm as lgb
    from safetensors.numpy import load_file

    if args.require_npu or not prepared or set(meta.tasks) != {args.task} or args.batch_size < 1:
        raise ConfigError("01 §8、03 §1：独立树要求单任务无标签视图、CPU 和正批大小")
    if cutoff is None or cutoff > meta.feature_end:
        raise ConfigError("01 §9：缺少训练截止期或训练信息晚于预测时点")
    control = Control.parse(config.get("recipe"))
    control.check_layout(meta, args.task)
    if (config.get("estimator") != control.estimator or config.get("lightgbm") != lgb.__version__
            or config.get("recipe_sha256") != recipe_sha256(asdict(control))
            or any(config.get(k) != v for k, v in _layout(meta, args.task).items())):
        raise ConfigError("03 §5.1：树模型版本、特征、配方或任务窗口不匹配")
    tensors = load_file(args.model / WEIGHTS_FILE)
    raw = tensors.get("booster_utf8")
    if (len(tensors) != 1 or raw is None or raw.dtype != np.uint8 or raw.ndim != 1
            or hashlib.sha256(raw).hexdigest() != config.get("weight_sha256")):
        raise ConfigError("03 §5.1：树权重格式或内容摘要不一致")
    model = lgb.Booster(model_str=raw.tobytes().decode("utf-8"))
    reader = ledger.open_features(meta, "inference", batch_size=args.batch_size, seed=0)
    scores = {}
    for batch in reader:
        x, _ = _matrix(batch, control.features)
        if x.shape[1] != config.get("n_features") or x.shape[1] != model.num_feature():
            raise ConfigError("03 §5.1：树特征列数与训练时不符")
        values = model.predict(x, num_threads=control.threads)
        if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
            raise ConfigError("02 §1：独立树没有输出有限的概率")
        scores.update(zip(batch.user_id[:batch.n_real], values, strict=True))
    if len(scores) != reader.n_users:
        raise ConfigError("01 §8：推理视图存在重复或遗漏用户")
    return scores
