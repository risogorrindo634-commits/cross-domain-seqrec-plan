"""`panel_io validate`：按契约 01 §10 逐条检查一个锚点目录。

两条原则，都来自契约：

- **不做修补**（03 §5：遇到不符合 01 的输入直接报错，并说明是哪一条）。这里只报告，
  命令行层负责非零退出。
- **每条违规都带契约节号**，这样报错文本本身就是查契约的索引。

`RULES` 是规则登记表，`tests/test_validate.py` 遍历它，要求每条规则都至少有一个故意
造坏的面板被抓住。§10 里有一条例外：`hist_label` 的取值不得由 `present` 推出——契约
自己写明"校验器只检查格式，三个样例的验收由适配器的测试负责"，所以这一条登记为
`checked_by="adapter"`，测试要求校验器**不**对它报警，而不是要求它报警。

口径上有一处是解读，写在这里以免日后当成 bug：§10 的"类型正确"按**类别**查
（数值列是浮点、枚举列是浮点或整数、ID 是字符串），不查具体位宽。01 §6 的表给的是
`float32` / `int16` / `int8`，那是适配器该写出的类型；校验器要是把 `float64` 判成违规，
内网适配器换个写法就过不了，而这件事与数据对不对无关。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import pandas as pd

from panel_io.bridge import requires_vk_canary, uses_feature_parts
from panel_io.meta import PanelMeta
from panel_io.tables import PanelSource, ParquetSource, open_panel

#: 报错时每条规则最多列几个例子，免得坏面板刷屏。
MAX_EXAMPLES = 5

BASE_COLUMNS = ("user_id", "period", "present")


@dataclass
class Violation:
    """一条违规。`rule` 带契约节号，`detail` 说具体错在哪。"""

    rule: str
    detail: str
    rule_id: str = ""

    def __str__(self) -> str:
        return f"{self.rule} | {self.detail}"


@dataclass
class _Ctx:
    meta: PanelMeta
    source: PanelSource
    features: pd.DataFrame
    static: pd.DataFrame | None
    labels: pd.DataFrame | None


@dataclass(frozen=True)
class Rule:
    rule_id: str
    section: str
    summary: str
    fn: Callable[[_Ctx], list[Violation]]
    checked_by: Literal["validator", "adapter"] = "validator"

    @property
    def label(self) -> str:
        return f"{self.section}：{self.summary}"


RULES: list[Rule] = []


def _rule(
    rule_id: str,
    section: str,
    summary: str,
    *,
    checked_by: Literal["validator", "adapter"] = "validator",
):
    def deco(fn: Callable[[_Ctx], list[Violation]]):
        RULES.append(Rule(rule_id, section, summary, fn, checked_by))
        return fn

    return deco


def _v(rule_id: str, detail: str) -> Violation:
    rule = next(r for r in RULES if r.rule_id == rule_id)
    return Violation(rule.label, detail, rule_id)


def _examples(values: list[str]) -> str:
    head = values[:MAX_EXAMPLES]
    tail = "" if len(values) <= MAX_EXAMPLES else f" 等 {len(values)} 个"
    return "、".join(head) + tail


def _is_float(series: pd.Series) -> bool:
    return pd.api.types.is_float_dtype(series.dtype)


def _is_integer(series: pd.Series) -> bool:
    return pd.api.types.is_integer_dtype(series.dtype)


def _is_string(series: pd.Series) -> bool:
    dtype = series.dtype
    return pd.api.types.is_string_dtype(dtype) or dtype == object


def _as_float(series: pd.Series) -> np.ndarray:
    """枚举列可能是整数、浮点或可空整数，统一成 float，空值成 NaN。"""
    return pd.to_numeric(series, errors="coerce").astype("float64").to_numpy()


# ------------------------------------------------------------------ §10 规则


@_rule("columns_match", "01 §10", "meta 中的列与表的列一一对应，类型正确")
def _check_columns(ctx: _Ctx) -> list[Violation]:
    out: list[Violation] = []
    have = list(ctx.features.columns)
    missing_base = [c for c in BASE_COLUMNS if c not in have]
    if missing_base:
        out.append(_v("columns_match", f"features 缺基础列 {missing_base}（01 §6）"))
    declared = set(ctx.meta.column_names)
    present_cols = set(have) - set(BASE_COLUMNS)
    missing = sorted(declared - present_cols)
    extra = sorted(present_cols - declared)
    if missing:
        out.append(_v("columns_match", f"meta 声明了但表里没有：{_examples(missing)}"))
    if extra:
        out.append(_v("columns_match", f"表里有但 meta 没声明：{_examples(extra)}"))

    if "user_id" in have and not _is_string(ctx.features["user_id"]):
        out.append(
            _v("columns_match", f"user_id 必须是字符串（01 §6），现在是 {ctx.features['user_id'].dtype}")
        )
    for base in ("period", "present"):
        if base in have and not _is_integer(ctx.features[base]):
            out.append(
                _v("columns_match", f"{base} 必须是整数（01 §6），现在是 {ctx.features[base].dtype}")
            )
    for col in ctx.meta.columns:
        if col.name not in have:
            continue
        series = ctx.features[col.name]
        if col.kind in ("numeric", "hist_label") and not _is_float(series):
            out.append(
                _v("columns_match", f"{col.name} 是 {col.kind}，必须是浮点（01 §6），现在是 {series.dtype}")
            )
        if col.kind == "enum" and not (_is_float(series) or _is_integer(series)):
            out.append(
                _v("columns_match", f"{col.name} 是 enum，必须是浮点或整数，现在是 {series.dtype}")
            )
    return out


@_rule("periods", "01 §10", "每个用户正好有 P 行，period 连续，窗口长度自洽")
def _check_periods(ctx: _Ctx) -> list[Violation]:
    out: list[Violation] = []
    m = ctx.meta
    span = m.feature_end - m.feature_start + 1
    if span != m.n_periods:
        out.append(
            _v(
                "periods",
                f"feature_end − feature_start + 1 = {span}，但 n_periods = {m.n_periods}",
            )
        )
    if "user_id" not in ctx.features.columns or "period" not in ctx.features.columns:
        return out

    period = ctx.features["period"]
    bad_range = ctx.features.loc[(period < 0) | (period >= m.n_periods), "period"]
    if len(bad_range):
        out.append(
            _v("periods", f"period 必须在 0…{m.n_periods - 1}，出现了 {_examples(sorted({str(p) for p in bad_range}))}")
        )

    counts = ctx.features.groupby("user_id", sort=False)["period"].agg(["count", "nunique"])
    wrong = counts[(counts["count"] != m.n_periods) | (counts["nunique"] != m.n_periods)]
    if len(wrong):
        detail = _examples([f"{uid}（{int(row['count'])} 行/{int(row['nunique'])} 个周期）" for uid, row in wrong.head(MAX_EXAMPLES).iterrows()])
        out.append(_v("periods", f"这些用户的行数或周期不是 {m.n_periods} 个且连续：{detail}"))

    expected = ctx.features.sort_values(["user_id", "period"], kind="stable").index.to_numpy()
    if not np.array_equal(expected, ctx.features.index.to_numpy()):
        out.append(_v("periods", "features 没有按 user_id、period 排序（01 §6），读取器依赖这个顺序"))
    return out


@_rule("numeric_finite", "01 §10", "numeric 列全部有限，present = 0 的行全为 0")
def _check_numeric(ctx: _Ctx) -> list[Violation]:
    out: list[Violation] = []
    if "present" not in ctx.features.columns:
        return out
    absent = ctx.features["present"].to_numpy() == 0
    for col in ctx.meta.columns_of("numeric"):
        if col.name not in ctx.features.columns:
            continue
        values = _as_float(ctx.features[col.name])
        n_bad = int(np.count_nonzero(~np.isfinite(values)))
        if n_bad:
            out.append(_v("numeric_finite", f"{col.name} 有 {n_bad} 个非有限值（NaN 或 inf）"))
        n_nonzero = int(np.count_nonzero(np.nan_to_num(values[absent]) != 0.0))
        if n_nonzero:
            out.append(
                _v("numeric_finite", f"{col.name} 在 present = 0 的行上有 {n_nonzero} 个非零值")
            )
    return out


@_rule("enum_values", "01 §10", "enum 列不为空，present = 0 的行等于 n_values，取值在 0…n_values")
def _check_enum(ctx: _Ctx) -> list[Violation]:
    out: list[Violation] = []
    if "present" not in ctx.features.columns:
        return out
    absent = ctx.features["present"].to_numpy() == 0
    for col in ctx.meta.columns_of("enum"):
        if col.name not in ctx.features.columns:
            continue
        n_values = int(col.n_values or 0)
        values = _as_float(ctx.features[col.name])
        n_null = int(np.count_nonzero(np.isnan(values)))
        if n_null:
            out.append(_v("enum_values", f"{col.name} 有 {n_null} 个空值；enum 列不能为空"))
        finite = ~np.isnan(values)
        out_of_range = finite & ((values < 0) | (values > n_values))
        if out_of_range.any():
            bad = sorted({str(v) for v in values[out_of_range]})
            out.append(
                _v("enum_values", f"{col.name} 的取值必须在 0…{n_values}，出现了 {_examples(bad)}")
            )
        wrong_absent = absent & finite & (values != n_values)
        if wrong_absent.any():
            out.append(
                _v(
                    "enum_values",
                    f"{col.name} 在 present = 0 的 {int(wrong_absent.sum())} 行上不等于保留编码 {n_values}",
                )
            )
    return out


@_rule("enum_integer", "01 §10", "enum 列都是整数")
def _check_enum_integer(ctx: _Ctx) -> list[Violation]:
    out: list[Violation] = []
    for col in ctx.meta.columns_of("enum"):
        if col.name not in ctx.features.columns:
            continue
        values = _as_float(ctx.features[col.name])
        finite = ~np.isnan(values)
        fractional = finite & (values != np.floor(values))
        if fractional.any():
            bad = sorted({str(v) for v in values[fractional]})
            out.append(_v("enum_integer", f"{col.name} 有非整数取值：{_examples(bad)}"))
    return out


@_rule("hist_label", "01 §10", "hist_label 只取 0、1 或空，按可用期遮掉，reveal_lag ≥ window，negatives 已填")
def _check_hist_label(ctx: _Ctx) -> list[Violation]:
    out: list[Violation] = []
    m = ctx.meta
    for col in m.columns_of("hist_label"):
        window = col.window
        lag = col.reveal_lag
        if window is not None and lag is not None and lag < window:
            out.append(_v("hist_label", f"{col.name} 的 reveal_lag = {lag} 小于 window = {window}"))
        if col.negatives is None:
            out.append(_v("hist_label", f"{col.name} 没填 negatives（explicit 或 complement_of_list）"))
        if col.name not in ctx.features.columns or "period" not in ctx.features.columns:
            continue
        values = _as_float(ctx.features[col.name])
        known = ~np.isnan(values)
        bad = known & (values != 0.0) & (values != 1.0)
        if bad.any():
            vals = sorted({str(v) for v in values[bad]})
            out.append(_v("hist_label", f"{col.name} 出现了 0/1 以外的取值：{_examples(vals)}"))
        if lag is None:
            continue
        g = m.feature_start + ctx.features["period"].to_numpy()
        must_be_null = (g + lag) > m.feature_end
        leaked = must_be_null & known
        if leaked.any():
            n = int(leaked.sum())
            first = int(np.argmax(leaked))
            out.append(
                _v(
                    "hist_label",
                    f"{col.name} 有 {n} 行没按可用期遮掉：g + reveal_lag > feature_end"
                    f"（例如周期号 {int(g[first])} + {lag} > {m.feature_end}）",
                )
            )
    return out


@_rule(
    "hist_not_from_present",
    "01 §10",
    "hist_label 的取值不得由 present 推出（契约明确交给适配器的测试）",
    checked_by="adapter",
)
def _check_hist_not_from_present(ctx: _Ctx) -> list[Violation]:
    """契约原话：校验器只检查格式，01 §6 三个样例的验收由适配器的测试负责。

    所以这里**故意**什么都不查。写成一条登记在册的规则，是为了让它在规则表里有名字：
    删掉它会让人以为校验器漏了一项，留着它能说清这一项归谁。
    """
    return []


@_rule("static_available", "01 §10", "静态列的 available_at ≤ feature_end")
def _check_static(ctx: _Ctx) -> list[Violation]:
    out: list[Violation] = []
    m = ctx.meta
    for spec in m.static:
        if spec.available_at > m.feature_end:
            out.append(
                _v(
                    "static_available",
                    f"静态列 {spec.name} 的 available_at = {spec.available_at} 晚于 feature_end = {m.feature_end}",
                )
            )
    if ctx.static is None:
        if m.static:
            out.append(_v("static_available", f"meta 声明了 {len(m.static)} 个静态列，但没有 static 表"))
        return out
    have = set(ctx.static.columns) - {"user_id"}
    declared = {s.name for s in m.static}
    if have != declared:
        out.append(
            _v(
                "static_available",
                f"static 表的列与 meta 不一致：表里多 {sorted(have - declared)}，少 {sorted(declared - have)}",
            )
        )
    if "user_id" not in ctx.static.columns or ctx.static["user_id"].isna().any():
        out.append(_v("static_available", "01 §7：static 表须有非空的 user_id"))
    else:
        ids = ctx.static["user_id"].astype(str)
        if ids.duplicated().any():
            out.append(_v("static_available", "static 表里有重复的 user_id；每个用户一行（01 §7）"))
        if m.static and "user_id" in ctx.features:
            missing = set(ctx.features["user_id"].astype(str)).difference(ids)
            if missing:
                out.append(_v("static_available", f"01 §7：static 表缺少 {len(missing)} 名特征用户"))
    return out


@_rule("task_windows", "01 §10", "每个任务满足 feature_end < label_start ≤ label_end ≤ available_at")
def _check_tasks(ctx: _Ctx) -> list[Violation]:
    out: list[Violation] = []
    m = ctx.meta
    for task in m.tasks.values():
        if not m.feature_end < task.label_start:
            out.append(
                _v(
                    "task_windows",
                    f"任务 {task.name}：label_start = {task.label_start} 必须大于 feature_end = {m.feature_end}",
                )
            )
        if not task.label_start <= task.label_end:
            out.append(
                _v("task_windows", f"任务 {task.name}：label_start = {task.label_start} > label_end = {task.label_end}")
            )
        if not task.label_end <= task.available_at:
            out.append(
                _v(
                    "task_windows",
                    f"任务 {task.name}：available_at = {task.available_at} 早于 label_end = {task.label_end}",
                )
            )
    return out


@_rule("labels_consistency", "01 §10", "labels 的用户都在 features 里，split 只有两种取值，train 和 test 都有正负例")
def _check_labels(ctx: _Ctx) -> list[Violation]:
    out: list[Violation] = []
    m = ctx.meta
    if ctx.labels is None:
        if m.tasks:
            out.append(_v("labels_consistency", f"meta 声明了任务 {sorted(m.tasks)}，但没有 labels 表"))
        return out
    labels = ctx.labels
    if "user_id" not in labels.columns or "split" not in labels.columns:
        out.append(_v("labels_consistency", "labels 必须有 user_id 和 split 两列（01 §8）"))
        return out
    if "user_id" in ctx.features.columns:
        unknown = set(labels["user_id"].astype(str)) - set(ctx.features["user_id"].astype(str))
        if unknown:
            out.append(
                _v("labels_consistency", f"labels 里有 features 没有的用户：{_examples(sorted(unknown))}")
            )
    splits = set(labels["split"].dropna().astype(str))
    if not splits <= {"train", "test"}:
        out.append(_v("labels_consistency", f"split 只能是 train 或 test，出现了 {sorted(splits - {'train', 'test'})}"))
    if labels["user_id"].duplicated().any():
        out.append(_v("labels_consistency", "一个用户在同一锚点同一任务里只能出现一次（01 §8 规则 4）"))

    for name in m.tasks:
        if name not in labels.columns:
            out.append(_v("labels_consistency", f"labels 里没有任务列 {name}"))
            continue
        values = _as_float(labels[name])
        bad = (~np.isnan(values)) & (values != 0.0) & (values != 1.0)
        if bad.any():
            out.append(_v("labels_consistency", f"任务 {name} 的标签只能是 1、0 或空"))
        for split in ("train", "test"):
            mask = (labels["split"].astype(str) == split).to_numpy() & (~np.isnan(values))
            kinds = set(np.unique(values[mask])) if mask.any() else set()
            if kinds != {0.0, 1.0}:
                out.append(
                    _v(
                        "labels_consistency",
                        f"任务 {name} 的 {split} 必须同时有正例和负例，现在是 {sorted(kinds) or '空'}",
                    )
                )
    return out


@_rule("eval_users", "01 §10", "应评用户清单按 meta 登记的 source 核对，人数和 sha256 一致")
def _check_eval_users(ctx: _Ctx) -> list[Violation]:
    out: list[Violation] = []
    m = ctx.meta
    for name, task in m.tasks.items():
        spec = task.eval_users
        frame = ctx.source.eval_users(name)
        if frame is None:
            out.append(_v("eval_users", f"任务 {name} 没有应评用户清单（01 §4：{spec.file}）"))
            continue
        if "user_id" not in frame.columns:
            out.append(_v("eval_users", f"任务 {name} 的清单必须只有 user_id 一列"))
            continue
        listed = frame["user_id"].astype(str)
        if listed.duplicated().any():
            out.append(_v("eval_users", f"任务 {name} 的清单里有重复用户"))
        if len(listed) != spec.n:
            out.append(_v("eval_users", f"任务 {name} 的清单有 {len(listed)} 人，meta 登记 {spec.n} 人"))
        digest = ctx.source.eval_users_sha256(name)
        if digest is not None and digest != spec.sha256:
            out.append(
                _v(
                    "eval_users",
                    f"任务 {name} 的清单 sha256 与 meta 不一致（清单 {digest[:12]}…，meta {spec.sha256[:12]}…）"
                    "；清单在查看任何候选预测之前就该固定（01 §8）",
                )
            )
        if ctx.labels is None or name not in (ctx.labels.columns if ctx.labels is not None else []):
            continue
        labels = ctx.labels
        values = _as_float(labels[name])
        eligible_mask = (labels["split"].astype(str) == "test").to_numpy() & (~np.isnan(values))
        eligible = set(labels.loc[eligible_mask, "user_id"].astype(str))
        listed_set = set(listed)
        if spec.source == "all_test_labeled":
            if listed_set != eligible:
                out.append(
                    _v(
                        "eval_users",
                        f"任务 {name} 的 source 是 all_test_labeled，清单必须正好是"
                        f" split = test 且标签非空的用户：多 {len(listed_set - eligible)} 人，"
                        f"少 {len(eligible - listed_set)} 人",
                    )
                )
            if spec.excluded != 0:
                out.append(_v("eval_users", f"任务 {name} 的 all_test_labeled 要求 excluded = 0，meta 登记 {spec.excluded}"))
        else:  # reference_covered
            if not listed_set <= eligible:
                out.append(
                    _v(
                        "eval_users",
                        f"任务 {name} 的 reference_covered 清单必须是 split = test 且标签非空用户的子集，"
                        f"多出 {len(listed_set - eligible)} 人",
                    )
                )
            excluded = eligible - listed_set
            if len(excluded) != spec.excluded:
                out.append(
                    _v("eval_users", f"任务 {name} 被排除 {len(excluded)} 人，meta 登记 {spec.excluded} 人")
                )
            excl_mask = eligible_mask & labels["user_id"].astype(str).isin(excluded).to_numpy()
            excl_pos = int(np.nansum(values[excl_mask]))
            if excl_pos != spec.excluded_positives:
                out.append(
                    _v(
                        "eval_users",
                        f"任务 {name} 被排除的用户里有 {excl_pos} 个正例，meta 登记 {spec.excluded_positives} 个",
                    )
                )
    return out


@_rule("backfilled_declared", "01 §10", "meta 里已填写 backfilled（没有回填列时为空列表）")
def _check_backfilled(ctx: _Ctx) -> list[Violation]:
    # 01 §3.1：这版 VK 输入的第 18 号源列是合成月末回填值。正式视图只有
    # 18 个安全来源的四组变换，若未先移除金丝雀，宽度或登记至少有一项不符。
    if requires_vk_canary(ctx.meta) and (
        [(b.source_index,b.action) for b in ctx.meta.backfilled] != [(18,"dropped")]
        or len(ctx.meta.columns)!=72 or "c_072" in ctx.features.columns
    ):
        return [_v("backfilled_declared","01 §3.1：金丝雀列未按登记剔除")]
    if not ctx.meta.has_backfilled_key:
        return [
            _v(
                "backfilled_declared",
                "meta 里没有 backfilled 字段。没有回填列就写空列表 []；"
                "替换得对不对由 01 §3.1 的验收反例负责，校验器只查有没有填",
            )
        ]
    return []


@_rule(
    "fitted_cutoff",
    "本仓扩展（问题说明 6）",
    "适配器侧拟合产物的 max_period ≤ feature_end",
)
def _check_fitted(ctx: _Ctx) -> list[Violation]:
    """契约里没有这一条。见技术实现方案的第六条问题说明。

    簇中心、标签阈值、分位数分段点都是适配器在某些周期上拟合出来的。一个在周期
    0–16 上拟合的簇中心用在锚点 12 上就是未来信息，而 `train_report.json` 完全干净、
    `validate` 的其他规则也都不会报错。契约改之前，先在这里挡住。
    """
    out: list[Violation] = []
    for art in ctx.meta.fitted:
        if art.max_period > ctx.meta.feature_end:
            out.append(
                _v(
                    "fitted_cutoff",
                    f"拟合产物 {art.name} 用到周期 {art.max_period}，晚于本锚点的 feature_end"
                    f" = {ctx.meta.feature_end}，属于未来信息",
                )
            )
    return out


# ---------------------------------------------------------------- 对外入口


def validate_source(meta: PanelMeta, source: PanelSource) -> list[Violation]:
    """对一个已经打开的面板跑全部规则。规则之间互不依赖，一条炸了不影响别条。"""
    if isinstance(source, ParquetSource) and uses_feature_parts(meta):
        return _validate_parts(meta, source)
    ctx = _Ctx(
        meta=meta,
        source=source,
        features=source.features(),
        static=source.static(),
        labels=source.labels(),
    )
    out: list[Violation] = []
    for rule in RULES:
        out.extend(rule.fn(ctx))
    return out


def _validate_parts(meta: PanelMeta, source: ParquetSource) -> list[Violation]:
    """03 §4.1：特征按分片跑同一套规则，跨片排序、标签和应评清单按整窗检查。"""
    out = []
    ids, previous = [], None
    global_rules = {_check_labels, _check_eval_users, _check_static, _check_tasks, _check_fitted}
    ctx = _Ctx(meta, source, pd.DataFrame(), source.static(), source.labels())
    for file in source.feature_parts():
        ctx.features = pd.read_parquet(file)
        for rule in RULES:
            if rule.fn not in global_rules:
                out.extend(rule.fn(ctx))
        if "user_id" in ctx.features and len(ctx.features):
            group = ctx.features.user_id.astype(str).drop_duplicates()
            if previous is not None and group.iloc[0] <= previous:
                out.append(_v("periods", "相邻分片用户乱序或同一用户跨片"))
            previous = group.iloc[-1]
            ids.extend(group)
    # 标签规则只需核对覆盖关系，避免保留全窗的逐期逐列数值。
    ctx.features = pd.DataFrame({"user_id": ids})
    for rule in RULES:
        if rule.fn in global_rules:
            out.extend(rule.fn(ctx))
    return out


def validate_panel(anchor_dir: Path) -> list[Violation]:
    """读 `<anchor_dir>/meta.json` 和同目录的表，返回全部违规。空列表表示通过。"""
    meta, source = open_panel(Path(anchor_dir))
    return validate_source(meta, source)


def rule_ids(*, checked_by: str | None = None) -> list[str]:
    """登记在册的规则 id。测试用它遍历，确保每条都有反例。"""
    return [r.rule_id for r in RULES if checked_by is None or r.checked_by == checked_by]
