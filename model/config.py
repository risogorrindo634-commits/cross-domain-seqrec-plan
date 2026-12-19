"""模型配置与 recipe（契约 03 §5：结构在 `model/`，超参数和训练流程在 `recipes/`）。

两件事在这里定下来：

- **recipe 用 JSON。** 依赖白名单（03 §2）里没有 yaml。要写注释就用 `tomllib`，但 JSON
  够用，而且 `recipe_sha256` 取规范化字节的哈希，JSON 的规范化形式没有歧义。
- **`recipe_sha256` 标识规范化配置。** 它写入 `train_report.json`，用于核对实际配方。
  00§5.1 的双清单与 03§2 的环境锁由受保护入口独立核验。

`ModelConfig` 里只放结构参数，`TrainConfig` 里只放训练流程参数。分开是因为 `predict`
只需要前者：`--model` 目录里的 `config.json` 重建模型，不必知道当初用什么学习率。

按技术实现方案 审视（二），训练流程里没有早停：固定训满 `epochs`、取最后的权重。
`patience` 这个字段不存在，想加早停要作为一个登记过的消融，改 recipe 里的 `ablation`。
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

#: `train` 输出的文件名（03 §1）。
CONFIG_FILE = "config.json"
WEIGHTS_FILE = "model.safetensors"
TRAIN_REPORT_FILE = "train_report.json"

#: `predict` 输出的文件名（03 §1、02 §1）。
PREDICT_REPORT_FILE = "predict_report.json"
RESULT_FILE = "result_0.csv"

#: 参数分组（技术实现方案 model 一节）。`--init` 按组继承，A1 / A2 两个消融因此变成
#: recipe 里的一个字段 `init_groups`，不用改代码。
#:
#: `norm` 永远重拟合、不继承：按位置的归一化统计量是在新面板上算的，继承过来就等于把
#: 旧面板的分布带进来，而那份分布有自己的截止期。
PARAM_GROUPS: dict[str, tuple[str, ...]] = {
    "projection": (  # 按域
        "enc.", "mix.", "hinge.", "daily.", "listens.", "hierarchy.", "behavior.",
        "repertoire.", "listen_values.", "direct.", "taste.",
    ),
    "body": ("body.", "readout.", "residual.", "moe."),  # 共享
    "head": ("head.", "aux_head.", "cuts.", "skip.", "activity.", "window.", "first_week."),  # 按任务
    "norm": ("norm.",),  # 永远重拟合，不继承
}

#: `init_groups` 里不接受的组：见上。
NEVER_INHERITED: frozenset[str] = frozenset({"norm"})


class ConfigError(ValueError):
    """recipe 或配置读不进来。"""


@dataclass(frozen=True)
class ModelConfig:
    """重建模型需要的全部参数（03 §1：`config.json` 要能重建模型）。

    M4 比 M3 多四个字段，都是加法——没有这几项的老 `config.json` 照常读得进来：

    - `enc_layers`：按列时间编码的层数。和主体的 `n_layers` 分开，因为方案给的是两个数
      （编码器 2 层 kernel 3，主体 2–4 层 d=128），一个字段担两件事早晚会写错一个。
    - `input_layer`：`columns` 是两条轴，`projection` 是**段 1 要的一次投影对照**
      （「相对段 0 不到 +0.002 就停下重想输入层」要有个东西可比）。
    - `use_shortcut`：线性捷径的开关。它要能单独消融，因为方案说「加了捷径之后融合增益
      明显收窄」本身就是一条结论，而 `ablation` 字段只进报告、不改代码路径。
    - `recompute_chunks`：反向时重算列令牌。见下面那条注释，它是 M4 第三条验收
      （700 列下显存在卡内）真正的那个旋钮。
    """

    d_model: int = 32
    d_col: int = 8
    kernel: int = 3
    #: 主体（P 步上的 Transformer）的层数
    n_layers: int = 2
    n_heads: int = 2
    dropout: float = 0.0
    #: 分段线性嵌入的分段数（M4）。0 是「每列一个标量投影」的对照，不是关掉输入层。
    n_bins: int = 8
    #: 按位置归一化向合并估计的收缩系数（方案 `PerPositionNormalizer`）。
    norm_shrink: float = 0.5
    #: 列轴分块数。读取器给出唯一一份切法，这里只记录用了几块（M4 的显存验收要它）。
    #: 1 就是方案 风险 2 要的「不分块的对照」。
    column_chunks: int = 1
    #: 反向时重算每一块列令牌，而不是留着（M4）。分块只压住前向的峰值，训练时每一块的
    #: 中间量都还要留给反向——700 列上实测只省两成。开了这个才真正把训练峰值压下来，
    #: 代价是多一遍前向。默认关：默认那条路就是实测和测试覆盖的那条。
    recompute_chunks: bool = False
    #: 按列时间编码的层数（M4）
    enc_layers: int = 2
    #: 输入层：`columns`（两条轴）或 `projection`（段 1 的一次投影对照）
    input_layer: str = "columns"
    #: 线性捷径（06§2#3 那条不经过混合的通路）
    use_shortcut: bool = True
    activity: str = "off"
    window_encoder: bool = False
    daily_encoder: bool = False
    listen_mode: str = "off"
    hierarchy: str = "off"
    behavior: str = "off"
    residual: str = "off"
    hinge: bool = False
    moe: bool = False
    #: baseline 屏蔽复听列，observed 单独编码，off 保留原输入结构。
    repertoire: str = "off"
    direct: str = "off"
    taste: str = "off"
    #: control 沿用四项监督，mass 加入有序阈值对应的互斥区间。
    ordinal: str = "off"
    #: 首项为唯一推理任务，后续项只在训练中提供辅助监督。
    tasks: tuple[str, ...] = ()
    #: M9 §10：显式登记监督训练末周，区分三窗、五窗和原版固定下一窗协议。
    repertoire_train_ends: tuple[int, ...] = ()
    #: 04 §2：首周档位只在训练时提供监督，预测时对未知档位边际化。
    first_week: str = "off"
    #: PWM 首阶段只研究主标签监督。显式开启，旧配方和权重保持原样。
    pwm: str = "off"
    pwm_grouping: str = "semantic"
    pwm_state: bool = True
    pwm_causal: bool = True
    #: 04 §2：保留 STATE 的位置和参数，分别改变跨周消息和末端读出的来源。
    pwm_bridge_mean: bool = False
    pwm_readout_mean: bool = False
    #: 04 §4：比较逐列相邻窗口的水平、差或有界差，默认关闭以沿用已有结构。
    pwm_window: str = "off"
    pwm_span: int = 0
    #: 04 §4：默认沿用原数值编码。固定八段和稀疏列回退只用于因果分解网络。
    pwm_grid: str = "default"

    def __post_init__(self) -> None:
        if (self.pwm not in ("off", "block", "factored", "local")
                or self.pwm_grouping not in ("single", "semantic", "balanced")
                or type(self.pwm_state) is not bool or type(self.pwm_causal) is not bool
                or type(self.pwm_bridge_mean) is not bool or type(self.pwm_readout_mean) is not bool):
            raise ConfigError("03 §1：PWM 的跨期通道、分组或布尔开关无效")
        if self.pwm_grid not in ("default", "fixed", "sparse") or (
                self.pwm_grid != "default" and (
                    self.pwm != "factored" or not self.pwm_causal or self.n_bins != 8)):
            raise ConfigError("04 §4：固定分段和按列回退需要八段嵌入及因果分解骨干")
        if (self.pwm_window not in ("off", "level", "delta", "relative")
                or type(self.pwm_span) is not int or self.pwm_span < 0
                or (self.pwm_window == "off") != (self.pwm_span == 0)
                or (self.pwm_span and (self.pwm != "factored" or not self.pwm_causal))):
            raise ConfigError("04 §4：相邻分窗需要因果分解骨干和正整数窗宽，关闭时窗宽为零")
        if (self.pwm_bridge_mean or self.pwm_readout_mean) and (
                not self.pwm_state or self.pwm not in ("factored", "local")):
            raise ConfigError("04 §2：分离组均值的传递与读出须保留 STATE，且使用分解或同期通道")
        if self.pwm == "off":
            if self.pwm_grouping != "semantic" or not self.pwm_state or not self.pwm_causal:
                raise ConfigError("03 §1：关闭 PWM 时不接受无效消融")
            return
        if (self.input_layer != "columns" or len(self.tasks) > 1 or self.repertoire_train_ends
                or any((self.window_encoder, self.daily_encoder, self.hinge, self.moe))
                or any(x != "off" for x in (self.activity, self.listen_mode, self.hierarchy,
                                              self.behavior, self.residual, self.repertoire,
                                              self.direct, self.taste, self.ordinal, self.first_week))):
            raise ConfigError("04 §2：PWM 首阶段只接受通用逐列输入和单个主任务")
        if (any(type(v) is not int or v < 1 for v in
                (self.d_col, self.d_model, self.n_layers, self.n_heads, self.column_chunks))
                or self.d_model % self.n_heads or self.d_model < 2
                or type(self.enc_layers) is not int or self.enc_layers < 0
                or type(self.n_bins) is not int or self.n_bins < 0
                or type(self.recompute_chunks) is not bool or type(self.use_shortcut) is not bool):
            raise ConfigError("03 §1：PWM 须有有效的宽度、分块和至少一层注意力")
        if self.pwm == "local" and not self.enc_layers and not self.pwm_causal:
            raise ConfigError("03 §1：无跨期路径时不能登记双向消融")

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["tasks"] = list(self.tasks)
        if self.repertoire_train_ends:
            out["repertoire_train_ends"] = list(self.repertoire_train_ends)
        else:
            out.pop("repertoire_train_ends")
        if self.first_week == "off":
            # 旧配方、省略此字段的权重继续沿用原先摘要。
            out.pop("first_week")
        if self.pwm_grid == "default":
            out.pop("pwm_grid")
        if self.pwm_window == "off":
            out.pop("pwm_window")
            out.pop("pwm_span")
        for key in ("pwm_bridge_mean", "pwm_readout_mean"):
            if not out[key]:
                out.pop(key)
        if self.pwm == "off":
            for key in ("pwm", "pwm_grouping", "pwm_state", "pwm_causal"):
                out.pop(key)
        return out

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> ModelConfig:
        known = {f for f in cls.__dataclass_fields__}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ConfigError(f"config.json 里有不认识的字段 {unknown}")
        payload = dict(d)
        if "repertoire_train_ends" in payload:
            ends = payload["repertoire_train_ends"]
            if (not isinstance(ends, (list, tuple)) or not all(type(e) is int for e in ends)
                    or tuple(ends) not in ((11, 13, 15), (11, 13, 15, 17, 19))):
                raise ConfigError("01 §2、§9：复听训练末周须按已登记的三窗或五窗顺序给出")
            payload["repertoire_train_ends"] = tuple(ends)
        if "tasks" in payload:
            if (not isinstance(payload["tasks"], (tuple, list))
                    or not all(isinstance(k, str) and k.strip() for k in payload["tasks"])
                    or len(set(payload["tasks"])) != len(payload["tasks"])):
                raise ConfigError("01 §8：任务头必须是互异的非空任务名列表")
            payload["tasks"] = tuple(payload["tasks"])
        result = cls(**payload)
        if result.first_week != "off" or (result.repertoire != "off" and result.repertoire_train_ends):
            from model.repertoire_layout import WEEK_MODES, WEEK_TASKS, WEEK_THRESHOLDS

            if result.first_week == "off":
                if set(result.tasks).intersection(WEEK_THRESHOLDS):
                    raise ConfigError("01 §8：关闭首周分支时不得声明它的档位标签")
            elif (result.first_week not in WEEK_MODES or not result.repertoire_train_ends
                    or result.tasks != WEEK_TASKS or result.ordinal != "mass" or result.repertoire != "observed"
                    or result.direct != "fine" or result.taste == "off"):
                raise ConfigError("01 §8、§9：首周分支要求已登记的复听窗口、完整曲目布局和十九项有序监督")
        return result


@dataclass(frozen=True)
class TrainConfig:
    """训练流程参数。没有 `patience`：早停按 审视（二）去掉了。"""

    epochs: int = 6
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.0
    forecast_weight: float = 0.0
    joint: bool = False
    #: 默认不更改原读取。明确指定后，按分片或全局打乱并暂存同一轮读序。
    stream_order: str = "default"
    aux_weight: float = 0.0
    cosine_decay: bool = False
    #: 从 `split = 'train'` 里按 `user_id` 的确定性哈希切出来的验证集占比
    #: （01 §8 规则 2 允许；用 `panel_io.hashing` 的 `val_split` 盐，不与阶梯共用）。
    val_fraction: float = 0.25
    #: 预训练读多少遍特征。0 表示不预训练。
    pretrain_epochs: int = 0
    #: `--init` 按哪些组继承（见 `PARAM_GROUPS`）。空表示全继承除 `norm` 以外的组。
    init_groups: tuple[str, ...] = ()
    #: 登记过的消融名，只进报告，不改代码路径。
    ablation: str | None = None
    #: 按有效样本计的参数指数移动平均时间常数。零关闭。
    ema_samples: int = 0
    #: 04 §2：在同一组已观测的历史窗口上比较连续变化量与衰减指示量。
    forecast_target: str = "log_change"

    def __post_init__(self) -> None:
        # 拒绝布尔值和转成浮点数会溢出的整数，避免训练到第一次更新才出错。
        if type(self.ema_samples) is not int or not 0 <= self.ema_samples <= sys.float_info.max:
            raise ConfigError("03 §3：ema_samples 必须是浮点范围内的非负整数，0 表示关闭参数平均")
        if self.forecast_target not in ("log_change", "eligible_change", "eligible_drop_50"):
            raise ConfigError("04 §2：未登记的历史窗口预测目标")

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["init_groups"] = list(self.init_groups)
        if not self.ema_samples:
            out.pop("ema_samples")  # 旧配方的报告结构保持不变。
        if self.forecast_target == "log_change":
            out.pop("forecast_target")
        return out


@dataclass(frozen=True)
class Recipe:
    """一份 recipe：结构参数 + 流程参数 + 身份证。"""

    name: str
    model: ModelConfig
    train: TrainConfig
    #: 规范化字节的 sha256。进 `train_report.json`（03 §1）。
    sha256: str
    #: 原始 JSON，原样进报告，省得日后对不上。
    raw: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "sha256": self.sha256,
            "model": self.model.to_json(),
            "train": self.train.to_json(),
        }


def canonical_bytes(payload: Mapping[str, Any]) -> bytes:
    """recipe 的规范化字节：键排序、不留空格、UTF-8 不转义。

    哈希取的是这串字节，所以同一份配置换个缩进、换个键序，身份证不变。
    """
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def recipe_sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_bytes(payload)).hexdigest()


def _subset(payload: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = payload.get(key, {})
    if not isinstance(value, Mapping):
        raise ConfigError(f"recipe 的 {key!r} 必须是对象，得到 {type(value).__name__}")
    return dict(value)


def load_recipe(path: Path | None, *, tasks: Sequence[str] = ()) -> Recipe:
    """读一份 recipe。`path` 为 None 时用内置缺省值。

    缺省值不是「随便填的」：它要能在合成面板上把 `selftest` 跑通，所以 epochs 和
    batch_size 都取小。真实训练的 recipe 放 `recipes/`，由命令行显式指定。
    """
    return parse_recipe(recipe_payload(path), path=path, tasks=tasks)


def recipe_payload(path: Path | None) -> dict[str, Any]:
    """03 §1：先固定同一次读取的配方，单网和独立树对照分别校验自己的字段。"""
    if path is None:
        payload: dict[str, Any] = {"name": "default"}
    else:
        path = Path(path)
        if not path.is_file():
            raise ConfigError(f"03 §1：--recipe 指向的 {path} 不存在")
        if path.suffix.lower() != ".json":
            raise ConfigError(
                f"recipe 必须是 JSON（{path.name} 是 {path.suffix}）。"
                " 依赖白名单（03 §2）里没有 yaml"
            )
        text = path.read_text(encoding="utf-8")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"recipe {path.name} 不是合法 JSON：{exc}") from exc
        if not isinstance(payload, dict):
            raise ConfigError(f"recipe {path.name} 的顶层必须是对象")

    return payload


def parse_recipe(payload: dict[str, Any], *, path: Path | None, tasks: Sequence[str] = ()) -> Recipe:
    """单网不接受树对照字段，禁止把对照当作初始化或训练信号（04 §2）。"""
    known_top = {"name", "model", "train", "note"}
    unknown = sorted(set(payload) - known_top)
    if unknown:
        raise ConfigError(f"recipe 里有不认识的顶层字段 {unknown}；认的是 {sorted(known_top)}")

    model_json = _subset(payload, "model")
    model_json.setdefault("tasks", list(tasks))
    model = ModelConfig.from_json(model_json)

    train_json = _subset(payload, "train")
    train_known = set(TrainConfig.__dataclass_fields__)
    unknown_train = sorted(set(train_json) - train_known)
    if unknown_train:
        if "patience" in unknown_train:
            raise ConfigError(
                "recipe 里不接受 'patience'：早停按技术实现方案 审视（二）去掉了，"
                " 固定训满 epochs 取最后权重。要做早停消融，走 'ablation' 字段登记"
            )
        raise ConfigError(f"recipe 的 train 里有不认识的字段 {unknown_train}")
    if "init_groups" in train_json:
        groups = tuple(str(g) for g in train_json["init_groups"])
        bad = [g for g in groups if g not in PARAM_GROUPS]
        if bad:
            raise ConfigError(f"init_groups 里有不存在的组 {bad}；有的是 {sorted(PARAM_GROUPS)}")
        never = [g for g in groups if g in NEVER_INHERITED]
        if never:
            raise ConfigError(
                f"init_groups 不能含 {never}：按位置的归一化统计量永远在新面板上重拟合，"
                " 继承过来等于把旧面板的分布（和它的截止期）带进来"
            )
        train_json["init_groups"] = groups
    train = TrainConfig(**train_json)
    if model.pwm != "off" and (train.pretrain_epochs or train.init_groups or train.aux_weight
                               or train.forecast_weight or train.forecast_target != "log_change"):
        raise ConfigError("03 §1、04 §2：PWM 首阶段仅允许从头训练主标签")

    if tasks and model.tasks[:len(tasks)] != tuple(tasks):
        raise ConfigError("03 §1：任务头顺序与命令行主任务不一致")
    if type(model.moe) is not bool or (model.moe and model.activity != "qualified"):
        raise ConfigError("01 §3：分群专家须使用布尔开关与有效收听分支")
    if train.stream_order not in ("default", "global", "shard"):
        raise ConfigError("03 §3：分片训练读序仅支持 default、global 或 shard")
    # 01 §3：事件列轴和捷径只见基础列。旧投影保持原来的消融限制与权重布局。
    projection_skip = model.input_layer == "projection" and model.use_shortcut
    if type(model.use_shortcut) is not bool:
        raise ConfigError("03 §1：线性捷径开关须为布尔值")
    # 04 §3：关掉专家或辅助监督并不改变可见输入。只有显式登记各训练末周的配方
    # 才能拆开这两个因素，原版多阈值和下一窗协议保持不变。
    scheduled = bool(model.repertoire_train_ends)
    if scheduled and model.repertoire == "off":
        raise ConfigError("01 §3：复听训练末周只用于已登记的复听输入")
    if model.taste != "off":
        from panel_io.taste import MODES

        if model.taste not in MODES or model.direct != "fine" or model.input_layer != "projection":
            raise ConfigError("01 §3、§9：早期曲目只接受完整时距和投影输入的复听模型")
    if model.direct != "off":
        from model.repertoire_layout import INTERVAL_MODES

        if (model.direct not in INTERVAL_MODES or model.repertoire != "observed"
                or (not scheduled and model.ordinal != "mass") or model.n_layers != 1):
            raise ConfigError("01 §3、§8：播放时距需要单层复听，原版配方还须使用区间监督")
    if model.repertoire != "off" or model.ordinal != "off":
        from panel_io.repertoire import TASKS

        ordinal = (model.ordinal in ("control", "mass") and model.tasks == TASKS) or model.first_week != "off"
        # 单头不建辅助层，四头直接用联合损失。不得靠补零或丢列伪装十一项监督。
        plain = scheduled and model.ordinal == "off" and model.tasks in (TASKS[:1], TASKS[:4])
        if (
            model.repertoire not in ("baseline", "observed") or not (ordinal or plain)
            or (not scheduled and not model.moe) or not train.joint or model.activity != "qualified"
            or projection_skip
            or model.daily_encoder or model.window_encoder or model.behavior != "off"
            or model.hierarchy != "off" or model.listen_mode != "off"
        ):
            raise ConfigError("01 §3、§8：复听要求有效收听、登记的监督组合、关闭投影捷径和其他事件分支。"
                              "原版仅支持分群专家与十一项监督，新排布允许单头、四头或十一项监督")
    if type(train.joint) is not bool:
        raise ConfigError("03 §1：多锚点开关须为布尔值")
    if (type(train.aux_weight) not in (int, float) or not 0 <= train.aux_weight <= 1
            or bool(train.aux_weight) != (len(model.tasks) > 1)):
        raise ConfigError("03 §1：多任务必须给出 (0, 1] 的辅助权重，单任务权重为零")
    if model.input_layer not in ("columns", "projection"):
        raise ConfigError(
            "model.input_layer 只认 'columns'（两条轴）和 'projection'（段 1 的一次投影对照），"
            f" 得到 {model.input_layer!r}"
        )
    if model.residual not in ("off", "plain", "gated"):
        raise ConfigError("03 §1：残差层只支持 off、plain、gated")
    if type(model.hinge) is not bool or (model.hinge and model.input_layer != "projection"):
        raise ConfigError("03 §1：折线特征开关须为布尔值且只能在投影输入层启用")
    if model.behavior not in ("off", "interest", "quality", "bag", "ordered") or (
        model.behavior != "off" and (model.activity != "qualified"
            or model.hierarchy != "off" or model.listen_mode != "off" or projection_skip
            or model.daily_encoder or model.window_encoder)
    ):
        raise ConfigError("01 §3：会话模式需要独立的有效收听主干，关闭其他事件分支和投影捷径")
    if model.hierarchy not in ("off", "behavior", "context") or (
        model.hierarchy != "off" and (model.activity != "qualified"
            or model.daily_encoder or model.listen_mode != "off" or projection_skip)
    ):
        raise ConfigError("01 §3：日周分层需要独立的有效收听分支并关闭投影捷径")
    if model.listen_mode not in ("off", "flat", "sequence", "item", "compact") or (
        model.listen_mode != "off" and (model.activity != "qualified" or model.daily_encoder)
    ):
        raise ConfigError("01 §3：收听模式须配合有效收听主干且不能同时使用日卷积")
    if type(model.daily_encoder) is not bool or (model.daily_encoder and model.activity != "qualified"):
        raise ConfigError("01 §3：日序列编码器须用布尔开关并启用有效收听分支")
    if type(model.window_encoder) is not bool or (model.window_encoder and model.activity != "qualified"):
        raise ConfigError("01 §3：四周编码器只适用于有效观看历史分支")
    if type(train.forecast_weight) not in (int, float) or not 0 <= train.forecast_weight <= 1:
        raise ConfigError("03 §1：历史预测权重应在 0 到 1 之间")
    if type(train.cosine_decay) is not bool:
        raise ConfigError("03 §1：余弦退火开关必须为布尔值")
    if train.forecast_weight and not model.window_encoder:
        raise ConfigError("03 §1：历史预测需要四周编码器")
    if train.forecast_target != "log_change" and (
        not train.forecast_weight or (model.tasks and model.tasks != ("drop_50",))
    ):
        raise ConfigError("04 §2、§3：历史衰减对照仅适用于单任务 drop_50 和非零历史预测权重")
    if model.n_bins < 0:
        raise ConfigError("n_bins 不能是负数（0 是「每列一个标量投影」的对照）")
    if model.column_chunks < 1:
        raise ConfigError("column_chunks 必须 ≥ 1（1 就是不分块的对照）")
    if not isinstance(model.recompute_chunks, bool):
        raise ConfigError("recompute_chunks 要是 true 或 false")
    if model.recompute_chunks and model.column_chunks < 2:
        raise ConfigError(
            "recompute_chunks 要配 column_chunks ≥ 2：只有一块的话重算的是整条列轴，"
            " 白跑一遍前向而省不下显存"
        )
    if model.enc_layers < 0 or model.n_layers < 0:
        raise ConfigError("层数不能是负数")
    if model.d_col <= 0 or model.d_model <= 0:
        raise ConfigError("d_col 和 d_model 必须是正数")
    if train.epochs <= 0:
        raise ConfigError("epochs 必须是正数")
    if not 0.0 < train.val_fraction < 1.0:
        raise ConfigError("val_fraction 必须在 0 和 1 之间（0 的话报告里就没有验证指标）")

    return Recipe(
        name=str(payload.get("name", Path(path).stem if path else "default")),
        model=model,
        train=train,
        sha256=recipe_sha256(payload),
        raw=payload,
    )


def load_model_config(model_dir: Path) -> ModelConfig:
    """从 `--model` 目录读回结构参数（03 §1）。"""
    payload = model_payload(model_dir)
    return ModelConfig.from_json(payload.get("model", payload))


def model_payload(model_dir: Path) -> dict[str, Any]:
    """按模型产物自己的类型分派，预测时不再接收或重新选择配方（03 §1）。"""
    path = Path(model_dir) / CONFIG_FILE
    if not path.is_file():
        raise ConfigError(f"03 §1：{path} 不存在，重建不了模型")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ConfigError(f"{path} 的顶层必须是对象")
    return payload
