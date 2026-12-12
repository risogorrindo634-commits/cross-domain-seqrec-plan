"""模型配置与 recipe（契约 03 §5：结构在 `model/`，超参数和训练流程在 `recipes/`）。

两件事在这里定下来：

- **recipe 用 JSON。** 依赖白名单（03 §2）里没有 yaml。要写注释就用 `tomllib`，但 JSON
  够用，而且 `recipe_sha256` 取规范化字节的哈希，JSON 的规范化形式没有歧义。
- **`recipe_sha256` 是配置的身份证。** 它进 `train_report.json`，用来认「这是哪一次
  试验」和挡住 Agent 层的重复提议。它**不是**完整性核对：要求 1 去掉的是 `contracts/`
  的哈希核对，和这个不是一回事。

`ModelConfig` 里只放结构参数，`TrainConfig` 里只放训练流程参数。分开是因为 `predict`
只需要前者：`--model` 目录里的 `config.json` 重建模型，不必知道当初用什么学习率。

按技术实现方案 审视（二），训练流程里没有早停：固定训满 `epochs`、取最后的权重。
`patience` 这个字段不存在，想加早停要作为一个登记过的消融，改 recipe 里的 `ablation`。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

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
    "projection": ("enc.", "mix."),  # 按域
    "body": ("body.", "readout."),  # 共享
    "head": ("head.", "skip."),  # 按任务，skip 是线性捷径
    "norm": ("norm.",),  # 永远重拟合，不继承
}

#: `init_groups` 里不接受的组：见上。
NEVER_INHERITED: frozenset[str] = frozenset({"norm"})


class ConfigError(ValueError):
    """recipe 或配置读不进来。"""


@dataclass(frozen=True)
class ModelConfig:
    """重建模型需要的全部参数（03 §1：`config.json` 要能重建模型）。

    M3 的 `PanelNet` 是骨架，只用到 `d_model` 和 `dropout`；`d_col`、`kernel`、
    `n_layers`、`n_heads` 先按方案的签名留着，M4 实装按列时间编码和主干时直接用。
    """

    d_model: int = 32
    d_col: int = 8
    kernel: int = 3
    n_layers: int = 2
    n_heads: int = 2
    dropout: float = 0.0
    #: 分段线性嵌入的分段数（M4）。0 表示不用，M3 的骨架就是 0。
    n_bins: int = 0
    #: 按位置归一化向合并估计的收缩系数（方案 `PerPositionNormalizer`）。
    norm_shrink: float = 0.5
    #: 列轴分块数。读取器给出唯一一份切法，这里只记录用了几块（M4 的显存验收要它）。
    column_chunks: int = 1
    #: 任务头。M3 只有一个任务，M4 之后是多任务一个主干多个头。
    tasks: tuple[str, ...] = ()

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["tasks"] = list(self.tasks)
        return out

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "ModelConfig":
        known = {f for f in cls.__dataclass_fields__}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ConfigError(f"config.json 里有不认识的字段 {unknown}")
        payload = dict(d)
        if "tasks" in payload:
            payload["tasks"] = tuple(payload["tasks"])
        return cls(**payload)


@dataclass(frozen=True)
class TrainConfig:
    """训练流程参数。没有 `patience`：早停按 审视（二）去掉了。"""

    epochs: int = 6
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.0
    #: 从 `split = 'train'` 里按 `user_id` 的确定性哈希切出来的验证集占比
    #: （01 §8 规则 2 允许；用 `panel_io.hashing` 的 `val_split` 盐，不与阶梯共用）。
    val_fraction: float = 0.25
    #: 预训练读多少遍特征。0 表示不预训练。
    pretrain_epochs: int = 0
    #: `--init` 按哪些组继承（见 `PARAM_GROUPS`）。空表示全继承除 `norm` 以外的组。
    init_groups: tuple[str, ...] = ()
    #: 登记过的消融名，只进报告，不改代码路径。
    ablation: str | None = None

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["init_groups"] = list(self.init_groups)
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
    path = Path(model_dir) / CONFIG_FILE
    if not path.is_file():
        raise ConfigError(f"03 §1：{path} 不存在，重建不了模型")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ConfigError(f"{path} 的顶层必须是对象")
    return ModelConfig.from_json(payload.get("model", payload))
