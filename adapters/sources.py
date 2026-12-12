"""两个数据集从哪里取、取哪些文件。

规模的选择见面板格式实验方案「契约硬约束清单」：01 §2 要求每个锚点 10 万到 500 万用户。

- **Yambda 取 `flat/500m`**：正好 100,000 个用户（数据卡的规模表），压在 01 §2 的下限上。
  50m 只有 1 万用户，低于下限；5b 是 100 万用户，原始文件约 40 GB，桥上用不着。
  方案「存储」一节按 1M 用户估的 73 GB 宽表，是按 5B 算的，500M 下要除以 10。
- **VK-LSVD 取 `subsamples/ur0.01`**：随机 1% 用户，100,000 人，4.08 亿条交互。

每份清单分「必需」和「可选」两组。可选的只有内容向量，它们只用来给内容簇占比列做聚类，
那是 M5/M7 的事；落地和出面板不需要它们，所以默认不下（Yambda 的嵌入单文件 13.8 GB）。

文件大小是 2026-12 从数据集页面上读到的，只用来在下载前估总量；**真正的校验用 Hugging Face
API 当场返回的大小和 sha256**，不用这里的数。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RemoteFile:
    """仓库里的一个文件。`approx_bytes` 只用于下载前的预估，不做校验。"""

    path: str
    approx_bytes: int
    optional: bool = False
    note: str = ""


@dataclass(frozen=True)
class DatasetSource:
    """一个数据集在 Hugging Face 上的位置和要取的文件。"""

    key: str  # 本仓里的数据集名，也是面板 meta 的 `dataset`
    repo_id: str
    license: str
    repo_type: str = "dataset"
    files: tuple[RemoteFile, ...] = field(default_factory=tuple)

    def selected(self, *, include_optional: bool) -> tuple[RemoteFile, ...]:
        return tuple(f for f in self.files if include_optional or not f.optional)


_GB = 1_000_000_000
_MB = 1_000_000

#: Yambda 只取 `multi_event.parquet`：它是五类事件按 (uid, timestamp) 合在一起的那一份，
#: 字段是 listens 和其他四类的并集，加一列 `event_type`。分开的五个文件内容完全重复，
#: 多下 3.8 GB 没有用处。
YAMBDA = DatasetSource(
    key="yambda",
    repo_id="yandex/yambda",
    repo_type="dataset",
    license="Apache-2.0",
    files=(
        RemoteFile("flat/500m/multi_event.parquet", int(3.84 * _GB), note="五类事件合一，约 4.8 亿行"),
        RemoteFile("embeddings.parquet", int(13.8 * _GB), optional=True, note="音频嵌入，只给内容簇用（M5）"),
    ),
)

#: VK-LSVD 的测试周没有公开（数据卡只有 train 0–24 和 validation 25），所以数据集周期号到 25 为止，
#: 和方案的锚点表一致。
VK_LSVD = DatasetSource(
    key="vk_lsvd",
    repo_id="deepvk/VK-LSVD",
    repo_type="dataset",
    license="Apache-2.0",
    files=tuple(
        [
            RemoteFile(f"subsamples/ur0.01/train/week_{i:02d}.parquet", 115 * _MB)
            for i in range(25)
        ]
        + [
            RemoteFile("subsamples/ur0.01/validation/week_25.parquet", 125 * _MB, note="第 25 周"),
            RemoteFile("metadata/items_metadata.parquet", 300 * _MB, note="author_id、duration；体积是估的"),
            RemoteFile("metadata/users_metadata.parquet", 100 * _MB, note="不进面板，见 adapters.vk_lsvd；体积是估的"),
            RemoteFile(
                "metadata/item_embeddings.npz",
                int(2.6 * _GB),
                optional=True,
                note="64 维 float16 内容向量，只给内容簇用（M7）；体积按 1963 万 × 64 × 2 字节估",
            ),
        ]
    ),
)

SOURCES: dict[str, DatasetSource] = {s.key: s for s in (YAMBDA, VK_LSVD)}


def get_source(key: str) -> DatasetSource:
    if key not in SOURCES:
        raise KeyError(f"不认识的数据集 {key!r}，只有 {sorted(SOURCES)}")
    return SOURCES[key]
