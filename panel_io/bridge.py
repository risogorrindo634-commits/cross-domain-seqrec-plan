"""桥数据集的整人分片布局。特征读序和校验必须走同一份判定。"""

from panel_io.meta import PanelMeta

YAMBDA_LARGE = "yambda_5b"
YAMBDA_MEDIUM = "yambda_500m"
YAMBDA_EVENTS = (YAMBDA_MEDIUM, YAMBDA_LARGE)
VK_SAMPLE = "vk_ur01_eighth"
VK_CLUSTERS = "duration_clusters"
VK_CLUSTER_GROUP = "时长簇"


def requires_vk_canary(meta: PanelMeta) -> bool:
    """01 §3.1：改名仍需校验。仅凭一个通用词不能对其他领域套用 VK 的列号。"""
    return meta.dataset == VK_SAMPLE or (
        any(fit.name == VK_CLUSTERS for fit in meta.fitted)
        and any(col.group == VK_CLUSTER_GROUP for col in meta.columns)
    )


def uses_feature_parts(meta: PanelMeta) -> bool:
    """01 §6、03 §4.1：只给明确登记的整人分片布局启用流式读取。"""
    return meta.dataset in (YAMBDA_LARGE, YAMBDA_MEDIUM, VK_SAMPLE)


def training_order(meta: PanelMeta, requested: str) -> str:
    """03 §3：中等面板先前按整窗置乱，不能因为文件分片数不同改变训练样本顺序。"""
    if requested == "default" and uses_feature_parts(meta) and meta.dataset != YAMBDA_LARGE:
        return "global"
    return requested
