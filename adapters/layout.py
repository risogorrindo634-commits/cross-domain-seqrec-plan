"""单域开发问题使用同一份锚点表，适配器、执行器和基线共享截止期。"""

from dataclasses import dataclass

from panel_io.bridge import VK_CLUSTERS, VK_SAMPLE, YAMBDA_LARGE, YAMBDA_MEDIUM


@dataclass(frozen=True)
class Layout:
    dataset: str
    question: str
    ends: tuple[int, int, int]
    prefix: str

    @property
    def anchors(self):
        return {f"{self.prefix}0{i}": end for i, end in enumerate(self.ends, 1)}

    def panel(self, number):
        return f"{self.dataset}/{self.prefix}0{number}"


VK = Layout(VK_SAMPLE, "VK-DROP-001", (11, 16, 21), "B")
LAYOUTS = {
    "50m": Layout("yambda_50m", "YAM-DROP-001", (11, 19, 27), "A"),
    "500m": Layout(YAMBDA_MEDIUM, "YAM-DROP-001", (11, 19, 27), "A"),
}
LAYOUTS["5b"] = Layout(YAMBDA_LARGE, "YAM-JOINT-02", (11, 19, 27), "A")
LAYOUTS["vk"] = VK

# 01 §2：同一任务最多六个锚点。三段补窗都在 A02 之前，最晚标签仍在第 23 周发布。
JOINT_ANCHORS = {"A01": 11, "R13": 13, "R15": 15, "R17": 17, "A02": 19, "A03": 27}


def check_clusters(paths):
    """B01、B02、B03 必须沿用同一份训练侧时长簇。"""
    from panel_io.meta import PanelMeta

    hashes = set()
    for path in paths:
        meta = PanelMeta.load(path)
        if meta.dataset != VK.dataset or len(meta.fitted) != 1:
            raise ValueError("01 §9：缺少 VK 时长簇登记")
        art = meta.fitted[0]
        if art.name != VK_CLUSTERS or art.max_period != 11 or not art.sha256:
            raise ValueError("01 §9：时长簇拟合期或摘要错误")
        hashes.add(art.sha256)
    if len(hashes) != 1:
        raise ValueError("01 §9：跨锚点簇定义改变")
