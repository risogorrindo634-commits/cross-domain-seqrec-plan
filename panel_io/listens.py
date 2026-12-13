"""收听事件列的固定布局，训练和准备端共用，避免曲目编码错位。"""

SLOTS = 12
BASE = 85
CHANNELS = 5
NUMERIC = BASE + CHANNELS * SLOTS
# 两个互素余数共同标识曲目。固定映射不使用未来曲目清单或频率。
MODULI = (65521, 65519)
CARDINALITIES = tuple(m for m in MODULI for _ in range(SLOTS))
