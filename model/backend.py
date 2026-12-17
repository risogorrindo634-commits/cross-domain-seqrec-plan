"""04 §2：只有单网路径加载 torch，避免与独立树对照在同一进程初始化两套并行运行库。"""


def resolve_device(devices):
    from model import loop

    return loop.resolve_device(devices)


def train_epochs(*args, **kwargs):
    from model import loop

    return loop.train_epochs(*args, **kwargs)
