"""M9 的隔离开发样本，只调用现有合成器与视图导出接口。

不接收原始业务数据、外部密钥或锚点。完整合成面板只给评测进程，
预定义的正反例从历史特征构造分数，不读取任何测试标签。
"""

import argparse
import json
from pathlib import Path
import secrets

from panel_io.synth import SynthConfig, make_panel
from panel_io.views import export_view


def _predictions(panel, dest: Path) -> None:
    # 合成器的信号源是有效周期第一列均值。用正序、常数、逆序形成不同噪声的对照。
    present = panel.features.loc[panel.features["present"] == 1]
    ranks = present.groupby("user_id")["c_000"].mean().rank(pct=True)
    users = panel.eval_users["churn"]["user_id"]
    scores = users.map(ranks)
    if scores.isna().any():
        raise ValueError("01§8：合成面板信号缺失")
    for name, choices in {"strong": (1, 1, 1), "flat": (0, 0, 0), "noisy": (1, 0, -1),
                          "future": (1, 1, 1)}.items():
        for seed, slope in zip((17, 29, 43), choices):
            root = dest / name / f"seed_{seed}"
            root.mkdir(parents=True, exist_ok=False)
            panel.eval_users["churn"].assign(churn=0.5 + slope * (scores - 0.5)).rename(
                columns={"user_id": "USER_ID"}).to_csv(root / "result_0.csv", index=False, float_format="%.6f")
            cutoff = 16 if name == "future" else 11
            report = {"data_usage": [{"panel": "synth/A00", "use": "norm_stats", "reads": "features",
                                      "cutoff": cutoff, "dataset": "synth"}]}
            (root / "train_report.json").write_text(json.dumps(report), encoding="utf-8")


def prepare(dest: Path, *, canary: bool = False, examples: bool = False) -> None:
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    if canary:
        panel = make_panel(SynthConfig(n_users=480, anchor="A01", feature_start=4,
                                      label_signal=1.0, seed=97))
        panel.write(dest / "panel")
        _predictions(panel, dest)
        invalid = panel.copy()
        invalid.meta_json.pop("backfilled")
        invalid.write(dest / "missing-backfill")
        return
    if examples:
        # 只给空跑的评测进程。不能生成可执行计划、签名密钥或启动器记录。
        for i in (1, 2):
            folder = dest / f"A0{i}"
            panel = make_panel(SynthConfig(n_users=480, anchor=folder.name, feature_start=i * 4,
                                           label_signal=1.0, seed=97 + i))
            panel.write(folder / "panel")
            _predictions(panel, folder)
        return
    for i in range(3):
        anchor = f"A0{i}"
        # 固定 A00 标签可用期为 15。A01、A02 的预测时点分别是 15、19。
        panel = make_panel(SynthConfig(n_users=480, anchor=anchor, feature_start=i * 4,
                                      label_signal=0.95, seed=120 + i))
        full = dest / "synthetic" / anchor
        panel.write(full)
        export_view(full, dest / "views" / anchor, training=i == 0)
    # 一次性本机测试密钥不出此目录，禁止把任何生产密钥用于开发演练。
    key = dest / "development.key"
    with key.open("xb") as fp:
        key.chmod(0o600)
        fp.write(secrets.token_bytes(32))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--out", type=Path)
    selection.add_argument("--check-cpu", action="store_true", help="03§4：检查模型实际会选择的设备")
    sample = parser.add_mutually_exclusive_group()
    sample.add_argument("--canary", action="store_true")
    sample.add_argument("--examples", action="store_true", help="M9：只构造两个开发期的固定算例")
    args = parser.parse_args(argv)
    if args.check_cpu:
        # 训练入口会自动优选加速器。在它触发自检或加载数据之前阻断 CPU 策略的隐性用卡。
        from model.loop import resolve_device

        if resolve_device(1).type != "cpu":
            parser.error("03§4.2：CPU 合成演练须使用纯 CPU 环境，当前模型会选用加速器")
        return
    prepare(args.out, canary=args.canary, examples=args.examples)


if __name__ == "__main__":
    main()
