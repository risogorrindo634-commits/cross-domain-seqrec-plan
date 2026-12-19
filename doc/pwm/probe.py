"""事后机制诊断。固定已核验的 CPU 合成权重，只测中间表示，不读取面板行或执行预测头。"""
from __future__ import annotations

import numpy as np
import torch

from model.batch import TensorBatch
from model.columns import ColumnPlan
from model.config import ModelConfig
from model.net import PanelNet, load_weights
from rsi import guard, pwm_report
from rsi.runner import location
from rsi.schema import TARGET_CONTRACT_SET, canonical, file_hash, read, require


def _bounds(model, inputs, users):
    """04 §4：按同一标度比较主路和末期捷径，不计算逐人分数。"""
    # 主路线性层引起的变化绝对值不大于权重和表示差的二范数之积。
    vector = users.double()
    main = (vector[1::2] - vector[::2]).norm(dim=1) * model.head.weight.double().norm()
    # 每一对只扰动一列。出席位与其余列相同，偏置在差值中抵消。
    last = model.normalized(inputs)[:, -1].double()
    change = last[1::2] - last[::2]
    require(torch.equal(change, torch.diag(change.diag())),
            "04 §4：捷径变化界要求每对只扰动对应的单个字段")
    direct = model.skip.weight[0, :3].double() * change.diag()
    return dict(main_upper=main.tolist(), direct=direct.tolist(),
                absolute_lower=(direct.abs() - main).clamp_min(0).tolist())


@torch.no_grad()
def _probe(folder, weight_hash):
    """02 §5、04 §4：人为给前三列各施加一次相同幅度的扰动，量化中间层响应。"""
    require(file_hash(folder / "model.safetensors") == weight_hash, "03 §1：合成权重摘要不符")
    config = read(folder / "config.json")
    plan = ColumnPlan.from_json(config["columns"])
    require(config["panel"] == "synth/A00" and config["task"] == "churn"
            and config["panel_contract_versions"] == {"synth/A00": "0.4"}
            and (plan.n_numeric, plan.n_periods, plan.n_enum, plan.n_hist) == (3, 12, 1, 1),
            "04 §4：仅支持合成演练的三列数值样例")
    model = PanelNet(ModelConfig.from_json(config["model"]), config["meta_fingerprint"], plan=plan).eval()
    load_weights(model, folder)
    require(model.skip is not None and model.head.out_features == 1
            and plan.numeric == model.enc.plan.numeric, "04 §4：诊断要求合成线性捷径和相同列映射")
    # 每套六条轨迹，每对只改一个字段。先固定末期，再分别测仅末期、全部时期。
    n, p = 6, 12

    def shifted(periods):
        values = model.norm.mean[None].repeat(n, 1, 1)
        for col in range(3):
            delta = 0.5 * model.norm.std[periods, col]
            values[col * 2, periods, col] -= delta
            values[col * 2 + 1, periods, col] += delta
        return values

    batch = TensorBatch(user_id=np.arange(n), numeric=shifted(slice(None, -1)),
                        enum=torch.tensor(plan.enum_n_values).expand(n, p, -1),
                        hist_value=torch.zeros(n, p, 1), hist_known=torch.zeros(n, p, 1),
                        present=torch.ones(n, p, 1), static_num=model.norm.static.mean.expand(n, -1),
                        static_enum=torch.tensor(plan.static_enum_n_values).expand(n, -1),
                        label=None, pad_mask=torch.ones(n))

    # 同一条信号在不同维数上的均方根响应只作诊断，不作为判定、预测或后续授权。
    def response(x):
        return (x[1::2] - x[::2]).square().flatten(1).mean(1).sqrt().tolist()

    columns = model.enc.tokens(batch, model.normalized(batch), model.norm.bins.edges, slice(0, 3))
    h = model.input_stage(batch)
    out = dict(columns=response(columns), mixed=response(h))
    hooks = []
    if model.cfg.pwm != "off":
        require(model.cfg.pwm == "factored" and model.cfg.n_layers == 1,
                "04 §4：只分析事先核对的单层分解状态模型")
        # 钩子仅读取原网络自然产生的中间输入，不写权重、标签、梯度或预测分数。
        def after_field(module, args):
            out["field"] = response(args[0])

        def after_bridge(module, args):
            values = args[0]
            out["bridge"] = response(values[:, :, -1] if model.cfg.pwm_state else values.mean(dim=2))

        def before_norm(module, args):
            out["before_norm"] = response(args[0])

        block = model.body.blocks[0]
        hooks.append(block.bridge.register_forward_pre_hook(after_field))
        hooks.append(block.ff.register_forward_pre_hook(after_bridge))
        hooks.append(model.body.final.register_forward_pre_hook(before_norm))
    try:
        out["states"] = response(model.body(h))
    finally:
        for hook in hooks:
            hook.remove()
    users = model.representation(batch)
    out["representation"] = response(users)
    out["changes"] = {"prefix": _bounds(model, batch, users)}
    for name, periods in (("anchor", slice(-1, None)), ("all_periods", slice(None))):
        extra = batch._replace(numeric=shifted(periods))
        out["changes"][name] = _bounds(model, extra, model.representation(extra))
    return out


def responses(runtime, report):
    """输入只来自已核实的合成摘要。第二卡候选只在权重与第一卡一致时省去重复观测。"""
    require(report["schema"] == "pwm-synthetic-v1" and report["contract_target"] == TARGET_CONTRACT_SET
            and report["panel_versions"] == ["0.4"] * 3 and not report["registrable"]
            and not report["promoted"] and not report["training_authorized"],
            "04 §4：只接受已复核的合成演练")
    # 本附录在研究侧运行。模型实现须与原演练一致，不在编排器中导入交付代码。
    for source in (runtime.code / "model").rglob("*.py"):
        require(file_hash(source) == file_hash(guard.SOURCE / source.relative_to(runtime.code)),
                "03 §1：诊断所用模型源码与演练不一致")
    first, second = report["cards"]

    def weights(card):
        return [v["weights_sha256"] for v in card["costs"]["candidate"]]

    require(weights(first) == weights(second), "03 §3：两次候选权重不同，不能合用机制诊断")
    results = {}
    other = "single" if second["factor"] == "pwm_groups" else "mean_state"
    for name, card, arm in (("smoke", first, "reference"), ("semantic", first, "candidate"),
                            (other, second, "reference")):
        outputs = []
        for entry in card["costs"][arm]:
            seed = entry["seed"]
            folder = location(runtime, {"card_id": card["card"]}, arm, seed)
            outputs.append(dict(seed=seed, **_probe(folder, entry["weights_sha256"])))
        results[name] = outputs
    return dict(observation="synthetic-activation-and-bounds-v1", registrable=False, results=results)


if __name__ == "__main__":
    print(canonical(responses(*pwm_report.load_verified(__doc__))).decode())
