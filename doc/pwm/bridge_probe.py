"""03 §3、§4.1：用户状态演化的单卡算子反例。仅使用人工张量，不训练或访问数据。"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch

from doc.pwm.pilot import _geometry
from model.batch import TensorBatch
from model.config import parse_recipe
from model.loop import peak_memory, resolve_device
from model.net import PanelNet
from panel_io.meta import meta_fingerprint
from rsi import pwm_pilot
from rsi.schema import canonical, digest, require


def _batch(n, plan):
    """全缺席、隔期缺席和真实零值都放入人工样本，不填任何标签。"""
    p = plan.n_periods
    empty = torch.empty(n, p, 0)
    static = torch.empty(n, 0)
    x = torch.rand(n, p, plan.n_numeric)
    seen = torch.ones(n, p, 1)
    seen[0] = 0
    seen[1:4, ::2] = 0
    x[2, :, 0] = 0
    return TensorBatch(np.arange(n).astype(str), x * seen, empty.long(), empty, empty, seen,
                       static, static.long(), None, torch.ones(n))


def _gradients(net, batch):
    net.zero_grad(set_to_none=True)
    scores = net(batch)
    scores.mean().backward()
    grads = {k: v.grad.detach().cpu() for k, v in net.named_parameters() if v.grad is not None}
    require(scores.shape == (len(batch.user_id),) and torch.isfinite(scores).all().item()
            and grads and all(torch.isfinite(t).all().item() for t in grads.values()),
            "03 §3：人工样本的输出或梯度无效")
    return scores.detach().cpu(), grads


def _check(net, other, batch):
    """比较分块和非分块路径。用中间隐状态检查因果性，末端业务读出可读取全部历史。"""
    net.eval()
    other.eval()
    ref, grads = _gradients(net, batch)
    actual, changed = _gradients(other, batch)
    require(grads.keys() == changed.keys(), "03 §3：反向路径遗漏参数")
    dy = (ref - actual).abs().max().item()
    dg = max((g - changed[k]).abs().max().item() for k, g in grads.items() if g.numel())
    require(max(dy, dg) <= 1e-4, "03 §3：分块改变结果或梯度")
    split = batch.numeric.shape[1] // 2
    x = batch.numeric.detach().requires_grad_()
    states = net.body(net.input_stage(batch._replace(numeric=x)))
    future = x.detach().clone()
    future[:, split:] = 1 - future[:, split:]
    with torch.no_grad():
        altered = net.body(net.input_stage(batch._replace(numeric=future)))
    require(torch.equal(states[:, :split], altered[:, :split])
            and not torch.equal(states[:, split:], altered[:, split:]),
            "01 §9：未来值影响了前缀，或反例未扰动后缀")
    grad, = torch.autograd.grad(states[:, split - 1, 0].sum(), x)
    require(torch.isfinite(grad).all().item() and grad[:, split:].abs().max().item() == 0
            and grad[:, split - 1].abs().sum().item() > 0, "01 §9：未来梯度泄漏或当期无响应")
    # 单独看状态主体。真实配方的逐列卷积也能读取过去，不能对原始输入要求同期臂没有历史梯度。
    groups = net.input_stage(batch).detach().requires_grad_()
    final = net.body(groups)[:, -1, 0]
    gradient, = torch.autograd.grad(final.sum(), groups)
    history = gradient[:, :-1].abs().max().item()
    require(torch.isfinite(gradient).all().item() and (history == 0) == (net.cfg.pwm == "local")
            and gradient[:, -1].abs().max().item() > 0, "04 §2：状态主体的历史通路与配方不符")
    return dict(output_error=dy, gradient_error=dg, active_gradients=len(grads),
                future_gradient=0, prefix_unchanged=True, body_history_visible=history > 0)


def probe(directory, arm, *, grouping=False, windows=False, grid=False):
    """两条路径同一初始化、同一输入。计时不含初始化和向主机复制。"""
    # 04 §4：只接受所选计划内的状态模型。历史配方名称不能替代本轮实物。
    require(sum((windows, grouping, grid)) <= 1, "04 §4：一次只能检查一份计划")
    if grid:
        pair = pwm_pilot.grid_proposal(directory)["pair"]
    elif windows:
        pair = pwm_pilot.window_proposal(directory)["pair"]
    elif grouping:
        pair = pwm_pilot.grouping_proposal(directory)["pair"]
    else:
        pair = pwm_pilot.recipes(directory)
    require(arm in pair and arm not in pwm_pilot.BASELINES, "04 §4：所选方案中没有该状态模型")
    raw = pair[arm]
    cfg = parse_recipe(raw, path=None, tasks=("drop_50",))
    require(cfg.model.pwm in ("local", "factored"), "04 §2：只核对本轮状态模型")
    device = resolve_device(1)
    require(device.type == "npu" and torch.npu.device_count() == 1, "03 §4：须独占单张昇腾卡")
    torch.npu.set_device(0)
    metas, plan = _geometry()
    torch.manual_seed(17)
    net = PanelNet(cfg.model, meta_fingerprint(metas[0]), plan=plan)
    # 01 §9：新增投影按零初始化。合成反例单独激活它，否则未来泄漏的路径可能被零权重遮住。
    # 不保存人工权重，不进入真实训练、推理或登记。
    if net.mix.window is not None:
        with torch.no_grad():
            net.mix.window.weight.normal_(std=.12)
    ref = _batch(72, plan)
    ref = ref._replace(numeric=net.numeric_columns(ref.numeric))
    net.norm.fit_from_batches([ref])
    net.norm.fit_bins_from_batches([ref])
    batch = _batch(cfg.train.batch_size, plan)
    batch = TensorBatch(*(v.to(device) if torch.is_tensor(v) else v for v in batch))
    chunks = replace(cfg.model, column_chunks=8, recompute_chunks=True)
    other = PanelNet(chunks, meta_fingerprint(metas[0]), plan=plan)
    other.load_state_dict(net.state_dict())
    checks = _check(net.to(device), other.to(device), batch)
    del other
    net.zero_grad(set_to_none=True)
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats(device)
    torch.manual_seed(17)
    net.train()
    times = []
    for step in range(16):
        start = time.perf_counter()
        net.zero_grad(set_to_none=True)
        net(batch).mean().backward()
        torch.npu.synchronize()
        if step >= 4:
            times.append(time.perf_counter() - start)
    elapsed = median(times)
    peak = peak_memory(device)["peak_bytes"]
    require(peak and elapsed > 0, "03 §4：未取得有效计时或显存读数")
    forward = []
    net.eval()
    with torch.no_grad():
        for step in range(16):
            start = time.perf_counter()
            values = net(batch)
            torch.npu.synchronize()
            if step >= 4:
                forward.append(time.perf_counter() - start)
    require(torch.isfinite(values).all().item() and median(forward) > 0, "03 §4：前向检查失败")
    return dict(arm=arm, recipe_sha256=digest(raw), parameters=net.n_params, **checks,
                forward_rows_per_second=cfg.train.batch_size / median(forward),
                batch_size=cfg.train.batch_size, median_step_ms=1000 * elapsed, peak_bytes=peak,
                labels=0, optimizer_steps=0, registrable=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipes", type=Path, required=True)
    parser.add_argument("--arm", required=True, help="所选计划内的状态模型名称")
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--grid", action="store_true", help="核对分段刻度对照")
    version.add_argument("--windows", action="store_true", help="核对相邻分窗的对照")
    version.add_argument("--grouping", action="store_true", help="核对分组对照，默认核对第二轮")
    args = parser.parse_args()
    print(canonical(probe(args.recipes, args.arm, grouping=args.grouping,
                    windows=args.windows, grid=args.grid)).decode())
