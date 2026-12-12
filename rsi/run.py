"""单域试验执行器。只消费冻结的配方，调用两个独立进程，不接触评测标签。"""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from adapters.layout import LAYOUTS, VK, check_clusters

TASK = "drop_50"
ARTIFACTS = (
    "train_report.json",
    "predict_report.json",
    "result_0.csv",
    "recipe.json",
    "config.json",
    "model.safetensors",
)
SEEDS = {"50m": [17], "500m": [17, 29, 43], "vk": [17, 29, 43]}
ARMS = {"linear": 0, "ple": 8}


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True))
    tmp.replace(path)


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def recipes(scale):
    return {
        arm: dict(
            name=arm,
            model=dict(
                input_layer="columns",
                n_bins=n,
                use_shortcut=True,
                d_model=32,
                d_col=8,
                n_heads=4,
                n_layers=2,
                enc_layers=1,
                dropout=0.0,
                column_chunks=1,
            ),
            train=dict(
                epochs=2 if scale == "50m" else 6,
                batch_size=256,
                lr=0.001,
                val_fraction=0.25,
                weight_decay=0.0001,
            ),
        )
        for arm, n in ARMS.items()
    }


def freeze(directory, plan):
    path = directory / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("06 §3：计划已冻结，拒绝更改")
    if not path.exists():
        atomic(path, plan)


def reserve(events, budget, max_runs):
    spent = sum(e.get("seconds", 0) for e in events)
    if len(events) >= max_runs or spent >= budget or any(e["state"] == "running" for e in events):
        raise RuntimeError("03 §4.2：次数、卡时不足或上次异常中断，请核对记录")
    return budget - spent


def verify_trial(event, plan, arm, seed, path):
    """重放也要核对完整文件清单。少一个摘要就不能当作已完成。"""
    if (
        event.get("state") != "done"
        or event.get("id") != digest([plan, arm, seed])
        or event.get("plan_sha") != digest(plan)
        or event.get("arm") != arm
        or event.get("seed") != seed
        or set(event.get("files", {})) != set(ARTIFACTS)
        or any(file_hash(path / k) != event["files"][k] for k in ARTIFACTS)
        or read(path / "recipe.json") != plan["recipes"][arm]
    ):
        raise RuntimeError("06 §3：执行记录、配方或文件不匹配，拒绝自动重试")


def train_pair(args):
    with exclusive(args.out):
        execute(args)


@contextmanager
def exclusive(root):
    """锁的寿命与调用一致，返回或失败均释放。"""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def execute(args):
    root = args.out
    seeds = SEEDS[args.scale]
    layout = LAYOUTS[args.scale]
    train_id, pred_id = layout.panel(2), layout.panel(3)
    for path, name, role in [(args.train, train_id, "train"), (args.predict, pred_id, "inference")]:
        receipt = read(path / "receipt.json")
        if receipt["validated"] != name or receipt["role"] != role:
            raise ValueError("01 §9：数据源、锚点或角色不符")
    if layout == VK:
        check_clusters([args.train, args.predict])
    plan = dict(
        question=layout.question,
        task=TASK,
        scale=args.scale,
        expect="更高",
        version=args.version,
        image=args.image,
        budget_seconds=args.budget,
        train_hash=file_hash(args.train / "receipt.json"),
        predict_hash=file_hash(args.predict / "receipt.json"),
        seeds=seeds,
        recipes=recipes(args.scale),
        max_runs=2 * len(seeds),
        lineage={"linear": None, "ple": "linear"},
        view="oot",
        n_boot=1000,
    )
    freeze(root, plan)
    ledger = root / "trials.json"
    events = read(ledger) if ledger.exists() else []
    for seed in seeds:
        for arm, recipe in plan["recipes"].items():
            action = digest([plan, arm, seed])
            dest = root / arm / f"seed_{seed}"
            old = [e for e in events if e["id"] == action]
            if old:
                if len(old) != 1:
                    raise RuntimeError("06 §3：同一配置与种子重复记账")
                verify_trial(old[0], plan, arm, seed, dest)
                continue
            if args.pilot and events:
                return
            remaining = reserve(events, args.budget, plan["max_runs"])
            dest.mkdir(parents=True, exist_ok=False)
            config = dest / "recipe.json"
            atomic(config, recipe)
            commands = [
                [
                    "train",
                    "--panel",
                    str(args.train),
                    "--task",
                    TASK,
                    "--seed",
                    str(seed),
                    "--recipe",
                    str(config),
                    "--out",
                    str(dest),
                ],
                [
                    "predict",
                    "--panel",
                    str(args.predict),
                    "--task",
                    TASK,
                    "--model",
                    str(dest),
                    "--out",
                    str(dest),
                ],
            ]
            event = dict(
                id=action,
                arm=arm,
                seed=seed,
                plan_sha=digest(plan),
                state="running",
                started=time.time(),
                commands=commands,
                disclosures=[],
            )
            events.append(event)
            atomic(ledger, events)
            start = time.monotonic()
            print("启动", arm, seed, flush=True)
            try:
                for command in commands:
                    with (dest / (command[0] + ".log")).open("w") as log:
                        subprocess.run(
                            [sys.executable, "-u", "-m", *command],
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            check=True,
                            timeout=remaining - (time.monotonic() - start),
                        )
                    if command[0] == "train" and read(dest / "train_report.json")["device"] != "npu:0":
                        raise RuntimeError("03 §2：未使用指定的昇腾设备")
                event["files"] = {k: file_hash(dest / k) for k in ARTIFACTS}
                event["state"] = "done"
            except BaseException as exc:
                event.update(state="failed", error=str(exc))
                raise
            finally:
                elapsed = time.monotonic() - start
                event.update(seconds=elapsed, card_hours=elapsed / 3600)
                atomic(ledger, events)
                print(arm, seed, event["state"], round(elapsed, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("train", "predict", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--scale", choices=tuple(SEEDS), required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--budget", type=int, required=True)
    p.add_argument("--pilot", action="store_true")
    train_pair(p.parse_args())
