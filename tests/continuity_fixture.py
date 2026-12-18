"""03§4.2：仅在隔离的临时验收目录演练中断与切换。没有正式审批、数据或训练入口。"""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

from launcher import campaign
from launcher.mandate import binding, sha
from rsi.schema import digest, read, require, save
from tools.mandate import apply


def example(version="A", prior=None):
    totals = prior or dict(trials=0, rounds=0, queries=0, card_hours=0)
    return dict(schema_version="m9-campaign-v2", version=version,
                budget=dict(budget_id="synthetic", goal_sha256="a"*64, classes_sha256="b"*64,
                            rounds=3, trials=90, card_hours=3, cards=1,
                            **{"prior_"+k: v for k, v in totals.items()}),
                template=dict(expires=4102444800, truth_sha256={}, catalog_sha256="c"*64),
                workers=[dict(host="fixture", slot=6)])


def change(directory, record, action, closing=None, *, stage=False):
    directory.mkdir(mode=0o755, exist_ok=True)
    path = directory/"active"
    previous = read(path) if path.exists() else None
    instruction = dict(authorization=sha(record), action=action, scope=binding(record),
                       previous=sha(previous), receipt=sha(closing))
    return apply(directory, record, instruction, closing, stage=stage)


def setup(root, record, create=False):
    base = root/record["version"]
    paths = {k: base/k for k in ("state", "inbox", "work")}
    key = base/"key"
    if create:
        base.mkdir(mode=0o700)
        for path in paths.values():
            path.mkdir(mode=0o700)
        key.write_bytes(os.urandom(32))
        key.chmod(0o600)
    paths["code"] = Path(campaign.__file__).resolve().parents[1]
    job = dict(role="train", model=None, backend="npu", fingerprint=digest(record))
    graph = dict(jobs=[job], comparisons=[], graph_sha256=digest(job), max_card_hours=1)
    return SimpleNamespace(paths=paths, key=key, permit=dict(authorization_sha256=sha(record)), tune=graph,
                           worker=record["workers"][0], backend="npu", ticket=digest([record, "test"]),
                           record=dict(site=dict(seconds=120), expires=record["template"]["expires"]),
                           budget=record["budget"])


def charge(ctx, book):
    reservation = campaign.claim(ctx, book)
    campaign.settle(ctx, book, reservation, dict(card_hours=.01, exit_code=0))
    book["queries"] += 2


def stop_at(stage, original, hold):
    """只中断本次合成写入。由外部虚拟机管理器切断验收机时，先等待宿主确认故障点。"""
    def interrupt(*args, **kwargs):
        if stage != "chain":
            original(*args, **kwargs)
        if hold:
            import time
            print("POWER_CUT_READY", stage, flush=True)
            time.sleep(180)
            raise TimeoutError("03§4.2：未在窗口内触发验收机强停")
        os._exit(86)
    return interrupt


def crash(root, stage, hold=False):
    from launcher import checkpoint
    ctx = setup(root, example(), create=True)
    with campaign.ledger(ctx, single=True) as (book, commit):
        commit()
        charge(ctx, book)
        if stage == "intent":
            checkpoint.prepare = stop_at(stage, checkpoint.prepare, hold)
        elif stage == "chain":
            campaign.save = stop_at(stage, campaign.save, hold)
        elif stage == "snapshot":
            campaign.save = stop_at(stage, campaign.save, hold)
        else:
            raise ValueError("03§4.2：未知中断位置")
        commit()


def verify(root):
    ctx = setup(root, example())
    for _ in range(2):
        with campaign.ledger(ctx, single=True) as (book, commit):
            require(book["trials"] == 1 and book["hours"] == .01 and book["queries"] == 2
                    and len(book["done"]) == 1 and not book["pending"], "03§4.2：结算丢失或重复")
            commit()
    require(len((ctx.paths["state"]/"campaign.lock").read_bytes().splitlines()) == 2,
            "03§4.2：重启重复追加")
    print("RECOVERED", book["trials"], book["hours"], book["queries"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=("intent", "chain", "snapshot", "verify"))
    parser.add_argument("--hold", action="store_true")
    args = parser.parse_args()
    if args.stage == "verify":
        verify(args.out.resolve())
    else:
        crash(args.out.resolve(), args.stage, args.hold)


if __name__ == "__main__":
    main()
