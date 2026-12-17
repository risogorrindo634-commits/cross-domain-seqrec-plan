"""03 §4.2：一轮人工计划共用一个输出根，按实际启动计数，按候选的父链累计。

调度器在批次锁内短暂取得轮次锁。领取、结算时重放不同批次的记录，训练本身不持轮次锁。
单卡单进程的在途任务按冻结时限预留，失败照实结算。未填上限只登记，不作预算通过判定。
"""

import fcntl
import math
import re
import sys
from contextlib import contextmanager
from pathlib import Path

from m8_replay.run import atomic, digest, file_hash, read


def name_ok(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value) is not None


def number(value):
    return type(value) in (float, int) and 0 < value <= sys.float_info.max and math.isfinite(value)


def ancestry(plan):
    """从本候选沿父指针走到根。显式写 null 才表示没有父候选。"""
    if not isinstance(plan, dict) or set(plan) != {"round", "parents", "max_card_hours"}:
        raise ValueError("03 §4.2：预算计划必须包含轮次、父候选表和卡时上限")
    parents, ceiling = plan["parents"], plan["max_card_hours"]
    if not name_ok(plan["round"]) or (ceiling is not None and not number(ceiling)):
        raise ValueError("03 §4.2：轮次标识非法，或上限不是正的有限卡时或 null")
    if (
        not isinstance(parents, dict)
        or not parents
        or not all(map(name_ok, parents))
        or len({k.casefold() for k in parents}) != len(parents)
    ):
        raise ValueError("03 §4.2：候选短名须唯一、非空，不能只差大小写")
    result = {}
    for key in parents:
        chain = []
        current = key
        while current is not None:
            if not name_ok(current) or current not in parents or current in chain:
                raise ValueError("03 §4.2：候选的父链有环或父候选不存在")
            chain.append(current)
            current = parents[current]
        result[key] = chain
    return result


def summarize(chains, batches):
    """每个启动只在整轮计一次。各候选只累计自己和沿父指针可达的记录。"""
    own = {k: [] for k in chains}
    for runs, timeout in batches:
        for event in runs:
            state, arm = event["state"], event["arm"]
            if arm not in own or type(event.get("launched")) is not bool:
                raise ValueError("03 §4.2：未登记的候选或缺少启动标记")
            if state == "running":
                own[arm].append((int(event["launched"]), 0, timeout))
                continue
            if state not in ("done", "failed"):
                raise ValueError("03 §4.2：试验缺少明确的成功、失败或在途状态")
            if not event["launched"]:
                # 建目录失败也要有记录，但未发起 train 的准备失败不能算训练次数。
                if state != "failed" or event["seconds"] != 0 or event["card_hours"] != 0:
                    raise ValueError("03 §4.2：未启动的作业不能产生训练卡时")
                continue
            seconds = event["seconds"]
            if not number(seconds) or event["card_hours"] != seconds / 3600:
                raise ValueError("03 §4.2：单卡试验耗时和卡时不一致")
            own[arm].append((1, seconds, 0))

    def cost(keys):
        items = [e for k in keys for e in own[k]]
        return {
            "trials": sum(n for n, _, _ in items),
            "card_hours": math.fsum(s for _, s, _ in items) / 3600,
            "reserved_hours": math.fsum(t for _, _, t in items) / 3600,
        }

    totals = {}
    for k, chain in chains.items():
        lineage = cost(chain)
        totals[k] = {
            "parent": chain[1] if len(chain) > 1 else None,
            "own": cost([k]),
            "lineage": lineage,
            "requires_locked_anchor": lineage["trials"] > 50,
        }
    return {"total": cost(sorted(chains)), "candidates": totals}


def safe(root, *names):
    if root.is_symlink() or any((root / name).is_symlink() for name in names):
        raise ValueError("03 §1：轮次和批次记录不能指向符号链接")


class Budget:
    """批次目录各自保留计划与试验，轮次文件登记它们的摘要，拒绝漏记或修改历史。"""

    def __init__(self, root, plan, batch):
        self.root = Path(root)
        self.plan = plan
        self.chains = ancestry(plan)
        if not name_ok(batch):
            raise ValueError("03 §4.2：批次短名缺失或不合法")
        self.batch = batch
        self.index = self.root / "round.json"
        self.folder = self.root / "batches" / batch

    @contextmanager
    def locked(self):
        safe(self.root, "batches", "round.json", "round.tmp", ".round.lock")
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / ".round.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            safe(self.root / "batches", self.batch)
            if (self.root / "plan.json").exists() or (self.root / "trials.json").exists():
                raise ValueError("03 §4.2：轮次输出根不能与独立批次目录混用")
            if self.index.exists():
                state = read(self.index)
                if state["plan"] != self.plan:
                    raise ValueError("03 §4.2：整轮预算或父候选已冻结")
            else:
                folders = self.root / "batches"
                if folders.exists() and any(folders.iterdir()):
                    raise RuntimeError("03 §4.2：已有批次但缺少轮次记录，不得重置预算")
                state = {"plan": self.plan, "batches": {}, "summary": summarize(self.chains, [])}
                atomic(self.index, state)
            yield state

    def _replay(self, state):
        records, recipes = {}, {}
        base = self.root / "batches"
        if base.exists():
            # 写完新批次但未能提交轮次时不能让下一批跳过这笔成本。
            for folder in base.iterdir():
                safe(folder, "trials.json")
                if (folder / "trials.json").exists() and folder.name not in state["batches"]:
                    raise RuntimeError("03 §4.2：发现未计入整轮的批次记录，请核查上次中断")

        for name, stamp in state["batches"].items():
            if not name_ok(name):
                raise ValueError("03 §4.2：轮次内的批次名称不合法")
            folder = self.root / "batches" / name
            safe(folder, "plan.json", "trials.json")
            plan_file, log = folder / "plan.json", folder / "trials.json"
            if (
                not plan_file.is_file()
                or not log.is_file()
                or stamp != [file_hash(plan_file), file_hash(log)]
            ):
                raise RuntimeError("03 §4.2、07§3：批次记录与轮次摘要不符，请核查中断或文件变化")
            plan = read(plan_file)
            if plan.get("round") != digest(self.plan) or plan.get("batch") != name:
                raise ValueError("03 §4.2：批次与轮次计划不匹配")
            self._candidates(recipes, plan)
            records[name] = (read(log), plan["timeout"])
        if state["summary"] != summarize(self.chains, records.values()):
            raise RuntimeError("03 §4.2：整轮或谱系累计值无法由原始记录复现")
        return records, recipes

    def _candidates(self, recipes, plan):
        for name, spec in plan["recipes"].items():
            signature = digest([plan["task"], plan["source"], spec["config"]["sha256"]])
            if name not in self.chains or recipes.setdefault(name, signature) != signature:
                raise ValueError("03 §4.2：候选未登记或同一候选的配方、任务、代码发生变化")

    def prepare(self, plan):
        with self.locked() as state:
            _, recipes = self._replay(state)
            self._candidates(recipes, plan)
            if self.batch not in state["batches"]:
                if self.batch.casefold() in {k.casefold() for k in state["batches"]}:
                    raise ValueError("03 §4.2：批次名不能只差大小写")
                if (self.folder / "trials.json").exists():
                    raise RuntimeError("03 §4.2：发现未计入整轮预算的既有批次")
        plan.update(round=digest(self.plan), batch=self.batch)

    def write(self, plan, events, *, claim=False):
        """领取之前预留一张卡的时限。并发批次不能同时花掉同一份余额。"""
        with self.locked() as state:
            records, recipes = self._replay(state)
            self._candidates(recipes, plan)
            folder = self.folder
            safe(folder, "plan.json", "trials.json", "trials.tmp")
            plan_file, log = folder / "plan.json", folder / "trials.json"
            if read(plan_file) != plan:
                raise RuntimeError("07§3：执行期间批次计划被修改")
            if self.batch not in records and log.exists():
                raise RuntimeError("03 §4.2：已有调用未登记，拒绝重新计费")
            records[self.batch] = (events, plan["timeout"])
            summary = summarize(self.chains, records.values())
            current = summary["total"]
            ceiling = self.plan["max_card_hours"]
            if (
                claim
                and ceiling is not None
                and current["card_hours"] + current["reserved_hours"] > ceiling
            ):
                raise RuntimeError("03 §4.2：剩余卡时不足以预留本次冻结时限，停止发放新任务")
            # 批次文件先落盘。若写轮次文件时中断，下一次核对摘要停下，不能把缺失部分当作零成本。
            atomic(log, events)
            state["batches"][self.batch] = [file_hash(plan_file), file_hash(log)]
            state["summary"] = summary
            atomic(self.index, state)
