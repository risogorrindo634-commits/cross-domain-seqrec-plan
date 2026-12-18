"""03§4.2、07§2.4：开发侧的追加事件流与谱系成本。正式登记目录对本模块不可见。

以一次落盘为一个事务，问题与谱系节点同时冻结，整卡预留另以单个事件提交，避免分散文件
在进程中断后只成功一半。损坏、截尾或未结算的启动不得自动当成一次新试验。
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime, timezone
import math
import fcntl
import os
from pathlib import Path
import uuid

from rsi import progress
from rsi.schema import Blocked, canonical, decode, digest, number, plain, read, require, save


CODES = frozenset({"DONE", "SCHEMA_INVALID", "POLICY_BLOCKED", "DUPLICATE", "BUDGET_EXCEEDED",
                   "RESOURCE_LIMIT_EXCEEDED", "OOM", "DIVERGED", "TIMEOUT", "REPRO_DRIFT",
                   "PREMISE_FAILED", "INFRA_ERROR"})
EVENTS = frozenset({"plan", "reserved", "started", "settled", "query", "comparison", "receipt",
                    "halt", "rejected", "canary", "dry_run"})
PLAN_FIELDS = ("card_id", "question_id", "lineage_id", "parents", "question", "question_sha256",
               "card_sha256", "train", "evaluation", "recipe_sha256", "control_sha256", "fingerprint", "manifest")


def plan_hash(row: dict) -> str:
    """冻结时与重放时只取同一组计划字段，事件头、运行编号与落盘时间另受事件链保护。"""
    return digest({k: row[k] for k in PLAN_FIELDS})


def _sound(ok):
    require(ok, "03§5.1：开发事件链、依赖关系或结算记录不完整，停止发新任务，交独立执行与评测服务核账", "PREMISE_FAILED")


def _check(row, state: dict) -> None:
    name = row["event"]
    _sound(name in EVENTS)
    if name == "canary":
        _sound(type(row["ok"]) is bool and row["ok"] == (row["code"] == "DONE"))
        if row["ok"]:
            _sound(row["checks_sha256"] == digest(row["checks"]))
    elif name == "plan":
        card = row["card_id"]
        _sound(card not in state["nodes"] and not set(row["parents"]) - state["nodes"])
        _sound(row["question_id"] not in state["questions"] and row["fingerprint"] not in state["prints"])
        _sound(row["question_sha256"] == digest(row["question"]) and row["plan_sha256"] == plan_hash(row))
        _sound(row["question"]["question_id"] == row["question_id"] and row["run_id"] not in state["runs"])
        _sound(row["manifest"]["policy_sha256"] == row["policy_sha256"])
        _sound(row["recipe_sha256"] == digest(row["manifest"]["candidate"])
               and row["control_sha256"] == digest(row["manifest"]["reference"]))
        state["plans"][card] = row
        state["runs"].add(row["run_id"])
        state["nodes"].add(card)
        state["questions"].add(row["question_id"])
        state["prints"].add(row["fingerprint"])
    elif name == "reserved":
        _sound(row["card_id"] in state["nodes"] and row["card_id"] not in state["queue"])
        plan = state["plans"][row["card_id"]]
        _sound(row["plan_sha256"] == plan["plan_sha256"] and row["round_id"] == plan["round_id"])
        expected = [(arm, seed) for arm in ("reference", "candidate") for seed in plan["manifest"]["seeds"]]
        _sound([(t["arm"], t["seed"]) for t in row["trials"]] == expected)
        state["queue"].add(row["card_id"])
        for trial in row["trials"]:
            key = trial["trial_id"]
            number(trial["max_hours"])
            _sound(key not in state["trials"])
            state["trials"][key] = (row["card_id"], "reserved")
            state["allocation"][key] = trial
    elif name in ("started", "settled"):
        key = row["trial_id"]
        card, phase = state["trials"][key]
        _sound(card == row["card_id"] and phase != "settled"
               and row["round_id"] == state["plans"][card]["round_id"])
        _sound(all(row[k] == state["allocation"][key][k] for k in ("seed", "arm")))
        if name == "started":
            _sound(phase == "reserved")
        else:
            _sound(row["code"] in CODES and type(row["launched"]) is bool)
            _sound(phase == "started" or not row["launched"])
            _sound(row["launched"] or (row["code"] != "DONE" and row["card_hours"] == 0))
            number(row["card_hours"])
            # 先前 CPU 演练不记录分期卡时。新 NPU 计费不允许只用训练回执替代整次结算。
            if row["launched"] and state["allocation"][key]["max_hours"] > 0 and not row.get("uncertain"):
                _sound("charges" in row)
            if "charges" in row:
                # 03§4.2：每次训练只算一次试验，推理逐期占卡。保留旧开发账本的重放能力。
                parts = row["charges"]
                expected = ["train", *state["plans"][card]["question"]["judge_anchors"]]
                _sound(isinstance(parts, list) and 0 < len(parts) <= len(expected)
                       and [p["stage"] for p in parts] == expected[:len(parts)]
                       and len({p["run_id"] for p in parts}) == len(parts)
                       and parts[0]["run_id"] == row["run_id"] and row["launched"])
                for p in parts:
                    _sound(type(p["exit_code"]) is int and p["run_id"] not in state["billed"])
                    state["billed"].add(p["run_id"])
                actual = round(math.fsum(number(p["card_hours"]) for p in parts), 9)
                _sound(actual == row["card_hours"] and not row["uncertain"])
                if row["code"] == "DONE":
                    _sound(len(parts) == len(expected) and all(p["exit_code"] == 0 for p in parts))
                    for p in parts[1:]:
                        prediction = row["predictions"][p["stage"].split("/")[1]]
                        _sound(prediction["run_id"] == p["run_id"]
                               and prediction["record_sha256"] == p["record_sha256"])
                    _sound(parts[0]["record_sha256"] == row["access_sha256"])
            if row["code"] != "DONE":
                state["failed"].add(card)
        state["trials"][key] = (card, name)
    elif name in ("query", "comparison", "receipt"):
        card = row["card_id"]
        _sound(card in state["queue"] and card not in state["done"])
        plan = state["plans"][card]
        _sound(row["round_id"] == plan["round_id"])
        _sound(all(c != card or phase == "settled" for c, phase in state["trials"].values()))
        if name == "receipt":
            _sound(row["code"] in CODES and row["run_id"] == plan["run_id"])
            if row["code"] == "DONE":
                _sound(card not in state["failed"] and all((card, p) in state["compared"]
                        for p in plan["question"]["judge_anchors"]))
            if "feedback" in row:
                # 04§4：汇总必须引用实际判定。篡改回执不能伪造通过或影响下一轮提议。
                outcomes = state["outcomes"].get(card, [])
                _sound(row["feedback"] == [item[1] for item in outcomes])
                if row["code"] == "DONE":
                    _sound([item[0] for item in outcomes] == plan["question"]["judge_anchors"]
                           and all(v in ("通过", "未通过", "证据不足") for v in row["feedback"]))
            state["done"].add(card)
        else:
            pair = (card, row["panel"])
            _sound(card not in state["failed"] and row["question_sha256"] == plan["question_sha256"]
                   and row["panel"] in plan["question"]["judge_anchors"])
            if name == "query":
                _sound(pair not in state["queries"])
                state["queries"].add(pair)
            else:
                _sound(pair in state["queries"] and pair not in state["compared"])
                state["compared"].add(pair)
                verdict = row.get("judgement", {}).get("verdict")
                state["outcomes"].setdefault(card, []).append((row["panel"], verdict))


def validate(rows: list[dict]) -> None:
    previous = None
    budgets, rounds = {}, {}
    state = {key: set() for key in ("nodes", "questions", "prints", "queue", "done", "runs", "queries",
                                    "compared", "failed", "billed")}
    state.update(trials={}, plans={}, allocation={}, outcomes={})
    for i, row in enumerate(rows, start=1):
        _sound(row["seq"] == i and row["prev_sha256"] == previous)
        previous = digest({k: v for k, v in row.items() if k != "sha256"})
        _sound(row["sha256"] == previous)
        # 03§4.2：预留和结算必须归到同一份额度，任意事件不能换预算或变更上限。
        binding = (row.get("budget_id"), row.get("budget_sha256"))
        _sound(("budget_id" in row) == ("budget_sha256" in row))
        _sound(rounds.setdefault(row["round_id"], binding) == binding)
        if "budget_id" in row:
            _sound(budgets.setdefault(binding[0], binding[1]) == binding[1])
        _check(row, state)


def ancestors(rows: list[dict], card_id: str) -> set[str]:
    by_id = {r["card_id"]: r["parents"] for r in rows if r["event"] == "plan"}
    visited, stack = set(), [card_id]
    while stack:
        node = stack.pop()
        if node not in visited:
            _sound(node in by_id)
            visited.add(node)
            stack.extend(by_id[node])
    return visited


def totals(rows, *, cards=None, round_id=None, budget_id=None):
    """以启动为单位。CPU 用时记录在每条事件中，不折成 NPU 卡时。"""
    pending = {}
    trials, hours, queries = 0, 0.0, 0
    for row in rows:
        if cards is not None and row.get("card_id") not in cards:
            continue
        if round_id is not None and row["round_id"] != round_id:
            continue
        if budget_id is not None and row.get("budget_id") != budget_id:
            continue
        if row["event"] == "reserved":
            pending.update({t["trial_id"]: t["max_hours"] for t in row["trials"]})
        if row["event"] == "settled":
            del pending[row["trial_id"]]
            trials += int(row["launched"])
            hours += row["card_hours"]
        if row["event"] == "query":
            queries += 1
    return {"launched_trials": trials, "card_hours": round(hours, 9), "queries": queries,
            "reserved_trials": len(pending), "reserved_hours": sum(pending.values())}


def budget_scope(policy) -> dict:
    """03§4.2@1.2：常设授权按预算编号跨轮、跨进程、跨版本合并计数，否则按本轮计数。"""
    budget = policy["budget"]
    return {"budget_id": budget["budget_id"]} if "budget_id" in budget else {"round_id": policy["round_id"]}


def spent(rows, policy):
    return totals(rows, **budget_scope(policy))


def remaining(rows, policy):
    """03§4.2：显示整个预算的余额，包括已预留但尚未结算的部分。"""
    cap = policy["budget"]
    used = spent(rows, policy)
    expiry = cap.get("expires_on")
    return {**budget_scope(policy), "expires_on": expiry,
            "expired": bool(expiry and datetime.now(timezone.utc).date() > date.fromisoformat(expiry)),
            "used": used,
            "remaining_trials": max(0, cap["max_trials"] - used["launched_trials"] - used["reserved_trials"]),
            "remaining_card_hours": max(0, round(cap["max_card_hours"] - used["card_hours"]
                                                  - used["reserved_hours"], 9))}


def outstanding(rows: list[dict]) -> set[str]:
    """最后一次训练已经结算、比较尚未入账时也属于在途，重启不得盲目再查一次。"""
    return ({r["card_id"] for r in rows if r["event"] == "reserved"}
            - {r["card_id"] for r in rows if r["event"] == "receipt"})


def halt_reason(rows, policy):
    gates = policy["gates"]
    history = []
    divergence = 0
    for row in rows:
        if row["event"] == "halt" or (row["event"] == "canary" and not row["ok"]):
            return row["code"]
        if row["event"] == "settled":
            if row["code"] in {"PREMISE_FAILED", "REPRO_DRIFT"} or row.get("uncertain"):
                return row["code"]
            if row["launched"]:
                history.append(row["code"])
                window = gates["infra_window"]
                if len(history) >= window and history[-window:].count("INFRA_ERROR") > window * gates["infra_fraction"]:
                    return "INFRA_ERROR"
        if row["event"] == "receipt":
            divergence = divergence + 1 if row.get("divergence") else 0
            if divergence >= gates["divergence_streak"]:
                return "PREMISE_FAILED"
    return None


class Journal:
    def __init__(self, runtime, policy):
        self.root = plain(runtime.ledger)
        self.policy = policy
        self.header = {**runtime.identity(), "round_id": policy["round_id"], "policy_sha256": digest(policy),
                       "scope": "development", "protocol": "00–05@1.3"}
        if "budget_id" in policy["budget"]:
            # 每条事件都带预算编号和预算内容摘要，跨轮合并时据此核对授权内容没被改过（03§4.2@1.2）。
            self.header.update(budget_id=policy["budget"]["budget_id"], budget_sha256=digest(policy["budget"]))
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.events = self.root / "events.jsonl"
        self.head = self.root / "head.json"

    @contextmanager
    def locked(self):
        with plain(self.root / ".ledger.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            rows = self._read()
            # 在任何写入之前检查，包括失败和金丝雀事件。错误申请不得污染仍有效的原预算。
            self._check_budget(rows)
            yield rows

    def _check_budget(self, rows):
        cap = self.policy["budget"]
        if "budget_id" in cap:
            require(self.header.get("budget_id") == cap["budget_id"]
                    and self.header.get("budget_sha256") == digest(cap)
                    and all(r.get("budget_sha256") == self.header["budget_sha256"]
                            for r in rows if r.get("budget_id") == cap["budget_id"]),
                    "03§4.2@1.2：授权内容在轮次之间被改动", "POLICY_BLOCKED")

    def _read(self):
        if not plain(self.events).exists():
            _sound(not self.head.exists())
            return []
        try:
            raw = self.events.read_bytes()
            _sound(raw.endswith(b"\n"))
            rows = [decode(line) for line in raw.splitlines()]
            validate(rows)
            _sound(read(self.head) == {"seq": len(rows), "sha256": rows[-1]["sha256"]})
            for row in rows:
                if row["round_id"] == self.header["round_id"]:
                    _sound(row["policy_sha256"] == self.header["policy_sha256"])
            return rows
        except (OSError, KeyError, TypeError, IndexError, ValueError) as exc:
            raise Blocked("03§5.1：日志损坏、策略漂移或提交中断，禁止自动重放", "PREMISE_FAILED") from exc

    def snapshot(self):
        with self.locked() as rows:
            return rows

    def _append(self, rows, event, **data):
        _sound(not data.keys() & (self.header.keys() | {"seq", "sha256", "event", "prev_sha256", "written_at"}))
        row = {**self.header, "seq": len(rows) + 1, "event": event, "prev_sha256": rows[-1]["sha256"] if rows else None,
               "written_at": datetime.now(timezone.utc).isoformat(), **data}
        row["sha256"] = digest(row)
        validate(rows + [row])
        with plain(self.events).open("ab") as fp:
            fp.write(canonical(row) + b"\n")
            fp.flush()
            os.fsync(fp.fileno())
        save(self.head, {"seq": row["seq"], "sha256": row["sha256"]}, replace=True)
        rows.append(row)
        return row

    def log(self, event, **data):
        with self.locked() as rows:
            return self._append(rows, event, **data)

    def ready(self, rows):
        code = halt_reason(rows, self.policy)
        if code:
            raise Blocked("00§2#7：该轮已停机，由独立执行与评测服务隔离和核账（00§4@1.2）", code)

    def check_expiry(self):
        """到期后不得从已预留的队列再发起训练，已启动的任务仍可结算（03§4.2）。"""
        cap = self.policy["budget"]
        if "budget_id" in cap:
            require(datetime.now(timezone.utc).date() <= date.fromisoformat(cap["expires_on"]),
                    "03§4.2@1.2：授权已到期，需研究负责人重新授权", "BUDGET_EXCEEDED")

    def capacity(self, rows) -> float:
        """提议前先查一次，预留时在写锁内重查，防止并发超额。"""
        cap = self.policy["budget"]
        size = 2 * len(self.policy["seeds"])
        # 超时上限是每个启动器进程的。每种子有一次训练及各判定期的一次独立推理。
        stages = 1 + len(self.policy["judge_anchors"])
        hours = stages * self.policy["limits"]["timeout_seconds"] / 3600 if self.policy["backend"] == "npu" else 0
        self._check_budget(rows)
        self.check_expiry()
        used = spent(rows, self.policy)
        n = used["launched_trials"] + used["reserved_trials"]
        h = used["card_hours"] + used["reserved_hours"]
        require(n + size <= cap["max_trials"] and h + hours * size <= cap["max_card_hours"]
                and n < cap["max_trials"] * cap["soft_fraction"]
                and (not hours or h < cap["max_card_hours"] * cap["soft_fraction"]),
                "03§4.2：本轮剩余额度不够整卡预留或已到收尾线", "BUDGET_EXCEEDED")
        return hours

    def freeze(self, plan):
        with self.locked() as rows:
            self.ready(rows)
            for row in rows:
                if row["event"] != "plan":
                    continue
                if row["fingerprint"] == plan["fingerprint"]:
                    if row["plan_sha256"] == plan["plan_sha256"] and not any(
                            r["event"] == "reserved" and r["card_id"] == row["card_id"] for r in rows):
                        return row
                    raise Blocked("07§3.6：与历史实验重复", "DUPLICATE", run_id=row["run_id"])
                require(row["question_id"] != plan["question_id"] and row["card_id"] != plan["card_id"],
                        "02§6：已冻结的问题或卡片不可改写", "POLICY_BLOCKED")
            progress.require_open(rows, self.policy, plan["parents"])
            return self._append(rows, "plan", run_id=uuid.uuid4().hex, **plan)

    def reserve(self, plan: dict, jobs: list[tuple[str, int]]):
        """一次性预留全卡，包含需重训的对照。多个宿主进程不能重领同一张卡。"""
        with self.locked() as rows:
            self.ready(rows)
            card = plan["card_id"]
            _sound(plan in rows and plan["event"] == "plan" and plan["round_id"] == self.header["round_id"])
            if any(r["event"] == "reserved" and r["card_id"] == card for r in rows):
                raise Blocked("07§2.4：已领取，仅允许查账", "DUPLICATE", run_id=plan["run_id"])
            require(any(r["event"] == "canary" and r["ok"] and r["round_id"] == plan["round_id"]
                        and r["delivered_source_sha256"] == self.header["delivered_source_sha256"] for r in rows),
                    "00§2#7：尚未通过本轮金丝雀", "PREMISE_FAILED")
            require(plan["question"]["judge_anchors"] == self.policy["judge_anchors"],
                    "03§4.2：预留的推理期与冻结问题不一致", "PREMISE_FAILED")
            require(jobs == [(a, s) for a in ("reference", "candidate") for s in self.policy["seeds"]],
                    "03§4.2：须预留双臂全部配对种子")
            require(not outstanding(rows), "07§2.4：须核清上张卡的回执后再申请整卡预留", "DUPLICATE")
            progress.require_open(rows, self.policy, plan["parents"])
            hours = self.capacity(rows)
            trials = [{"arm": arm, "seed": seed, "trial_id": uuid.uuid4().hex, "max_hours": hours}
                      for arm, seed in jobs]
            return self._append(rows, "reserved", card_id=card, trials=trials, plan_sha256=plan["plan_sha256"])
