"""03§4.2：用受控启动记录验证按阶段计费，确认空闲槽按完成事件补位。"""

from copy import deepcopy
from threading import Event, Lock
from types import SimpleNamespace

import pytest

from rsi import runner, schema


def example(tmp_path):
    work = tmp_path.resolve()
    runtime = SimpleNamespace(work=work, integrity={"status": "verified"})
    policy = dict(backend="npu", task="drop_50")
    plan = {"question": {"judge_anchors": ["example/J1", "example/J2"]}, "question_id": "plan-id"}
    job = dict(seed=17, max_hours=0.25)
    outcome = dict(code="DONE", predictions={}, launched=False, card_hours=0.0, uncertain=False)
    attempts = [("train", work / "model"), ("example/J1", work / "one"), ("example/J2", work / "two")]
    logs = []
    for i, (stage, _) in enumerate(attempts):
        log = dict(role="train" if not i else "predict", task="drop_50", seed=None if i else 17,
                   wall_seconds=36.0*(i+1), devices=1, card_hours=(i+1)/100, exit_code=0, run_id=f"example{i}",
                   mounts=[dict(panel=stage)], question_id="plan-id", integrity="verified", signature="示例",
                   parents=([dict(run_id="example0", record_sha256=schema.digest(logs[0]))] if i else []))
        if i:
            outcome["predictions"][f"J{i}"] = dict(run_id=log["run_id"], record_sha256=schema.digest(log))
        logs.append(log)
    return (runtime, policy, plan, job, attempts, outcome), logs


def prepare(params, logs):
    runtime, _, _, _, attempts, _ = params
    for (_, folder), log in zip(attempts, logs):
        schema.save(folder / "access_log.json", log)
        schema.save(runtime.work / "inputs/registry/runs" / (log["run_id"] + ".json"), log)


@pytest.mark.parametrize("device", ["npu", "cpu"])
def test_train_and_each_prediction(tmp_path, device):
    params, logs = example(tmp_path)
    params[1]["backend"] = device
    prepare(params, logs)
    runner._settle_usage(*params)
    outcome = params[-1]
    assert outcome["launched"] and not outcome["uncertain"] and outcome["code"] == "DONE"
    assert [c["stage"] for c in outcome["charges"]] == ["train", "example/J1", "example/J2"]
    assert outcome["card_hours"] == (0.06 if device == "npu" else 0)
    assert outcome["run_id"] == logs[0]["run_id"]


@pytest.mark.parametrize("index", [0, 1, 2])
def test_charge_including_failed_stage_only(tmp_path, index):
    params, logs = example(tmp_path)
    del params[4][index+1:]
    logs[index]["exit_code"] = 2
    params[-1]["code"] = "INFRA_ERROR"
    prepare(params, logs)
    runner._settle_usage(*params)
    outcome = params[-1]
    assert not outcome["uncertain"] and outcome["code"] == "INFRA_ERROR"
    assert outcome["launched"] and len(outcome["charges"]) == index+1
    assert outcome["card_hours"] == (0.01, 0.03, 0.06)[index]
    assert outcome["charges"][-1]["exit_code"] == 2


@pytest.mark.parametrize("index", [0, 1, 2])
def test_no_receipt_is_not_a_free_relaunch(tmp_path, index):
    params, logs = example(tmp_path)
    prepare(params, logs[:index])
    params[-1]["code"] = "TIMEOUT"
    runner._settle_usage(*params)
    outcome = params[-1]
    assert outcome["uncertain"] and outcome["code"] == "TIMEOUT" and outcome["launched"]
    assert outcome["card_hours"] == params[3]["max_hours"]


@pytest.mark.parametrize("bad", ["negative", "spoofed_cost", "missing_copy", "role", "seed", "question",
                                  "stage", "parent", "repeat", "copy", "signature", "device", "status",
                                  "mount", "task", "mutated_after_check", "short", "access", "projection"])
def test_reject_cost_for_another_run_or_wrong_time(tmp_path, bad):
    params, logs = example(tmp_path)
    outcome = params[-1]
    if bad == "negative":
        logs[1]["card_hours"] = -1
    elif bad == "spoofed_cost":
        logs[1]["card_hours"] = 0.0
    elif bad == "seed":
        logs[0]["seed"] = 29
    elif bad == "role":
        logs[1]["role"] = "train"
    elif bad == "device":
        logs[1]["devices"] = True
    elif bad == "task":
        logs[1]["task"] = "different"
    elif bad == "parent":
        logs[2]["parents"][0]["record_sha256"] = "a"*64
    elif bad == "repeat":
        logs[2] = deepcopy(logs[1])
    elif bad == "question":
        logs[1]["question_id"] = "other"
    elif bad == "signature":
        logs[2]["signature"] = ""
    elif bad == "mount":
        logs[1]["mounts"][0]["panel"] = "example/J2"
    elif bad == "status":
        logs[2]["exit_code"] = 1
    elif bad == "short":
        params[4].pop()
    elif bad == "access":
        logs[2]["integrity"] = "development"
    elif bad == "projection":
        outcome["predictions"]["J1"]["run_id"] = "unknown"
    prepare(params, logs)
    path = tmp_path / "inputs/registry/runs/example1.json"
    if bad == "missing_copy":
        path.unlink()
    elif bad == "copy":
        schema.save(path.resolve(), dict(logs[1], run_id="other"), replace=True)
    elif bad == "stage":
        params[4].reverse()
    elif bad == "mutated_after_check":
        for p in (path, tmp_path / "one/access_log.json"):
            schema.save(p.resolve(), dict(logs[1], signature="other"), replace=True)
    runner._settle_usage(*params)
    assert outcome["uncertain"] and outcome["launched"]
    assert outcome["code"] == "PREMISE_FAILED" and outcome["card_hours"] == params[3]["max_hours"]


def test_do_not_clip_observed_cost(tmp_path):
    params, logs = example(tmp_path)
    params[3]["max_hours"] = 0.05
    prepare(params, logs)
    runner._settle_usage(*params)
    assert params[-1]["code"] == "PREMISE_FAILED"
    assert not params[-1]["uncertain"] and params[-1]["card_hours"] == 0.06


def test_free_slot_takes_next_job_while_prior_slot_still_busy():
    third = Event()
    lock = Lock()
    active, taken = set(), {}

    def run(job, slot):
        with lock:
            assert slot not in active and job not in taken
            taken[job] = slot
            active.add(slot)
        if job == 0:
            assert third.wait(timeout=5)
        if job == 2:
            third.set()
        with lock:
            active.remove(slot)
        return f"code-{job}"

    result = runner._parallel(list(range(7)), [2, 5], run)
    assert result == [f"code-{j}" for j in range(7)]
    assert taken[2] == taken[1] == 5 and taken[0] == 2
    assert not active


@pytest.mark.parametrize("slots", [[], [True], [-1], [2, 2], [None, 2]])
def test_invalid_slots(slots):
    with pytest.raises(schema.Blocked):
        runner._parallel([1, 2], slots, lambda *_: pytest.fail("发出越界任务"))
