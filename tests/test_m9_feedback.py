"""07§4.4：从外网汇总形成开发笔记，不把自报、口径变化或回传别名当成有效证据。"""

from copy import deepcopy
import os

import pytest

from rsi import notes, schema, study
from test_m9_projections import _study_params


def packet(graph):
    refs = {j["fingerprint"]: schema.digest(["run", j["fingerprint"]]) for j in graph["jobs"]}
    jobs = [dict(fingerprint=k, record_sha256=refs[k], exit_code=0,
                 card_hours=0 if j["backend"] == "cpu" else 0.01,
                 parent_sha256=refs[j["model"]] if j["model"] else None)
            for j in graph["jobs"] for k in (j["fingerprint"],)]
    comparisons = []
    for i, pair in enumerate(graph["comparisons"]):
        scores = {side: [refs[key] for key in pair["predictions"][side]] for side in ("candidate", "reference")}
        judgement = dict(expect="更高", verdict="证据不足", direction="证据不足", mean_d_auc=0.00012345,
                         mean_d_ap=-0.0004, n_pairs=3, delta=0.002, sigma0=0.001, threshold=0.003)
        comparisons.append(dict(request_sha256=pair["request_sha256"], result_sha256=schema.digest(["result", i]),
                                predictions=scores, judgement=judgement))
    c = graph["counts"]
    usage = dict(trials=c["npu_train"]+c["cpu_train"]+2, predictions=c["npu_predict"]+c["cpu_predict"],
                 queries=len(comparisons), pending=0, train_card_hours=c["npu_train"]*0.01+0.02,
                 predict_card_hours=c["npu_predict"]*0.01, other_trials=2, other_predictions=0,
                 other_queries=0, other_train_card_hours=0.02, other_predict_card_hours=0.0)
    return dict(jobs=jobs, comparisons=comparisons, usage=usage, schema_version="m9-feedback-v1", scope="synthetic",
                profile="external", env_id="c"*64, protected_sha256="f"*64, registration_sha256="8"*64,
                graph_sha256=graph["graph_sha256"], study_sha256=graph["study_sha256"], written="2026-12-17")


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    _, multi, reports = _study_params(tmp_path_factory.mktemp("study"))
    graph = study.build(**multi, reports=reports)
    return graph, packet(graph)


@pytest.fixture
def sample(original):
    return deepcopy(original)


def _paths(tmp_path, sample):
    base = tmp_path.resolve()
    graph_file, packet_file = base / "graph.json", base / "aggregate.json"
    schema.save(graph_file, sample[0])
    schema.save(packet_file, sample[1])
    return graph_file, packet_file, schema.file_hash(packet_file), base / "ledger"


@pytest.mark.parametrize("vq", [False, True])
def test_notes_have_six_sections_and_bind_unrounded_values(tmp_path, vq):
    single, multi, reports = _study_params(tmp_path)
    graph = study.build(**(multi if vq else single), reports=reports)
    data = packet(graph)
    if not vq:
        data["scope"] = "development"
    data["jobs"].reverse()
    data["comparisons"].reverse()
    args = _paths(tmp_path, (graph, data))
    ledger = args[-1]
    with pytest.raises(schema.Blocked):
        notes.stamp(*args, check_only=True)
    assert not ledger.exists()
    status = notes.stamp(*args)
    assert status == notes.stamp(*args, check_only=True) == notes.stamp(*args)
    assert not status["promoted"] and not status["registrable"] and not status["training_authorized"]
    assert status["status"] == "draft" and status["scope"] == data["scope"]
    assert status["comparisons"] == (20 if vq else 6)
    note = ledger / "notes" / (status["id"] + ".md")
    text = note.read_text()
    assert ("合成输入" in text) == vq
    assert [line for line in text.splitlines() if line.startswith("## ")] == [
        "## 问题", "## 结论", "## 现象", "## 假设与验证", "## 还不能说的", "## 下一步"]
    assert text.count("[+0.000123]") == text.count("[-0.000400]") == status["comparisons"]
    assert text.count("](r:comparisons/") == 2*status["comparisons"]
    assert schema.read(ledger / "views" / (status["id"]+".json")) == status
    assert all(schema.read(f)["judgement"]["mean_d_auc"] == 0.00012345
               for f in (ledger/"comparisons"/status["id"]).glob("*.json"))
    note.write_text(text.replace("+0.000123", "+0.200123"))
    for check_only in (True, False):
        with pytest.raises(schema.Blocked):
            notes.stamp(*args, check_only=check_only)


@pytest.mark.parametrize("issue", [
    "locked", "intranet", "extra", "extra_user", "future", "date", "origin", "pending", "trials", "cost",
    "fraction", "job", "miscount", "repeat", "lost", "prediction", "failure", "zero", "cpu", "parent",
    "reroute", "missing", "extra_key", "same_record", "dup_request", "wrong_seed", "score", "expect",
    "shape", "nonfinite", "unknown", "wrong_period", "expired", "promotion", "roster", "role", "cross", "scope",
])
def test_tampered_packet_or_rehashed_graph_rejected(sample, issue):
    graph, data = sample
    jobs = data["jobs"]
    edges = data["comparisons"]
    j = edges[0]["judgement"]
    if issue == "locked":
        data["scope"] = "locked"
    elif issue == "intranet":
        data["profile"] = "intranet"
    elif issue == "extra":
        data["info"] = "debug"
    elif issue == "extra_user":
        jobs[0]["user_id"] = "u"
    elif issue == "future":
        graph["comparisons"][0]["panel"] = "yambda_5b/A04"
    elif issue == "date":
        data["written"] = "2025-02-29"
    elif issue == "origin":
        data["registration_sha256"] = "not-a-hash"
    elif issue == "pending":
        data["usage"]["pending"] = 1
    elif issue == "trials":
        data["usage"]["trials"] -= 1
    elif issue == "cost":
        data["usage"]["train_card_hours"] = 0
    elif issue == "fraction":
        data["usage"]["other_trials"] = 2.
    elif issue == "job":
        jobs[0]["fingerprint"] = "3"*64
    elif issue == "miscount":
        jobs[0]["fingerprint"] = jobs[1]["fingerprint"]
    elif issue == "repeat":
        jobs[0]["record_sha256"] = jobs[1]["record_sha256"]
    elif issue == "lost":
        jobs.pop()
    elif issue == "prediction":
        jobs[-1]["parent_sha256"] = jobs[0]["record_sha256"]
    elif issue == "failure":
        jobs[0]["exit_code"] = 1
    elif issue == "zero":
        jobs[-1]["card_hours"] = 0
    elif issue == "cpu":
        jobs[0]["card_hours"] = 1
    elif issue == "parent":
        jobs[0]["parent_sha256"] = "0"*64
    elif issue == "reroute":
        edges[0]["predictions"]["candidate"] = edges[0]["predictions"]["reference"]
    elif issue == "missing":
        edges.pop()
    elif issue == "extra_key":
        j["labels"] = "raw"
    elif issue == "same_record":
        edges[0]["result_sha256"] = edges[1]["result_sha256"]
    elif issue == "dup_request":
        edges[0]["request_sha256"] = edges[1]["request_sha256"]
    elif issue == "wrong_seed":
        edges[0]["predictions"]["reference"].reverse()
    elif issue == "score":
        j["mean_d_auc"] = -1.01
    elif issue == "expect":
        j["expect"] = "不低于"
    elif issue == "shape":
        j["n_pairs"] = 2
    elif issue == "nonfinite":
        j["threshold"] = float("nan")
    elif issue == "unknown":
        j["verdict"] = "accepted"
    elif issue == "wrong_period":
        graph["comparisons"][0]["panel"] = graph["comparisons"][3]["panel"]
    elif issue == "expired":
        graph["max_card_hours"] = 0.01
    elif issue == "promotion":
        graph["promoted"] = True
    elif issue == "roster":
        graph["comparisons"][0]["eval_users_sha256"] = "7"*64
    elif issue == "role":
        graph["comparisons"][0]["factor"] = "same_input"
    elif issue == "cross":
        graph["comparisons"][0]["protocol"]["mode"] = "research"
    else:
        graph["projection_sha256"] = "0"*64
    graph["graph_sha256"] = data["graph_sha256"] = schema.digest(
        {k: v for k, v in graph.items() if k != "graph_sha256"})
    with pytest.raises((schema.Blocked, ValueError)):
        notes.verify(graph, data)


def test_cli_refuses_receipt_or_draft_tampering_and_links(tmp_path, sample):
    graph, report, sig, ledger = _paths(tmp_path, sample)
    argv = ["--graph", str(graph), "--packet", str(report), "--ledger-root", str(ledger), "--packet-sha256", sig]
    assert notes.main(argv[:-1] + ["0"*64]) == 2
    assert not ledger.exists()
    assert notes.main(argv) == notes.main(argv + ["--verify"]) == 0
    copied = next((ledger / "comparisons").rglob("*.json"))
    os.link(copied, tmp_path / "alias")
    assert notes.main(argv + ["--verify"]) == 2
    (tmp_path / "alias").unlink()
    bad = copied.parent/"extra"
    bad.touch()
    assert notes.main(argv) == 2
    bad.unlink()
    copied.unlink()
    assert notes.main(argv + ["--verify"]) == 2
    assert notes.main(argv) == 0
    report.write_bytes(report.read_bytes()+b"\n")
    assert notes.main(argv) == 2
