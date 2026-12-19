"""00§4、02§6：账号分离的评测路径。只使用合成数据和测试密钥。"""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import struct
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from launcher import core, judge, round_jobs, round_service
from panel_io import integrity
from rsi import schema
from test_independent_service import prepared_service
from test_m9_development_views import TASK


def test_peer_identity(monkeypatch):
    monkeypatch.setattr(socket, "SO_PEERCRED", 17, raising=False)
    uid = os.geteuid()
    conn = NS(getsockopt=lambda *_: struct.pack("iII", 1, uid + 1, 9))
    judge._peer(conn, uid + 1)
    for bad in (0, uid, uid+2):
        with pytest.raises(core.LaunchError):
            judge._peer(conn, bad)


def test_execution_must_not_see_truth(prepared_service, monkeypatch):
    record, args, paths, _ = prepared_service
    monkeypatch.setattr(os, "access", lambda p, mode: p == paths["vault"] and mode == os.X_OK)
    with pytest.raises(schema.Blocked, match="可访问评测"):
        round_service._prepare(record, args)


def test_reject_changed_or_writable_prediction(tmp_path):
    path = tmp_path / "result_0.csv"
    path.write_bytes(b"USER_ID,drop_50\nu,0.5\n")
    with path.open("r+b") as fp, pytest.raises(core.LaunchError):
        judge._prediction(fp, schema.file_hash(path), TASK)
    with path.open("rb") as fp, pytest.raises(core.LaunchError):
        judge._prediction(fp, "0"*64, TASK)


def _signed_pair(ctx, root, row):
    """构造六条预测和父链，调用真实签名核对、读取记录校验与配对评测。"""
    seeds = [17, 29, 43]
    q = dict(panel="yambda_5b/J1", eval_users_sha256=row["eval_users_sha256"], predictions={},
             protocol=dict(view="oot", seeds=seeds, expect="更高", delta=0.002, n_boot=100, bootstrap_seed=0))
    jobs, records = {}, {}
    ids = pd.read_parquet(ctx.paths["views"] / "J1/eval_users/drop_50.parquet").user_id.tolist()
    reg = root / "registry" / core.RUNS_DIR
    mounts = core.panel_mounts(ctx.paths["views"] / "J1", "inference", task=TASK)
    previous = core.panel_mounts(ctx.paths["views"] / ctx.settings["catalog"]["views"][0]["anchor"], "train", task=TASK)

    def register(name, role, **data):
        log = dict(run_id=name, role=role, task=TASK, integrity="verified", env_id=ctx.record["env_id"],
                   exit_code=0, question_id=name, **data)
        log["signature"] = core.sign(log, ctx.key.read_bytes())
        schema.save(reg / (name+".json"), log)
        return log

    for i, side in enumerate(("candidate", "reference")):
        q["predictions"][side] = []
        for seed in seeds:
            key = side + str(seed)
            model = key + "_parent"
            q["predictions"][side].append(key)
            jobs[key] = dict(model=model, seed=seed)
            parent = register(model, "train", seed=seed, mounts=previous, artifacts={},
                              self_report=dict(checked=True, undeclared=[], not_mounted=[]))
            records[model] = parent, dict(data_usage=[])
            out = root / "outputs" / key
            out.mkdir(parents=True)
            pd.DataFrame(dict(USER_ID=ids, drop_50=[(n+seed+i) % 37 / 37 for n in range(len(ids))])).to_csv(
                out / "result_0.csv", index=False)
            log = register(key, "predict", artifacts=core.tree_digests(out), mounts=mounts,
                           inherited=[dict(run_id=model, mounts=previous)],
                           parents=[dict(run_id=model, record_sha256=core.record_digest(parent), artifacts={})])
            schema.save(out / core.ACCESS_LOG, log)
            records[key] = log, {}
    q["request_sha256"] = schema.digest(q)
    return q, jobs, records


def test_signed_query_over_local_socket(prepared_service, monkeypatch, tmp_path):
    record, args, paths, _ = prepared_service
    ctx = round_service._prepare(record, args)
    catalog = schema.read(paths["catalog"])
    query, jobs, records = _signed_pair(ctx, paths["state"], catalog["views"][-2])
    # 模拟正式发布状态与两个身份。两端通过实际 Unix 套接字传递只读描述符。
    monkeypatch.setattr(integrity, "require", lambda *a, **kw: NS(
        status="verified", env=NS(env_id=record["env_id"], profile="external"),
        contract=NS(version="1.4"), protected=NS(version=record["protected_version"])))
    real_hash = integrity.sha256_file
    monkeypatch.setattr(integrity, "sha256_file", lambda p: record["protected_sha256"]
                        if p.name == integrity.PROTECTED_SUMS else real_hash(p))
    monkeypatch.setattr(judge, "_peer", lambda *_: None)
    # 资源池按外层审批核对，目录清单也在该审批中冻结。
    template = dict(record, catalog_sha256=schema.file_hash(paths["catalog"]))
    campaign = dict(schema_version="m9-campaign-v2", paths=record["paths"], template=template)
    ctx.judge.approval = schema.digest(campaign)
    monkeypatch.chdir(tmp_path)
    ctx.judge.path = Path("local")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server, ThreadPoolExecutor(1) as pool:
        server.bind("local")
        server.listen()
        server.settimeout(8)

        def respond():
            with server.accept()[0] as conn:
                judge.serve_one(conn, 123, campaign, tmp_path)

        def call(fn, *args):
            future = pool.submit(respond)
            try:
                return fn(*args)
            finally:
                future.result()

        assert call(ctx.judge._call, dict(catalog=schema.digest(catalog), truth=record["truth_sha256"])) is True
        assert not list(tmp_path.glob("query-*.json"))
        result = call(round_jobs.evaluate, ctx, query, jobs, records)
        with pytest.raises(core.LaunchError, match="重复判定"):
            call(round_jobs.evaluate, ctx, query, jobs, records)
        receipt, = tmp_path.glob("query-*.json")
        assert schema.read(receipt)["request_sha256"] == query["request_sha256"]
    assert result["registrable"] and result["judgement"]["n_pairs"] == 3
    assert all(len(a["runs"]) == 3 for a in result["access"])
    changed = dict(campaign, template=dict(template, catalog_sha256="0"*64))
    with pytest.raises(core.LaunchError):
        judge.handle(changed, dict(approval=schema.digest(changed),
                     body=dict(catalog=schema.digest(catalog), truth=template["truth_sha256"])), [], tmp_path)
    # 调用者改掉已签的预测时，未连接评测端就拒绝。
    (paths["state"] / "outputs/candidate17/result_0.csv").write_text("changed")
    with pytest.raises(schema.Blocked, match="读取记录"):
        round_jobs.evaluate(ctx, query, jobs, records)
