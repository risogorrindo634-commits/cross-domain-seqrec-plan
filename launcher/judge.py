"""00§4、02§6：独立评测端。由开发会话起草，仅在本机受保护账号间交接。

执行端在登记查询后核验签名和父链。评测端只能从固定执行身份取得已核验的摘要和
只读预测文件描述符。真值路径来自本端核验的审批，不接受调用者指定的路径或命令。
"""

from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import stat
import struct
import sys
import time

from launcher import core, service


def _check(ok):
    if not ok:
        raise core.LaunchError("00§4、02§6：评测身份、授权、请求或预测绑定不符")


def _peer(conn, expected):
    # 目标机为 Linux。平台不能核对内核提供的对端身份时拒绝启动。
    _check(expected > 0 and expected != os.geteuid() and hasattr(socket, "SO_PEERCRED"))
    raw = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("iII"))
    _check(struct.unpack("iII", raw)[1] == expected)


def _receive(conn):
    # 描述符单独传递。控制信息只含规范 JSON，不解析可执行对象。
    with conn.makefile("rb") as fp:
        data = fp.readline(16 << 20)
    _check(data.endswith(b"\n"))
    result = json.loads(data)
    _check(core.canonical(result) + b"\n" == data)
    return result


class Client:
    def __init__(self, path, uid, approval, expires):
        self.path, self.uid, self.approval, self.expires = path, uid, approval, expires

    def _call(self, body, files=()):
        request = dict(approval=self.approval, body=body)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn, ExitStack() as stack:
            _check(self.expires > time.time())
            conn.settimeout(max(1, self.expires - time.time()))
            conn.connect(str(self.path))
            _peer(conn, self.uid)
            handles = [stack.enter_context(path.open("rb")).fileno() for path in files]
            if handles:
                _check(socket.send_fds(conn, [b"M"], handles) == 1)
            else:
                conn.sendall(b"M")
            conn.sendall(core.canonical(request) + b"\n")
            response = _receive(conn)
        _check(response.get("request") == core.record_digest(request) and response.get("ok") is True)
        return response["result"]

    def preflight(self, catalog, truth):
        from rsi.schema import Blocked
        try:
            _check(self._call(dict(catalog=core.record_digest(catalog), truth=truth)) is True)
        except (OSError, ValueError, core.LaunchError) as exc:
            raise Blocked("01§10：独立评测预检未通过", "PREMISE_FAILED") from exc

    def compare(self, question, sides, files):
        return self._call(dict(question=question, sides=sides), files)


def _prediction(fp, expected, task):
    from evaluator.predictions import _read_predictions
    info = os.fstat(fp.fileno())
    _check(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and fp.tell() == 0
           and fcntl.fcntl(fp, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY)
    _check(hashlib.file_digest(fp, "sha256").hexdigest() == expected)
    fp.seek(0)
    result = _read_predictions([fp], task, "已验签的预测")
    _check(info.st_ctime_ns == os.fstat(fp.fileno()).st_ctime_ns)
    return result


def _compare(paths, catalog, template, body, files, status):
    from evaluator.access import AccessReport
    from evaluator.compare import compare
    from evaluator.development_vault import validated
    from evaluator.premise import RunDir, parse_data_usage
    from evaluator.verdict import Expect
    from launcher.round_jobs import TASK
    from rsi.schema import plain

    q = body["question"]
    protocol = q["protocol"]
    row = next(r for r in catalog["views"][-2:] if "yambda_5b/" + r["anchor"] == q["panel"])
    anchor = row["anchor"]
    _check(q["eval_users_sha256"] == row["eval_users_sha256"] and protocol["view"] == "oot"
           and len(files) == 6 and len(set(protocol["seeds"])) == len(protocol["seeds"]) == 3)
    runs, access, predictions = [], [], []
    for i, side in enumerate(("candidate", "reference")):
        item = body["sides"][side]
        report = AccessReport(**item["access"])
        _check(report.side == side and report.verified and not report.failures
               and [r["question_id"] for r in report.runs] == q["predictions"][side]
               and [r["parent_seed"] for r in report.runs] == protocol["seeds"]
               and all(r["status"] == "verified" and r["integrity"] == "verified" for r in report.runs)
               and len(item["reports"]) == 3)
        usage = tuple(u for r in item["reports"] for u in parse_data_usage(r["data_usage"]))
        runs.append(RunDir(name=side, seeds=tuple(protocol["seeds"]), usage=usage))
        access.append(report)
        predictions.append([_prediction(fp, sha, TASK)
                            for fp, sha in zip(files[i*3:i*3+3], item["hashes"], strict=True)])
    # 文件和问题都核对后才解码标签。只返回唯一评测器的完整成功报告。
    meta, source = validated(plain(paths["truth"] / anchor), plain(paths["vault"] / anchor),
                             TASK, template["truth_sha256"][anchor], plain(paths["views"] / anchor),
                             row["view_sha256"], row["eval_users_sha256"])
    _check(meta.panel_id == q["panel"] and template["expires"] > time.time())
    value = compare(meta, source, *runs, task=TASK, view=protocol["view"], access=access,
                    candidate_predictions=predictions[0], reference_predictions=predictions[1],
                    expect=Expect(protocol["expect"], delta=protocol["delta"]), n_boot=protocol["n_boot"],
                    seed=protocol["bootstrap_seed"], integrity_status=status)
    _check(value.registrable and value.coverage.ok and len(value.pairs) == 3)
    return value.to_json()


def handle(record, request, files, directory):
    from launcher import round_jobs
    from panel_io import integrity
    from rsi.recorded import valid_hash
    from rsi.schema import plain, decode, save

    _check(not service.training_only(record))
    template = record.get("template", record)
    _check(request["approval"] == core.record_digest(record) and template["expires"] > time.time())
    paths = {k: plain(Path(record["paths"][k])) for k in ("truth", "vault", "views", "catalog")}
    _check(not any(os.access(p, os.W_OK) for p in paths.values()))
    _check(not os.access(record["paths"]["state"], os.X_OK))
    checked = integrity.require("evaluator", formal=True)
    _check(checked.status == "verified" and checked.env.env_id == template["env_id"]
           and checked.env.profile == "external" and checked.contract.version == integrity.TARGET_CONTRACT_SET
           and checked.protected.version == template["protected_version"]
           and integrity.sha256_file(integrity.repo_root() / integrity.PROTECTED_SUMS) == template["protected_sha256"])
    raw = paths["catalog"].read_bytes()
    if record["schema_version"] == "m9-campaign-v2":
        _check(hashlib.sha256(raw).hexdigest() == template["catalog_sha256"])
    catalog = decode(raw)
    body = request["body"]
    if not files:
        _check(body == dict(catalog=core.record_digest(catalog), truth=template["truth_sha256"]))
        round_jobs.preflight_inputs(paths, catalog["views"], template["truth_sha256"])
        return True
    # 03§1.1、§4.2：评测端独立计数。先落盘再读真值，中断也不能重查同一个问题。
    key = valid_hash(body["question"]["request_sha256"])
    path = directory / f"query-{key}.json"
    with core.locked_directory(directory) as fd:
        if os.path.lexists(path):
            raise core.LaunchError("03§1.1：评测查询已登记，拒绝重复判定")
        save(path, dict(approval=request["approval"], request_sha256=key, digest=core.record_digest(request)))
        os.fsync(fd)
    return _compare(paths, catalog, template, body, files, checked.status)


def serve_one(conn, uid, record, directory):
    with ExitStack() as stack:
        _peer(conn, uid)
        marker, fds, flags, _ = socket.recv_fds(conn, 1, 6)
        files = [stack.enter_context(os.fdopen(fd, "rb")) for fd in fds]
        _check(marker == b"M" and not flags & socket.MSG_CTRUNC and len(files) in (0, 6))
        request = _receive(conn)
        result = handle(record, request, files, directory)
        conn.sendall(core.canonical(dict(request=core.record_digest(request), ok=True, result=result)) + b"\n")


def main():
    parser = service.approval_parser(__doc__)
    parser.add_argument("--eval-socket", required=True, type=Path)
    parser.add_argument("--exec-uid", required=True, type=int)
    args = parser.parse_args()
    deadline = service.start_isolated(args.wait_seconds)
    _check(args.exec_uid > 0 and args.exec_uid not in (args.issuer_uid, os.geteuid()))
    service.wait_for(args.approval, deadline)
    service.wait_for(args.authority, deadline)
    record = service.approved(args.approval, args.authority, args.issuer_uid)
    _check(not service.training_only(record))
    if record["schema_version"] == "m9-campaign-v2":
        _check(record["workers"][0]["host"] == os.uname().nodename)
    service.load_planner(record)
    endpoint = args.eval_socket
    _check(endpoint == endpoint.resolve() and endpoint.parent.stat().st_uid == os.geteuid()
           and not endpoint.parent.stat().st_mode & 0o022 and hasattr(socket, "SO_PEERCRED"))
    expires = record.get("template", record)["expires"]
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(endpoint))
        try:
            server.listen()
            endpoint.chmod(0o660)
            while time.time() < expires:
                server.settimeout(max(1, expires - time.time()))
                try:
                    conn, _ = server.accept()
                except TimeoutError:
                    break
                with conn:
                    try:
                        conn.settimeout(max(1, expires - time.time()))
                        _check(service.approved(args.approval, args.authority, args.issuer_uid) == record)
                        serve_one(conn, args.exec_uid, record, endpoint.parent)
                    except Exception as error:
                        print(f"02§6：独立评测拒绝请求，{error}", file=sys.stderr)
        finally:
            endpoint.unlink(missing_ok=True)
    return 0
