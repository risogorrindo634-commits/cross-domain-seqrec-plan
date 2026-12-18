"""00§5.2：真实 Git 合并树、离线受信投递和拒绝重放反例。"""

import hashlib
import os
from pathlib import Path
import subprocess

import pytest

from tools import release_gate as g


@pytest.fixture
def audit(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    repo = root/"repo"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-c", "user.name=Test", "-c", "user.email=test@invalid",
                                        *args], cwd=repo).decode().strip()

    git("init", "-q", "-b", "main")
    (repo/"model").mkdir()
    (repo/"model"/"net.py").write_text("a=1")
    git("add", ".")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    git("checkout", "-qb", "candidate")
    (repo/"launcher").mkdir()
    (repo/"launcher"/"revision.py").write_text('"""受保护版本"""\nREVISION = 1\n')
    git("add", ".")
    git("commit", "-qm", "change")
    head = git("rev-parse", "HEAD")
    git("checkout", "-q", "main")
    scope = dict(budget="demo", expires=4102444800, goal="a"*64, classes="b"*64,
                 data="c"*64, recipes="d"*64, environment="e"*64)
    policy = dict(**scope, maintainer=11, publisher=12, auditors=[13, 14],
                  source="refs/heads/candidate", target="refs/heads/main")
    evidence = {}
    (root/"tests").mkdir()
    for name in ("suite", "negative", "isolation", "ascend", "storage", "replay"):
        (root/"tests"/name).write_text(name)
        evidence[name] = hashlib.sha256(name.encode()).hexdigest()
    request = dict(**scope, base=base, candidate=head, author=15, revision=1, contract="1.2",
                   tree=git("merge-tree", "--write-tree", base, head), tests=g.fingerprint(evidence))
    result = g.inspect(repo, policy, request, evidence)
    decision = dict(result, policy=g.fingerprint(policy), verdict="pass")
    (root/result["request"]).mkdir()
    for name, value in (("policy", policy), ("request", request), ("evidence", evidence),
                        (result["request"]+"/decision", decision)):
        (root/(name+".json")).write_bytes(g.core_bytes(value))
    monkeypatch.setattr(g, "_trusted", lambda p: p.read_bytes())
    monkeypatch.setattr(g.os, "geteuid", lambda: 11)
    return root, repo, policy, request, evidence, git, decision


def test_actual_merge(audit, monkeypatch):
    root, repo, _, _, _, git, decision = audit
    case = root/decision["request"]
    real = Path.stat

    def stat(path, *a, **kw):
        st = real(path, *a, **kw)
        if path == case:
            from types import SimpleNamespace
            return SimpleNamespace(st_uid=0, st_mode=0o755)
        return st

    monkeypatch.setattr(Path, "stat", stat)
    receipt = g.gate(repo, root)
    (root/"before.json").write_bytes(g.core_bytes(receipt))
    git("merge", "--no-ff", "-qm", "merged", "candidate")
    merged = git("rev-parse", "HEAD")
    monkeypatch.setattr(os, "geteuid", lambda: 12)
    assert g.gate(repo, root, merged=merged) == receipt
    for path in (root/"before.json", case/"decision.json"):
        raw = path.read_bytes()
        path.write_text("{}")
        with pytest.raises(ValueError):
            g.gate(repo, root, merged=merged)
        path.write_bytes(raw)
    (case/"conflict").touch()
    with pytest.raises(ValueError):
        g.gate(repo, root, merged=merged)


@pytest.mark.parametrize("attack", ["stale", "self", "version", "tree", "evidence", "deadline", "mixed", "goal"])
def test_refuse(audit, attack):
    root, repo, policy, request, evidence, git, _ = audit
    if attack == "stale":
        git("commit", "--allow-empty", "-qm", "moved")
    if attack == "self":
        request["author"] = policy["auditors"][0]
    if attack == "tree":
        request["tree"] = "0"*40
    if attack == "version":
        request["revision"] = 3
    if attack == "evidence":
        evidence.pop("negative")
    if attack == "deadline":
        request["expires"] = 1
    if attack == "mixed":
        policy["ordinary"] = ["model/net.py"]
        request["kind"] = "ordinary"
    if attack == "goal":
        request["goal"] = "0"*64
    with pytest.raises(ValueError):
        g.inspect(repo, policy, request, evidence)
