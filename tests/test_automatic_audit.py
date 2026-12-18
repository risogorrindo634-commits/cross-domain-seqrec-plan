"""00§4、§5.2：复核身份、独立证据和版本绑定。所有接口均用合成记录。"""
import importlib.util
import io
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("audit", Path(__file__).parents[1] / ".github/audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
PR = ("92", "a"*40, "b"*40)
PASS = '{"verdict":"pass","summary":"独立反例通过"}'
OPEN = dict(state="open", draft=False, head=dict(sha=PR[2]), base=dict(ref="main", sha=PR[1]))


@pytest.mark.parametrize("level,report", [
    ("owner", PASS), ("version", PASS), ("error", PASS), ("rejected", PASS), ("protected", ""),
    ("protected", "{}"), ("protected", PASS.replace("pass", "reject")),
    ("protected", PASS.replace("pass", "insufficient")), ("protected", PASS.replace("独立反例通过", "")),
])
def test_fail_closed(level, report):
    assert not audit.decision(level, report, *PR)[0]


@pytest.mark.parametrize("change", [
    {"draft": True}, {"state": "closed"}, {"head": {"sha": "c"*40}},
    {"base": {"ref": "main", "sha": "c"*40}}, {"base": {"ref": "dev", "sha": PR[1]}},
])
def test_stale_never_posts(monkeypatch, change):
    def get(path, **kwargs):
        assert path == "pulls/92" and not kwargs
        return dict(OPEN, **change)
    monkeypatch.setattr(audit, "api", get)
    monkeypatch.setenv("LEVEL", "ordinary")
    monkeypatch.setenv("INSPECT", "success")
    with pytest.raises(SystemExit, match="原结论失效"):
        audit.publish(*PR)


def test_site_receipt(monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", "test/panel")
    valid = dict(repo="test/panel", pr=PR[0], base=PR[1], head=PR[2], success=True,
                 env_id="f"*64, evidence="https://example.org/receipt")
    for level, report in (("site", PASS), ("protected", PASS.replace("pass", "site"))):
        monkeypatch.setenv("SITE_RECEIPT", json.dumps(valid))
        assert audit.decision(level, report, *PR)[0]
        for change in (dict(repo="other/panel"), dict(pr="93"), dict(base="c"*40), dict(head="c"*40),
                       dict(success=False), dict(success=1), dict(env_id=""), dict(evidence="https://"), None):
            monkeypatch.setenv("SITE_RECEIPT", json.dumps(dict(valid, **change)) if change else "")
            assert audit.decision(level, report, *PR)[0] is None


@pytest.mark.parametrize("level,report,approved", [
    ("site", PASS, False), ("ordinary", "", True), ("protected", PASS, True), ("protected", "", False), ("owner", PASS, False),
])
def test_review_and_status(monkeypatch, level, report, approved):
    writes = []
    def request(path, **fields):
        if fields:
            writes.append((path, fields))
        return OPEN
    monkeypatch.setattr(audit, "api", request)
    for key, value in dict(INSPECT="success", LEVEL=level, REPORT=report, GITHUB_REPOSITORY="test/panel",
                           GITHUB_SERVER_URL="https://github.com", GITHUB_RUN_ID="4").items():
        monkeypatch.setenv(key, value)
    if approved:
        audit.publish(*PR)
    else:
        with pytest.raises(SystemExit):
            audit.publish(*PR)
    (review, body), (status, record) = writes
    assert review == "pulls/92/reviews" and body["commit_id"] == PR[2] and PR[1] in body["body"]
    assert (body["event"] == "APPROVE") == approved
    assert status == "statuses/"+PR[2] and (record["state"] == "success") == approved


@pytest.mark.parametrize("filename,bump,refused,expected", [
    ("launcher/judge.py", False, False, "site"), ("launcher/service.py", True, False, "version"),
    ("panel_io/meta.py", False, False, "protected"), ("launcher/intake.py", False, True, "rejected"),
])
def test_prepare_uses_trusted_scope(tmp_path, monkeypatch, filename, bump, refused, expected):
    scope = dict(level="protected", version_bump_missing=bump, files={filename: "protected"})
    monkeypatch.setattr(audit.sys, "stdin", io.StringIO(json.dumps(scope)))
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path/"output"))
    reviews = [dict(commit_id=PR[2] if refused else PR[1], state="CHANGES_REQUESTED")]
    monkeypatch.setattr(audit, "api", lambda path, **kw: reviews if kw.get("pages") else OPEN)
    audit.prepare(*PR)
    assert (tmp_path/"output").read_text().strip() == "level="+expected
