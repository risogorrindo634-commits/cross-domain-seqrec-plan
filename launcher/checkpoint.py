"""03§4.2：单写者预算的前滚恢复。只修复可由原始签名逐字节证明的中断。"""

import hmac
import os

from launcher import core
from rsi.schema import canonical, digest, read, require, save


def sync_dir(directory):
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def prepare(path, handle, event, doc, previous, secret):
    """先持久化完整写入意图。预算提交成功前不发布任何派单。"""
    tmp = path.with_suffix(".next")
    require(not os.path.lexists(tmp), "03§4.2：有未完成的预算写入，拒绝覆盖")
    intent = dict(offset=handle.tell(), previous=previous, event=event, snapshot=doc)
    intent["signature"] = core.sign(intent, secret)
    save(tmp, intent, replace=True)
    sync_dir(path.parent)


def finish(path):
    sync_dir(path.parent)
    path.with_suffix(".next").unlink()
    sync_dir(path.parent)


def recover(path, handle, approval, secret):
    tmp = path.with_suffix(".next")
    if not os.path.lexists(tmp):
        return
    intent = read(tmp)
    require(hmac.compare_digest(intent["signature"], core.sign(intent, secret)),
            "03§4.2：前滚记录签名不符")
    doc, event, offset = intent["snapshot"], intent["event"], intent["offset"]
    require(doc["approval"] == approval and event["snapshot"] == digest(doc)
            and doc["signature"] == core.sign(doc, secret) and event["signature"] == core.sign(event, secret),
            "03§4.2：不能跨授权恢复")
    prior = digest(read(path)) if path.exists() else None
    handle.seek(offset)
    suffix = handle.read()
    raw = canonical(event)+b"\n"
    require(handle.tell() == os.fstat(handle.fileno()).st_size and raw.startswith(suffix)
            and (prior == intent["previous"] or (prior == digest(doc) and suffix == raw)),
            "03§4.2：历史或快照冲突，禁止自动覆盖")
    # 调用方先校验截至 offset 的完整前缀，再由这里补齐缺失的字节。
    handle.write(raw[len(suffix):])
    handle.flush()
    os.fsync(handle)
    save(path, doc, replace=True)
    finish(path)
