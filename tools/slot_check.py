"""03§4：资源管理端在独占租约签出前排除已有的昇腾隔离映射。该检查本身不授予独占权。"""

import argparse
from pathlib import Path


def eligible(proc, slot):
    """全机可见性与单独占用不同。拒绝状态异常、专属容器及已有的局部映射。"""
    current = None
    states = {}
    for line in (proc/"uda"/"udevice").read_text().splitlines():
        if line.startswith("udevid "):
            current = int(line.split()[1])
            states[current] = "status 'ready" in line
        if "has used by container" in line:
            if current is None:
                return False
            states[current] = False
    if not states.get(slot):
        return False
    nodes = (proc/"uda"/"namespace_node").read_text().strip().split("ns_id ")
    if len(nodes) < 2:
        return False
    host = False
    for node in nodes[1:]:
        lines = node.strip().splitlines()
        header = lines[0].split()
        count = int(header[header.index("dev_num")+1])
        ids = {int(row.split()[1]) for row in lines[2:] if row.strip()}
        if len(ids) != count or not ids.issubset(states):
            return False
        if header[header.index("root_tgid")+1] == "1":
            host = slot in ids
        elif slot in ids and (len(ids) < len(states) or header[header.index("identify")+1] != "0"):
            return False
    return host


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--proc", type=Path, required=True)
    parser.add_argument("--slot", type=int, required=True)
    args = parser.parse_args()
    return 0 if eligible(args.proc, args.slot) else 2


if __name__ == "__main__":
    raise SystemExit(main())
