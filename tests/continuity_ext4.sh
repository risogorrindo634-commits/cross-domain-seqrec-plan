#!/usr/bin/env bash
# 03§4.2。仅在隔离验收机运行，参数为已有临时父目录、无特权 UID、GID 和验收解释器绝对路径。
# 从候选代码根目录执行。只操作本次新建的普通文件，测试代码以降权身份执行。
set -euo pipefail
[[ $# == 4 && $EUID == 0 && $2 =~ ^[1-9][0-9]*$ && $3 =~ ^[1-9][0-9]*$ && $4 == /* ]]
[[ -f tests/continuity_fixture.py && -d $1 && -x $4 ]]
unshare --mount --propagation private bash -se -- "$@" <<'ISOLATED'
set -euo pipefail
base=$(mktemp -d "$1/block.XXXXXXXX")
chmod 711 "$base"
mkdir "$base"/{src,dst}
uid=$2 gid=$3 python=$4
run_case(){
    setpriv --reuid="$uid" --regid="$gid" --clear-groups --no-new-privs env -i PATH=/usr/bin:/bin \
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$python" -IB - --out "$1" --stage "$2" <<'PY'
import sys
from pathlib import Path
sys.path[:0] = [str(Path.cwd()), str(Path.cwd()/"tests")]
from continuity_fixture import main
main()
PY
}
for point in intent chain snapshot; do
    echo "$point"
    truncate -s 32M "$base/$point"
    mkfs.ext4 -q -E lazy_itable_init=0,lazy_journal_init=0 "$base/$point"
    mount -o loop,nosuid,nodev,noexec "$base/$point" "$base/src"
    install -d -m700 -o "$uid" -g "$gid" "$base/src/run"
    rc=0
    run_case "$base/src/run" "$point" || rc=$?
    test "$rc" = 86
    # 在卸载原卷之前复制。仅允许副本回放日志，禁止在原卷上模拟修复。
    dd if="$base/$point" of="$base/$point.cut" bs=1M status=none
    umount "$base/src"
    dumpe2fs -h "$base/$point.cut" 2>/dev/null | grep -o needs_recovery
    mount -o loop,nosuid,nodev,noexec "$base/$point.cut" "$base/dst"
    run_case "$base/dst/run" verify
    umount "$base/dst"
    e2fsck -fn "$base/$point.cut"
    rm -- "$base/$point" "$base/$point.cut"
done
rmdir "$base"/{src,dst} "$base"
ISOLATED
