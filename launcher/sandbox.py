"""03§1.1：正式服务的单任务 Linux 隔离。没有隔离器时禁止回退为普通子进程。"""

from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

from launcher.core import LaunchError, canonical
from panel_io.integrity import sha256_file


class ProbeError(LaunchError):
    """03§1.1、§4：只把失败类别交给调度方，详细原因留在独立端。"""

    def __init__(self, message, code="INFRA_ERROR"):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Sandbox:
    site: dict
    devices: int
    seconds: int
    expires: int

    def command(self, cmd, req, root):
        if type(self.devices) is not int or self.devices not in (0, 1):
            raise LaunchError("03§1.1：首轮仅支持无卡或单卡任务")
        exe = Path(self.site["bwrap"])
        if sha256_file(exe) != self.site["bwrap_sha256"]:
            raise LaunchError("00§5.1：隔离程序与批准版本不符")
        args = [str(exe), "--unshare-all", "--die-with-parent", "--new-session",
                "--cap-drop", "ALL", "--dev", self.site["dev"], "--proc", self.site["proc"]]
        for k, v in self.site["env"].items():
            if k not in {"PATH", "LD_LIBRARY_PATH", "ASCEND_HOME_PATH", "ASCEND_OPP_PATH",
                         "ASCEND_AICPU_PATH", "ASCEND_TOOLKIT_HOME", "OMP_NUM_THREADS"}:
                raise LaunchError("03§1：隔离环境字段未获准")
            args.extend(["--setenv", k, v])
        # 03§1.1：隔离视图没有系统账号表。给 PyTorch 缓存固定的非敏感用户名，
        # 避免 getpass.getuser() 查询宿主账号；不接受调用方覆盖或挂载账号表。
        args.extend(["--setenv", "USER", "m9-worker"])
        for name in ("HOME", "TMPDIR"):
            args.extend(["--setenv", name, str(req.out)])
        if self.devices:
            slot = str(self.site["slot"])
            # 03§1.1：仅绑定获准的物理节点。单卡挂载命名空间内驱动将其编号为逻辑 0。
            # 再按物理号过滤会隐藏非零卡。部署时须实测逻辑卡与物理节点的对应关系。
            args.extend(["--setenv", "ASCEND_RT_VISIBLE_DEVICES", "0"])
            for name in ("davinci" + slot, "davinci_manager", "devmm_svm", "hisi_hdc"):
                node = str(Path(self.site["dev"]) / name)
                args.extend(["--dev-bind", node, node])
        for path in [*self.site["runtime"], root, *req.panels, req.recipe, req.model]:
            if path is not None:
                args.extend(["--ro-bind", str(path), str(path)])
        return [*args, "--bind", str(req.out), str(req.out), "--chdir", str(req.out), "--", *cmd]

    def run(self, cmd, req, root):
        argv = self.command(cmd, req, root)
        timeout = min(self.seconds, self.expires - time.time())
        if timeout <= 0:
            raise LaunchError("03§4：隔离准备期间审批已到期")
        try:
            # 03§1.1：在创建隔离器进程时清空环境，兼容没有 --clearenv 的 bubblewrap 0.4。
            # 仅允许上面显式构造的 --setenv。绝不先继承宿主变量再由子进程清理。
            return subprocess.run(argv, env={}, close_fds=True, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            # 让启动器正常结算失败试验并封存。隔离器退出时内层 PID 命名空间一并销毁。
            return subprocess.CompletedProcess(argv, 124)

    def probe(self, root, scratch, *, npu, cann):
        """03§1.1、§2：复用正式挂载与超时，只有临时输出可写，不带视图、权重或凭据。"""
        slot = self.site["slot"] if self.devices else None
        if self.devices and (type(slot) is not int or slot < 0 or not npu or not cann):
            raise LaunchError("03§2：缺少批准的单卡槽位或环境")
        expected = canonical(dict(slot=slot, npu=npu if self.devices else None, cann=cann if self.devices else None))
        entry = ("import sys; sys.path.insert(0,sys.argv.pop(1)); "
                 "from launcher.device_probe import main; sys.exit(main())")
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            req = SimpleNamespace(out=Path(tmp), panels=(), recipe=None, model=None)
            report = req.out / "probe.json"
            cmd = [sys.executable, "-IB", "-c", entry, str(root), self.site["dev"],
                   str(slot) if self.devices else "cpu", str(report)]
            status = self.run(cmd, req, root).returncode
            if status == 124:
                raise ProbeError("03§4：隔离预检超时", "TIMEOUT")
            if status in (10, 11):
                raise ProbeError("03§1.1：隔离设备节点或可见卡数不符，请核对槽位和驱动命名空间归属",
                                 "RESOURCE_LIMIT_EXCEEDED")
            if status:
                raise ProbeError("03§1.1、§2：隔离器、运行库或设备上下文启动失败")
            if (report.is_symlink() or not report.is_file() or report.stat().st_nlink != 1
                    or report.stat().st_size != len(expected) or report.read_bytes() != expected):
                raise ProbeError("03§2：缺少隔离预检回执或沙箱内的型号、CANN 与受审环境不符")
