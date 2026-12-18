"""03§1.1：正式服务的单任务 Linux 隔离。没有隔离器时禁止回退为普通子进程。"""

from dataclasses import dataclass
from pathlib import Path
import subprocess
import time

from launcher.core import LaunchError
from panel_io.integrity import sha256_file


@dataclass(frozen=True)
class Sandbox:
    site: dict
    devices: int
    seconds: int
    expires: int

    def command(self, cmd, req, root):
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
