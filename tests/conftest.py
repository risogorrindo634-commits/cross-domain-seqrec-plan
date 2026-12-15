"""03 §2。保留按需安装的开发路径，完整验收时拒绝静默跳过。"""

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--require-full-suite",
        action="store_true",
        help="03 §2：收集或运行期间跳过测试时返回失败",
    )


def pytest_configure(config):
    if config.getoption("--require-full-suite"):
        config.pluginmanager.register(_RejectSkips(), "require-full-suite")


class _RejectSkips:
    """收集时的模块跳过不进入逐项报告，两处都要检查。"""

    def __init__(self):
        self.skipped = set()

    def pytest_collectreport(self, report):
        if report.skipped:
            self.skipped.add(report.nodeid)

    def pytest_runtest_logreport(self, report):
        if report.skipped and not hasattr(report, "wasxfail"):
            self.skipped.add(report.nodeid)

    def pytest_sessionfinish(self, session, exitstatus):
        if self.skipped and exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(self, terminalreporter):
        if self.skipped:
            terminalreporter.write_line(
                f"03 §2：完整验收有 {len(self.skipped)} 个模块或用例被跳过，请核对依赖及跳过原因。"
            )
