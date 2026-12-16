"""03 §2：模拟后端注册，测试不占用设备，也不改动真实后端。"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("torch")
from model import loop


@pytest.fixture
def backend(monkeypatch):
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False), device=str)
    loader = Mock()
    monkeypatch.setattr(loop, "torch", torch)
    monkeypatch.setattr(loop, "importlib", loader)
    return torch, loader


@pytest.mark.parametrize("available", [True, False])
def test_registered_backend(backend, available):
    torch, loader = backend
    torch.npu = SimpleNamespace(is_available=lambda: available)
    assert loop.resolve_device(1) == ("npu:0" if available else "cpu")
    loader.util.find_spec.assert_not_called()
    loader.import_module.assert_not_called()


def test_absent_backend(backend):
    _, loader = backend
    loader.util.find_spec.return_value = None
    assert loop.resolve_device(1) == "cpu"
    loader.import_module.assert_not_called()


def test_explicit_registration(backend):
    torch, loader = backend

    def register(name):
        assert name == "torch_npu"
        torch.npu = SimpleNamespace(is_available=lambda: True)

    loader.import_module.side_effect = register
    assert loop.resolve_device(1) == "npu:0"
    loader.util.find_spec.assert_called_once_with("torch_npu")


@pytest.mark.parametrize("error", [ImportError, OSError, RuntimeError])
def test_broken_backend_is_not_absent(backend, error):
    _, loader = backend
    loader.import_module.side_effect = error("依赖不可用")
    with pytest.raises(loop.TrainError, match="03 §2.*加载失败") as exc:
        loop.resolve_device(1)
    assert isinstance(exc.value.__cause__, error)


def test_missing_registration(backend):
    with pytest.raises(loop.TrainError, match="03 §2.*未正确注册"):
        loop.resolve_device(1)
