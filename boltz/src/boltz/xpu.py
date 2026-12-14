"""Minimal Intel XPU support for PyTorch Lightning 2.5 (single device)."""

from typing import Any

import torch
from pytorch_lightning.accelerators.accelerator import Accelerator
from pytorch_lightning.plugins.precision import MixedPrecision, Precision
from pytorch_lightning.strategies import SingleDeviceStrategy


class XPUAccelerator(Accelerator):
    """Lightning accelerator for a single Intel XPU."""

    def setup_device(self, device: torch.device) -> None:
        torch.xpu.set_device(device)

    def get_device_stats(self, device: Any) -> dict[str, Any]:
        return {"xpu_allocated": torch.xpu.memory_allocated(device)}

    def teardown(self) -> None:
        torch.xpu.empty_cache()

    @staticmethod
    def parse_devices(devices: Any) -> Any:
        return devices

    @staticmethod
    def get_parallel_devices(devices: Any) -> list[torch.device]:
        return [torch.device("xpu", 0)]

    @staticmethod
    def auto_device_count() -> int:
        return torch.xpu.device_count()

    @staticmethod
    def is_available() -> bool:
        return hasattr(torch, "xpu") and torch.xpu.is_available()


def xpu_trainer_kwargs(precision: Any, device_index: int = 0) -> dict[str, Any]:
    """Trainer kwargs (accelerator, strategy, plugins) for single-XPU inference."""
    plugin: Precision
    if precision == "bf16-mixed":
        plugin = MixedPrecision("bf16-mixed", "xpu")
    else:
        plugin = Precision()
    strategy = SingleDeviceStrategy(
        device=torch.device("xpu", device_index),
        accelerator=XPUAccelerator(),
        precision_plugin=plugin,
    )
    return {"strategy": strategy, "devices": 1}


_ORIG_LINEAR_FORWARD = None


def enable_bf16_weight_cache() -> None:
    """Cache bf16 copies of nn.Linear weights during no-grad XPU autocast.

    PyTorch's autocast re-casts fp32 weights to bf16 on every call when its
    own cache is inactive (inference), costing thousands of tiny copy kernels.
    The cast values are identical to what autocast would produce.
    """
    global _ORIG_LINEAR_FORWARD
    if _ORIG_LINEAR_FORWARD is not None:
        return
    import torch.nn.functional as F  # noqa: N812

    _ORIG_LINEAR_FORWARD = torch.nn.Linear.forward

    def _cached(t, dtype, store, name):
        if t is None:
            return None
        hit = store.get(name)
        if hit is None or hit[0] != (t.data_ptr(), t._version, dtype):
            hit = ((t.data_ptr(), t._version, dtype), t.detach().to(dtype))
            store[name] = hit
        return hit[1]

    def forward(self, x):
        if (
            x.device.type == "xpu"
            and not torch.is_grad_enabled()
            and torch.is_autocast_enabled("xpu")
            and self.weight.dtype == torch.float32
        ):
            dtype = torch.get_autocast_dtype("xpu")
            store = self.__dict__.setdefault("_bf16_cache", {})
            return F.linear(
                x,
                _cached(self.weight, dtype, store, "w"),
                _cached(self.bias, dtype, store, "b"),
            )
        return _ORIG_LINEAR_FORWARD(self, x)

    torch.nn.Linear.forward = forward
