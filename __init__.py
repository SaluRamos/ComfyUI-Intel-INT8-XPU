"""Enable ComfyUI tensorwise INT8 linear operations on Intel XPU after a runtime probe.

Disable without uninstalling by setting COMFY_XPU_INT8=0 before starting ComfyUI.
Only the int8_tensorwise format is enabled; attention and other formats keep
ComfyUI's original device support policy.
"""
import logging
import os

import torch
import comfy.model_management as mm
import comfy.ops as ops

log = logging.getLogger("intel_int8_xpu")
NODE_CLASS_MAPPINGS = {}


def _enable():
    if os.environ.get("COMFY_XPU_INT8", "1").lower() in ("0", "false", "off", "no"):
        log.info("Intel XPU INT8 disabled by COMFY_XPU_INT8")
        return
    if not mm.is_intel_xpu() or not torch.xpu.is_available():
        return
    original = ops.get_disabled_quant_formats
    if getattr(original, "_intel_int8_xpu_patch", False):
        return
    try:
        device = mm.get_torch_device()
        # Exercise the exact primitive used by comfy-kitchen, including a
        # nontrivial signed dot product and INT32 accumulation.
        lhs = torch.tensor([[1, -2, 3, -4, 5, -6, 7, -8]], device=device, dtype=torch.int8)
        rhs = torch.tensor([[2] * 8, [-3] * 8, [4] * 8, [-5] * 8,
                            [6] * 8, [-7] * 8, [8] * 8, [-9] * 8], device=device, dtype=torch.int8)
        result = torch._int_mm(lhs, rhs)
        torch.xpu.synchronize(device)
        if result.dtype != torch.int32 or result.cpu().tolist() != [[240] * 8]:
            raise RuntimeError("INT8 matrix multiplication returned an unexpected result")
    except Exception:
        log.exception("Intel XPU INT8 probe failed; retaining ComfyUI fallback")
        return

    def enabled_int8(device=None):
        disabled = original(device)
        target = mm.get_torch_device() if device is None else torch.device(device)
        if target.type == "xpu":
            disabled.discard("int8_tensorwise")
        return disabled

    enabled_int8._intel_int8_xpu_patch = True
    ops.get_disabled_quant_formats = enabled_int8
    log.info("Intel XPU INT8 tensorwise linear enabled; other formats and attention unchanged")


_enable()
