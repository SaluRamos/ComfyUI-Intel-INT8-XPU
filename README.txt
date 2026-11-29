Intel XPU INT8 for ComfyUI

Enables only int8_tensorwise quantized linear layers on Intel XPU, after a
startup correctness probe. Existing CUDA-only INT8 attention is not enabled.
Restart ComfyUI after installing. Set COMFY_XPU_INT8=0 before startup, or
rename/delete this custom node directory, to restore stock behavior.

This is experimental: kernel speed and output quality depend on model and input.
If an inference fails or output quality degrades, disable it and restart.
