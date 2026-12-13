"""GPU preflight of the pipeline (scripts/pipeline.sh): torch and JAX must both compute on the GPU in one process, as
the simulator actors do. Device discovery alone passes with an incompatible cuDNN, so a convolution runs in each.

    python scripts/preflight.py          # exit status 0 = OK
"""
from pathlib import Path

import falcon
import jax
import jax.numpy as jnp
import torch

print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("cuDNN runtime:", torch.backends.cudnn.version())
print("jax", jax.__version__, "devices:", jax.devices())
print("falcon", getattr(falcon, "__version__", "?"), falcon.__file__)
assert torch.cuda.is_available(), (
    f"no GPU visible to torch {torch.__version__} (CUDA {torch.version.cuda}); a CUDA 13 build needs NVIDIA driver "
    ">= 580. The tested torch is 2.5.1 (CUDA 12.4): see README.md, Installation")
assert any(d.platform == "gpu" for d in jax.devices()), "JAX sees no GPU"
assert torch.backends.cudnn.version() >= 90800, \
    "JAX 0.10 needs cuDNN >= 9.8: pip install \"jax[cuda12]==0.10.2\" nvidia-cudnn-cu12==9.8.0.87, or export FALCON_CUDNN_LIB"

with torch.no_grad():
    ty = torch.nn.functional.conv2d(torch.ones((1, 1, 8, 8), device="cuda"), torch.ones((1, 1, 3, 3), device="cuda"))
    torch.cuda.synchronize()
    assert torch.all(ty == 9).item(), "torch GPU convolution failed"

with jax.default_device(next(d for d in jax.devices() if d.platform == "gpu")):
    jy = jax.jit(lambda x, w: jax.lax.conv_general_dilated(x, w, (1, 1), "VALID",
                                                          dimension_numbers=("NCHW", "OIHW", "NCHW")))(
        jnp.ones((1, 1, 8, 8), jnp.float32), jnp.ones((1, 1, 3, 3), jnp.float32))
    assert bool(jnp.all(jy.block_until_ready() == 9)), "JAX GPU convolution failed"

libs = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines() if "libcudnn" in line})
print("loaded cuDNN libraries:", *libs, sep="\n  ")
print("torch + JAX GPU computation: OK")
