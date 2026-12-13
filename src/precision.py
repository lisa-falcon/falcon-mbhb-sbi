"""Numerical precision of every process that trains or evaluates a network: TF32 off, true IEEE float32.

NVIDIA Ampere/Hopper GPUs (A100, H100) run float32 matrix products on TF32 tensor cores by default, which keeps only
~10 mantissa bits. The same code then gives different losses and posterior widths on an H100 and on a desktop GPU.
Importing this module (embeddings.py and model.py do it at the top, so every Ray actor does it) switches TF32 off
and fixes cuDNN's algorithm choice. It costs no extra FLOPs. The pipeline also exports NVIDIA_TF32_OVERRIDE=0, the
driver-level switch, as a second safeguard.

Environment switches:
    FALCON_ALLOW_TF32=1       allow TF32 (A/B comparisons only)
    FALCON_DETERMINISTIC=1    torch.use_deterministic_algorithms(warn_only=True)
    FALCON_SEED=<int>         seed python / numpy / torch
    FALCON_PRECISION_QUIET=1  no confirmation line at import
"""
from __future__ import annotations

import os

import torch


def _flag(name: str) -> bool:
    return str(os.environ.get(name, "")).strip().lower() in ("1", "true", "yes", "on")


def apply() -> None:
    """Apply the precision / determinism settings (idempotent)."""
    allow_tf32 = _flag("FALCON_ALLOW_TF32")
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if _flag("FALCON_DETERMINISTIC"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
    seed = os.environ.get("FALCON_SEED", "").strip()
    if seed:
        import random

        import numpy as np
        random.seed(int(seed))
        np.random.seed(int(seed))
        torch.manual_seed(int(seed))
    if not _flag("FALCON_PRECISION_QUIET"):
        print(f"[precision] pid={os.getpid()} TF32={allow_tf32} "
              f"float32_matmul_precision={torch.get_float32_matmul_precision()} "
              f"deterministic={_flag('FALCON_DETERMINISTIC')} seed={seed or 'unset'}", flush=True)


apply()
