# `precision.py`

Fixes the numerical precision of every process that trains or evaluates a network. Ampere and Hopper GPUs (A100,
H100) run float32 matrix products on TF32 tensor cores by default, which keep only about 10 mantissa bits. Losses
and posterior widths would then depend on the GPU model. This module switches TF32 off and fixes cuDNN's choice of
algorithms. It costs no extra FLOPs.

## How it is used

Importing the module applies the settings; there is nothing to call:

```python
import precision            # noqa: F401
```

[`embeddings.py`](embeddings.md) and [`model.py`](model.md) import it at the top, so every process that loads them
runs with these settings: falcon's Ray actors during training, `refine.py` and `gibbs.py` (through `flows.py`), and
any process that loads a trained run's flows. `scripts/pipeline.sh` also exports `NVIDIA_TF32_OVERRIDE=0`, the
driver-level switch.

At import the module prints one line per process, for example:

```
[precision] pid=12345 TF32=False float32_matmul_precision=highest deterministic=False seed=unset
```

## How it works

`apply()` runs once at import and:

- sets `allow_tf32 = False` for cuBLAS and cuDNN and `torch.set_float32_matmul_precision("highest")`;
- sets `cudnn.benchmark = False` and `cudnn.deterministic = True`;
- optionally turns on deterministic algorithms and seeds the global random generators (variables below).

| environment variable | effect when set |
|---|---|
| `FALCON_ALLOW_TF32=1` | allow TF32 (matmul precision `high`); for A/B comparisons only |
| `FALCON_DETERMINISTIC=1` | `torch.use_deterministic_algorithms(True, warn_only=True)`; sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` if unset |
| `FALCON_SEED=<int>` | seeds Python `random`, `numpy.random` and `torch` |
| `FALCON_PRECISION_QUIET=1` | no confirmation line |

Flags count as true for `1`, `true`, `yes` or `on` (any case).

## Main classes and functions

- `apply()`: applies the settings above. Calling it again is harmless.

## Pitfalls

- **Only importing processes are covered.** The settings are per process. A new script that does float32 matrix
  products on the GPU should import `precision` (or `model` / `embeddings`) at module level.
- **`FALCON_SEED` does not seed the pipeline.** The simulators and stages use their own fixed seeds, and JAX is not
  seeded by this module.
- **`FALCON_DETERMINISTIC` is best effort.** With `warn_only=True`, operations without a deterministic
  implementation still run, with a warning.
- **Every Ray actor prints the line.** Set `FALCON_PRECISION_QUIET=1` to silence it.
