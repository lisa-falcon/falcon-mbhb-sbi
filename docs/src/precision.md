# `precision.py`

Fixes the numerical precision of every process that trains or evaluates a network: TF32 off (true IEEE float32
matrix products), cuDNN's algorithm choice fixed, and optionally deterministic algorithms and fixed Python / NumPy /
torch seeds. NVIDIA Ampere/Hopper GPUs (A100, H100) run float32 matrix products on TF32 tensor cores by default,
which keep only ~10 mantissa bits, so the same code gave different losses and posterior widths on an H100 and on a
desktop GPU. The module has no functions to call in normal use: importing it applies the settings. `embeddings.py`
and `model.py` import it at the top, so the falcon trainer (stage 1, whose config targets live in these modules),
`refine.py` and `gibbs.py` (through `flows.py` -> `model.py`), and any process that instantiates a config target
from `embeddings.py` or `model.py` (e.g. through `run.build`) run with these settings. It imports nothing from
this repository (only `os` and `torch`). `scripts/pipeline.sh` additionally exports `NVIDIA_TF32_OVERRIDE=0`, the
driver-level switch, as a second safeguard.

## Usage

```python
import precision            # noqa: F401   applies the settings once, at import
precision.apply()           # re-apply (idempotent), e.g. after changing the environment variables
```

```bash
FALCON_ALLOW_TF32=1 bash submit_radler.sbatch      # A/B comparison with TF32 on
FALCON_SEED=123 FALCON_DETERMINISTIC=1 ...         # seeded, deterministic torch
```

At import (unless `FALCON_PRECISION_QUIET` is set) it prints one line per process to stdout, e.g.

```
[precision] pid=12345 TF32=False float32_matmul_precision=highest deterministic=False seed=unset
```

## Inputs and outputs

No files. Side effects only: global torch backend flags, possibly `CUBLAS_WORKSPACE_CONFIG` in `os.environ`, global
RNG states, one line on stdout.

## How it works

`apply()` does, in order:

1. `allow_tf32 = _flag("FALCON_ALLOW_TF32")` (false unless the variable is set to a true value).
2. `torch.backends.cuda.matmul.allow_tf32 = allow_tf32` and `torch.backends.cudnn.allow_tf32 = allow_tf32`.
3. `torch.set_float32_matmul_precision("highest")`, or `"high"` when TF32 is allowed.
4. `torch.backends.cudnn.benchmark = False` and `torch.backends.cudnn.deterministic = True` (always, whatever the
   flags): cuDNN does not auto-tune and picks deterministic algorithms.
5. If `FALCON_DETERMINISTIC` is true: `os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")` and
   `torch.use_deterministic_algorithms(True, warn_only=True)` (non-deterministic ops warn instead of raising).
6. If `FALCON_SEED` is non-empty: `random.seed`, `np.random.seed`, `torch.manual_seed` with `int(FALCON_SEED)`.
7. Unless `FALCON_PRECISION_QUIET` is true: prints the confirmation line (pid, TF32, the matmul precision read back
   from torch, the deterministic flag, the seed or `unset`).

The module calls `apply()` once at the bottom, so `import precision` is enough. The module docstring states that
this costs no extra FLOPs.

## API reference

**`_flag(name: str) -> bool`**
True when `os.environ[name]`, stripped and lower-cased, is one of `"1"`, `"true"`, `"yes"`, `"on"`; false when
unset or anything else.

**`apply() -> None`**
Applies the settings above. Idempotent in effect: calling it again sets the same flags (and re-seeds and re-prints
if those are enabled).

## Constants, seeds and environment variables

No module-level constants. The seed is optional and comes from the environment.

| environment variable | default | effect |
|---|---|---|
| `FALCON_ALLOW_TF32` | unset (false) | true: TF32 allowed, matmul precision `"high"` (A/B comparisons only) |
| `FALCON_DETERMINISTIC` | unset (false) | true: `torch.use_deterministic_algorithms(True, warn_only=True)`, and `CUBLAS_WORKSPACE_CONFIG=:4096:8` if not already set |
| `FALCON_SEED` | unset | integer: seeds `random`, `numpy.random` (global), `torch` |
| `FALCON_PRECISION_QUIET` | unset (false) | true: no confirmation line |
| `CUBLAS_WORKSPACE_CONFIG` | written with `setdefault` | only when `FALCON_DETERMINISTIC` is true |

Related, set elsewhere: `NVIDIA_TF32_OVERRIDE=0` in `scripts/pipeline.sh`.

## Pitfalls

- **Only processes that import it are covered.** The settings are per process. `embeddings.py` and `model.py`
  import it; [`simulator.py`](simulator.md), [`data.py`](data.md) and [`coordinates.py`](coordinates.md) do not.
  A new script that does torch float32 matrix products without importing `model`, `embeddings` or `precision`
  runs with torch's defaults (and only `NVIDIA_TF32_OVERRIDE=0`, if exported, protects it). Each Ray actor is its own
  process, so the import has to sit at module level of a module that the actor loads, as in `embeddings.py` /
  `model.py`.
- **`FALCON_ALLOW_TF32=1` changes results** between GPU generations; it is meant for A/B comparisons only.
- **`CUBLAS_WORKSPACE_CONFIG`** takes effect only if set before cuBLAS is initialised in the process; `setdefault`
  also leaves an existing value unchanged.
- **`FALCON_SEED` does not seed JAX** and is not how the pipeline's seeds work: the pipeline's simulators and
  stages use their own fixed seeds (see [`simulator.py`](simulator.md), [`data.py`](data.md)). It seeds only the
  global `random` / `numpy.random` / `torch` generators.
- **`warn_only=True`**: with `FALCON_DETERMINISTIC=1`, operations without a deterministic implementation still run
  (with a warning), so determinism is not guaranteed.
- **stdout.** The confirmation line is printed by every process that imports the module (including every Ray
  actor); set `FALCON_PRECISION_QUIET=1` to silence it.
