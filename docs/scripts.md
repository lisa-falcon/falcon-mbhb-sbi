# `scripts/`

`scripts/pipeline.sh` runs one pipeline end to end; `scripts/preflight.py` checks the GPU before training. The four
`submit_*.sbatch` files set `CONFIG`, `TAG` and `TIMEOUT` (an injection also `OBSERVED`, `NOISE_SEED`, `TRUTH` and
`OUTPUT_BASE`) and then `exec bash scripts/pipeline.sh`. They run under `sbatch` or with plain `bash`. The stages
themselves are described in [pipelines.md](pipelines.md); the commands are in the [README](../README.md).

## `scripts/pipeline.sh`

1. **Set-up.** Changes to the repository root (falcon resolves `./src` and `./data/...` against it). Checks that
   the python can import falcon (a warning if it is not falcon-sbi 0.6.0a2) and the config exists. Puts
   `FALCON_SRC` (if set) on `PYTHONPATH` and `FALCON_CUDNN_LIB` in front of `LD_LIBRARY_PATH`.
2. **Number of sources.** The number of estimator nodes in the config (`z` → 1, `z1 .. z3` → 3). It selects the
   one-source or the N-source branch after training.
3. **Stage 0.** Creates `<run>` and writes `<run>/config_frozen.yml` with `src/config.py`.
4. **Environment.** TF32 off, no JAX GPU pre-allocation, one BLAS thread per process, library caches in
   `/tmp/h<job>`, Ray files in `/tmp/r<job>`. Both folders are removed on exit; after a failure the Ray logs are
   kept and their path is printed.
5. **GPU check.** `scripts/preflight.py` (below).
6. **Stage 1.** `python -m falcon.cli launch --no-interactive -c <run>/config_frozen.yml -o <run> --timeout ...`.
   - *Stop signal.* A SIGINT, SIGTERM or SIGUSR1 is forwarded once to falcon as SIGINT: training stops and falcon
     still samples the posterior. The sbatch files ask Slurm for SIGINT 15 min before the time limit.
   - *Auto-resume.* If falcon crashes (e.g. CUDA out of memory), it is relaunched on its per-round checkpoints with
     the training time left, up to `MAX_RESUMES` times.
   - *Check.* The stage succeeds only if `<run>/samples/posterior/*.npz` exist. If training stopped without them,
     the script samples the posterior from the checkpoints.
7. **Truth.** `TRUTH`, or else `z_true.npy` / `z_true_1d.npy` next to the observation. Used only for plots and
   quantiles.
8. **After training.** Stages 2–5 of [pipelines.md](pipelines.md). The reconstruction has a 30-min limit and is
   retried once. A failed refinement or Gibbs stage stops the script. With one source, a missing `components.npz`
   skips stages 3–5 with a warning, and a failed figure or report is only a warning.

`SMOKE=1` runs a tiny version of every stage (outputs with a `_smoke` suffix). `EXISTING_RUN` skips steps 3–6 and
runs the stages after training on a finished run.

## Variables

All are optional environment variables. The sbatch files set the ones marked *sbatch*.

| variable | default | meaning |
|---|---|---|
| `CONFIG` | `config_1src.yml` (*sbatch*) | falcon config |
| `TAG` | `run` (*sbatch*: `radler`, `injNNN`, `2src_ovl`, `3src_ovl`, plus `_<FRAME>` if set) | run name; `_smoke` (with `SMOKE=1`) and `_<unix time>` are appended |
| `TIMEOUT` | 14400 (*sbatch*: 14400, 14400, 57600, 57600) | falcon training time in s; `SMOKE=1`: 900 |
| `OUTPUT_BASE` | `output` (injections: `output/injections`) | where the run directories go; Slurm logs always go to `output/slurm/` |
| `INJECTION` | the Slurm array index | `submit_injections.sbatch` only: the injection number without Slurm |
| `OBSERVED` | the config's `graph.x.observed` (*sbatch* for injections) | observation `.npy` |
| `NOISE_SEED` | the config's `graph.x.simulator.seed` (*sbatch* for injections: `training_noise_seed` of `meta.json`) | falcon's training-noise seed |
| `TRUTH` | `z_true*.npy` next to the observation | truth for plots and summaries |
| `FRAME` | the config's `frame` (`lframe`) | training frame, `lframe` or `ssb` |
| `OVERRIDES` | – | falcon `key=value` overrides, e.g. `graph.z.estimator.max_rounds=50` |
| `SMOKE` | 0 | 1 = tiny version of every stage |
| `EXISTING_RUN` | – | a finished falcon run: skip stages 0–1 |
| `EXISTING_RUN_JOB` | – | Slurm job id of a training job: `EXISTING_RUN` = its run directory in `OUTPUT_BASE` |
| `SKIP_POST` | 0 | 1 = stop after training |
| `MAX_RESUMES`, `RESUME_MIN_LEFT` | 3, 300 | relaunches of a crashed training; no relaunch with less than this many seconds left |
| `GIBBS_ARGS` | – | extra arguments of `src/gibbs.py`, e.g. `--chains 256` |
| `COMPARE_ARGS` | – | extra arguments of `src/plot.py compare`, e.g. `--ns ns.npz` |
| `LOCAL_12GB` | 0 | 1 = 12 GB GPU profile (below) |
| `LAYOUT` | `1gpu` | `2gpu` = training on one GPU, simulators on the other (one-source configs) |
| `FALCON_PREFLIGHT_ONLY` | 0 | 1 = stop after the GPU check |
| `FALCON_PY` | `python` on `PATH` | python of the environment |
| `FALCON_SRC` | – (the installed falcon-sbi) | a falcon source directory put first on `PYTHONPATH` |
| `FALCON_CUDNN_LIB` | – | directory with `libcudnn.so.9` (≥ 9.8) |
| `SIM_ACTORS` | the config's `sim_actors` (2) | Ray actors of the nodes `s` and `tokens` |
| `FAST_COMPILE_EMBED`, `FAST_COMPILE_MODE` | 1, `reduce-overhead` | `torch.compile` of the transformer |
| `FAST_LADDER`, `FROZEN_PATIENCE` | 1, 5 | falcon round-loop options ([src/config.md](src/config.md)) |
| `FAST_GRAPH`, `FAST_EMBED_BF16`, `FAST_LADDER_EXACT` | 1, 0, 0 | training-step options ([src/model.md](src/model.md)) |

**`LOCAL_12GB=1`** keeps the training buffer in host memory, uses one actor per simulator node, and makes
`src/refine.py` and `src/gibbs.py` simulate in chunks of 64 rows with the SVD's eigendecomposition on the CPU
(`REFINE_SIM_CHUNK=64`, `REFINE_EIGH_CPU=1`). For N sources it also shrinks the simulator, tokenizer, validation,
embedding and evaluation chunks; for 3 sources it sets `FAST_GRAPH=0` and `FAST_EMBED_BF16=1`.

## `scripts/preflight.py`

A short check that torch and JAX both compute on the GPU in one process, as the simulator actors do. A broken CUDA
or cuDNN set-up thus fails in the first minute of a job. It prints the torch, JAX and falcon versions, then asserts:

- torch sees a GPU (if not, the message points to a torch build that needs a newer NVIDIA driver);
- JAX sees a GPU;
- torch's cuDNN is ≥ 9.8 (JAX 0.10 needs it);
- a small convolution gives the right result in torch and in JAX (device discovery alone also passes with an
  incompatible cuDNN).

It ends by listing the cuDNN libraries actually loaded. Exit status 0 means OK.
