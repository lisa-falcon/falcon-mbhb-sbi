# `scripts/`

The two files in `scripts/` are the engine behind the four `submit_*.sbatch` files. You normally never call them
yourself. The sbatch files set a few variables and then `exec bash scripts/pipeline.sh`.

```
submit_radler.sbatch ─┐
submit_injections.sbatch ─┤  CONFIG, TAG, TIMEOUT (+ OBSERVED, NOISE_SEED, TRUTH for an injection)
submit_2src.sbatch ─┤
submit_3src.sbatch ─┘
          │
          ▼
scripts/pipeline.sh ──► src/config.py ──► scripts/preflight.py ──► falcon launch ──► src/refine.py            (1 source)
                                                                                └──► src/plot.py falcon,
                                                                                     src/gibbs.py,
                                                                                     src/reconstruction.py,
                                                                                     src/plot.py compare    (N sources)
```

## `scripts/pipeline.sh`

The whole pipeline for one observation on one GPU, from the config to the final result. It is a bash script so that
it runs the same way under Slurm (`sbatch`) and on a workstation (`bash`).

### What it does, step by step

1. **Set-up.**
   - Changes to the repository root. falcon resolves `./src` and `./data/...` in the configs against the current
     directory.
   - Reads the variables (table below) and checks that the python, the falcon checkout and the config exist.
   - Puts `FALCON_SRC` on `PYTHONPATH`, so the fast falcon is imported even if another falcon is pip-installed.
   - Puts `FALCON_CUDNN_LIB` in front of `LD_LIBRARY_PATH` when set.
   - Creates `OUTPUT_BASE` and `output/slurm/`.
2. **Number of sources.** This is the number of estimator nodes in the config (`z` -> 1; `z1, z2, z3` -> 3). It
   decides which branch runs after training.
3. **Memory and layout options.**
   - `LOCAL_12GB=1` adds falcon overrides that fit a 12 GB GPU:
     - the buffer in host memory;
     - smaller validation, embedding and evaluation chunks;
     - smaller simulator and tokenizer chunks;
     - one actor per simulator node.

     It also exports the variables that make refine.py and gibbs.py simulate in chunks of 64 rows and do the SVD's
     eigendecomposition on the CPU.
   - `LAYOUT=2gpu` splits the actors over two GPUs.
4. **Stage 0: training config.**
   - The script creates the run directory `output/<yymmdd-HHMMSS>-<job>-<TAG>/`.
   - `python src/config.py CONFIG <run>/config_frozen.yml` writes the derived training config into it (frame, fast
     estimator, observation, noise seed; see [src/config.md](src/config.md)). If this fails, the empty run directory
     is removed again.
5. **Environment of the training.** These settings make the runs reproducible and stop the many Ray actors from
   oversubscribing the CPU:
   - TF32 off (`NVIDIA_TF32_OVERRIDE=0`);
   - JAX does not pre-allocate GPU memory;
   - one BLAS thread per process;
   - library caches (wandb, torch hub) in the job's `/tmp` folder, not in `$HOME`;
   - short `/tmp` paths for Ray's sockets (Linux limits them to 107 bytes): `/tmp/h<job>` (TMPDIR, caches) and
     `/tmp/r<job>` (Ray). Both are removed when the pipeline exits. After a failure the Ray folder, with the
     actors' logs (often GBs), is kept for debugging and its path is printed. A SIGKILL skips the clean-up.
6. **GPU check.** `python scripts/preflight.py` (below). `FALCON_PREFLIGHT_ONLY=1` stops here.
7. **Stage 1: falcon.** `python -m falcon.cli launch --no-interactive -c <run>/config_frozen.yml -o <run> --timeout TIMEOUT [OVERRIDES]`.
   - **Graceful stop.** When the time limit approaches, Slurm sends SIGINT (`#SBATCH --signal=B:INT@900`, 15 min
     before the wall). The script forwards it to falcon exactly once: falcon then stops training and still samples
     the posterior. A second SIGINT would kill it during sampling.
   - **Waiting.** The script polls falcon every 15 s instead of using `wait`, because a trap makes `wait` return
     early.
   - **Check.** After falcon exits, the script requires `<run>/samples/posterior/*.npz`.
8. **Truth.** `TRUTH`, or else the `z_true*.npy` next to the observation named in `config_frozen.yml`. It is only
   used for the plots and the quantiles in the summaries.
9. **After training.**
   - **One source:**
     - `src/refine.py` -> `<run>/refine/`;
     - `src/reconstruction.py --refine-dir <run>/refine` -> `<run>/recon.npz` (same time limit and retry as below);
     - `src/plot.py compare --refine-dir <run>/refine` -> `<run>/compare_1src.png`;
     - injections only (a `meta.json` next to the observation; not with `SMOKE=1`): `src/plot.py report --runs
       $OUTPUT_BASE` -> `$OUTPUT_BASE/report.pdf`, `report.csv`; its failure is only a warning.

     The last two are skipped with a warning when the observation has no `components.npz`; their failure is only
     a warning, since the refinement results are complete.
   - **N sources:**
     - `src/plot.py falcon` -> `<run>/plots/`;
     - `src/gibbs.py` -> `<run>/gibbs/`;
     - `src/reconstruction.py` -> `<run>/recon.npz` (time limit of 30 min, retried once against a rare start-up hang);
     - `src/plot.py compare` -> `<run>/compare_<N>src.png`.

   With `SMOKE=1` each stage runs a tiny version, and the outputs get a `_smoke` suffix.

### Variables

| variable | default | meaning |
|---|---|---|
| `CONFIG` | `config_1src.yml` | falcon config (the sbatch files set it) |
| `OBSERVED` | from the config | observation `.npy` replacing `graph.x.observed` (injections) |
| `NOISE_SEED` | from the config | falcon's training-noise seed `graph.x.simulator.seed` (injections) |
| `TRUTH` | `z_true*.npy` next to the observation | truth for plots and summaries |
| `OUTPUT_BASE` | `output` | where run directories go (Slurm logs always go to `output/slurm/`) |
| `TAG` | `run` | run name; a Unix timestamp is appended |
| `TIMEOUT` | 14400 | falcon training time in s (`SMOKE=1`: 900) |
| `FRAME` | the config's `frame` (`lframe`) | `lframe` or `ssb` training frame |
| `OVERRIDES` | – | falcon `key=value` overrides, e.g. `graph.z.estimator.max_rounds=50` |
| `SMOKE` | 0 | 1 = tiny version of every stage (plumbing test) |
| `EXISTING_RUN` | – | a finished falcon run: skip stages 0-1 |
| `SKIP_POST` | 0 | 1 = stop after training |
| `GIBBS_ARGS` | – | extra arguments of `src/gibbs.py` |
| `COMPARE_ARGS` | – | extra arguments of `src/plot.py compare` (e.g. nested-sampling overlay) |
| `LOCAL_12GB` | 0 | 1 = settings for a 12 GB GPU |
| `LAYOUT` | `1gpu` | `2gpu` = actors split over two GPUs |
| `FALCON_PREFLIGHT_ONLY` | 0 | 1 = only the GPU check |
| `FALCON_PY` | `python` on `PATH` | the environment's python |
| `FALCON_SRC` | `~/falcon-mbhb-sbi-ev/falcon/src` | falcon source directory |
| `FALCON_CUDNN_LIB` | – | directory with `libcudnn.so.9` (>= 9.8) |
| `FAST_COMPILE_EMBED`, `FAST_COMPILE_MODE`, `FAST_LADDER`, `FROZEN_PATIENCE`, `SIM_ACTORS`, `FAST_GRAPH`, `FAST_EMBED_BF16`, `FAST_LADDER_EXACT` | 1, reduce-overhead, 1, 5, 2, 1, 0, 0 | speed options, passed to `src/config.py` |

### Examples

```bash
bash submit_radler.sbatch                                     # Radler on this machine's GPU
SMOKE=1 LOCAL_12GB=1 bash submit_3src.sbatch                  # plumbing test of the 3-source pipeline on a 12 GB GPU
EXISTING_RUN=output/<run> bash submit_3src.sbatch             # redo Gibbs + figure on a finished run
CONFIG=config_1src.yml TAG=test TIMEOUT=600 bash scripts/pipeline.sh    # the script directly
```

## `scripts/preflight.py`

This is a 30-line GPU check, run by `pipeline.sh` before every training. The simulators run JAX and the networks run
torch, in the same Ray actor processes on the same GPU. A broken CUDA or cuDNN set-up often shows up only after the
job has waited in the queue and started training. The check makes it fail in the first minute instead.

It checks that:

- torch sees a GPU and JAX sees a GPU. A torch that sees none is usually a CUDA 13 build pulled in by an unpinned
  `pip install` (it needs NVIDIA driver >= 580); the message says so;
- torch's cuDNN is at least 9.8 (JAX 0.10 needs it; torch 2.5 ships 9.1);
- a small convolution gives the right answer in torch and in JAX, in the same process. Device discovery alone also
  passes with an incompatible cuDNN.

It then prints the cuDNN libraries that were actually loaded.

```bash
python scripts/preflight.py                        # exit status 0 = OK
FALCON_PREFLIGHT_ONLY=1 bash submit_radler.sbatch  # the same inside a (short) Slurm job
```
