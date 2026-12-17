# falcon-mbhb-sbi

Simulation-based inference of massive black hole binaries (MBHB) in one day of LISA data with
[falcon](https://github.com/huifang-lyu/falcon). Four pipelines, each run end to end on one GPU:

| pipeline   | observation                                                | result                                                  |
|------------|------------------------------------------------------------|---------------------------------------------------------|
| Radler     | LDC1-1 MBHB-0, the day around the merger                   | 9-parameter posterior: falcon -> refinement -> NIS      |
| injections | 100 draws from the prior, own noise each (coverage test)   | the same, per injection                                 |
| 2 sources  | Radler + one injection, mergers 30 min apart               | 18-parameter joint posterior: falcon -> Gibbs (i-SIR)   |
| 3 sources  | Radler + two injections, mergers 30 min apart              | 27-parameter joint posterior: falcon -> Gibbs (i-SIR)   |

```
config_1src.yml  config_2src.yml  config_3src.yml      falcon configs (Radler and injections share config_1src.yml)
submit_radler.sbatch  submit_injections.sbatch  submit_2src.sbatch  submit_3src.sbatch
scripts/pipeline.sh   scripts/preflight.py             the pipeline all sbatch files run; GPU check (docs/scripts.md)
requirements.txt                                       tested versions of all Python dependencies (Installation)
src/                                                   the code (docs/modules.md)
data/                                                  the observations (docs/data.md)
docs/                                                  docs/README.md: pipelines, data, scripts, one page per src module
tests/                                                 CPU tests, run before every push
```

## Installation

### 1. The four dependency repositories, in `~/falcon-mbhb-sbi-ev`

```bash
mkdir -p ~/falcon-mbhb-sbi-ev && cd ~/falcon-mbhb-sbi-ev
git clone git@github.com:huifang-lyu/falcon.git                               # main = the fast falcon
git clone git@github.com:cweniger/fuge.git                                    # main: chirp tokenizer + embeddings
git clone git@github.com:james-alvey-42/blackjax-mbhb.git                     # mbhb_ns / mbhb_sbi: waveform, response, noise
git clone git@github.com:Mauropieroni/GW_response.git                         # LISA response used by mbhb_ns
```

| repository | used for | tested commit |
|---|---|---|
| `huifang-lyu/falcon` (main) | training loop, flows, priors, `falcon.cli launch` | 8188f24 |
| `cweniger/fuge` (main) | `fuge.spectral` tokenizer, `fuge.nn` transformer embedding | f0d1013 |
| `james-alvey-42/blackjax-mbhb` (main) | `mbhb_ns` (PhenomD + LISA response + noise, LDC reader), `mbhb_sbi` (whitening) | 27728da (a0c42fe: same code) |
| `Mauropieroni/GW_response` (main) | `gw_response`, the TDI response of mbhb_ns | 9f179a9 |

Newer commits on main are not tested. To use exactly the tested code, check the commits out, e.g.
`git -C falcon checkout 8188f24`.

### 2. The Python environment

Python 3.11, CUDA 12 (tested with NVIDIA driver 570). `requirements.txt` pins the tested versions of every
library, including all dependencies of the four repositories. Run these commands in this order, each once, in a new
environment:

```bash
conda create -n falcon-mbhb-sbi python=3.11 -y && conda activate falcon-mbhb-sbi
cd ~/falcon-mbhb-sbi-ev
pip install -r ~/falcon-mbhb-sbi/requirements.txt                                 # ~2 min
pip install --no-deps -e ./falcon -e ./fuge -e ./GW_response -e ./blackjax-mbhb
pip install "jax[cuda12]==0.10.2" nvidia-cudnn-cu12==9.8.0.87                     # last; its cuDNN "ERROR" is expected
cd ~/falcon-mbhb-sbi && python scripts/preflight.py      # on a GPU machine; must end with "torch + JAX GPU computation: OK"
```

On a cluster without a GPU on the login node (Snellius), run the check on a GPU node:

```bash
srun --partition=gpu_h100 --ntasks=1 --gpus=1 --cpus-per-task=4 --time=00:10:00 python scripts/preflight.py
```

Libraries the code imports, with the tested versions (all pins: `requirements.txt`):

| library | version | | library | version |
|---|---|---|---|---|
| torch | 2.5.1 | | ray | 2.54 |
| jax / jaxlib / jax-cuda12-plugin | 0.10.2 | | omegaconf | 2.3 |
| nvidia-cudnn-cu12 | 9.8.0.87 | | arviz | 0.23 |
| numpy | 2.3 | | corner | 2.2 |
| scipy | 1.17 | | scikit-learn | 1.8 |
| h5py | 3.15 | | matplotlib | 3.10 |
| PyYAML | 6.0 | | rippleGW | 0.2.1 |
| pytest (tests only) | 9 | | wandb (optional; off in the configs) | 0.25 |

### 3. Check

```bash
cd ~/falcon-mbhb-sbi
python -m pytest tests -q                                   # CPU, ~2 min; expected: 43 passed, 2 skipped (no lisabeta, no LDC file)
FALCON_PREFLIGHT_ONLY=1 bash submit_radler.sbatch           # local GPU: the same GPU check through the pipeline script
```

On Slurm (Snellius), submit the pipeline check as a short job; its log `output/slurm/radler_<jobid>.out` ends in
"preflight passed.":

```bash
export FALCON_PREFLIGHT_ONLY=1; sbatch --export=ALL --time=00:15:00 submit_radler.sbatch; unset FALCON_PREFLIGHT_ONLY
```

`scripts/pipeline.sh` puts `FALCON_SRC` (default `~/falcon-mbhb-sbi-ev/falcon/src`) first on `PYTHONPATH`, and uses
`FALCON_PY` (default: the `python` on `PATH`). If the environment's cuDNN is older than 9.8, point
`FALCON_CUDNN_LIB` at a directory with `libcudnn.so.9` from 9.8.

## Running the four pipelines

Run everything from the repository root. Details are in [docs/pipelines.md](docs/pipelines.md).

### Step 0: the data (nothing to do)

All data sets ship with the repository in `data/`: Radler, the 100 injections, the two- and three-source data, each
with `x_obs`, `z_true` and `components.npz` (the clean signals and the noise, used by the waveform-reconstruction
panels of the final figures). The pipelines run from these files; **downloading the LDC data is not needed**.

Optional, only to rebuild the data from scratch or check the shipped files (CPU, a few minutes):

```bash
# Radler needs the two LDC files (235 + 134 MB, not in git); the injections and the multi-source data need nothing
wget https://lisa-ldc.in2p3.fr/media/uploads/LDC1-1_MBHB_v2_FD.hdf5 -P data/
wget https://lisa-ldc.in2p3.fr/media/uploads/LDC1-1_MBHB_v2_FD_noiseless.hdf5 -P data/   # Radler's components.npz
python src/data.py --radler --injections 100 --sources 2      # existing files are kept; see docs/data.md
python src/data.py --sources 3
python -m pytest tests/test_data.py                           # Radler and multi-source files reproduced bit for bit
```

### Option A: on a cluster with Slurm (Snellius, H100), with `sbatch`

```bash
# 1. Radler: falcon (4 h) -> refinement + NIS -> figure   -> output/<run>/compare_1src.png, refine/summary.txt
sbatch submit_radler.sbatch
# 2. injections: one Slurm array task per injection        -> <run>/compare_1src.png per injection, report.pdf
sbatch submit_injections.sbatch                 # all 100; or only some: sbatch --array=13,80 submit_injections.sbatch
# 3. two sources: falcon -> Gibbs -> waveforms -> figure  -> output/<run>/compare_2src.png
sbatch submit_2src.sbatch
# 4. three sources                                        -> output/<run>/compare_3src.png
sbatch submit_3src.sbatch

# smoke test of every stage first (~30 min)
export SMOKE=1; sbatch --export=ALL --time=01:00:00 submit_radler.sbatch; unset SMOKE
```

The logs are in `output/slurm/<name>_<jobid>.out`. Check the queue with `squeue -u $USER` and cancel a job with
`scancel <jobid>`. The `#SBATCH --account/--partition` lines are those of Snellius (gpu_h100); adapt them to your
cluster. Radler takes about 5 to 5.5 h on an H100 (4 h training + about 1 h refinement), within the 6.5 h limit.

### Option B: on a local GPU without Slurm, with `bash`

The `.sbatch` files are bash scripts; without Slurm, run them with `bash` (`sbatch` does not exist there).
`LOCAL_12GB=1` is the profile for a 12 GB GPU (RTX 3080 Ti). It keeps the training buffer in host memory, uses one
actor per simulator node, and simulates in small chunks after training. Leave it out on a GPU with 40 GB or more.
`nohup ... &` keeps the job running when the terminal or SSH session closes (or use `tmux`).

```bash
nvidia-smi                                      # the GPU should be free
mkdir -p output/slurm

# smoke test of every stage first (~30 min)
LOCAL_12GB=1 SMOKE=1 nohup bash submit_radler.sbatch > output/slurm/radler_smoke_$(date +%y%m%d-%H%M%S).out 2>&1 &

# 1. Radler (~6 h on a 12 GB GPU: 4 h training + 1.5-2 h refinement)
LOCAL_12GB=1 nohup bash submit_radler.sbatch > output/slurm/radler_local_$(date +%y%m%d-%H%M%S).out 2>&1 &
# 2. injections: one per call (each about as long as Radler)
LOCAL_12GB=1 INJECTION=13 nohup bash submit_injections.sbatch > output/slurm/inj013_local.out 2>&1 &
# 3. two sources (5 h training, then Gibbs, waveforms and the figure)
LOCAL_12GB=1 nohup bash submit_2src.sbatch > output/slurm/2src_local_$(date +%y%m%d-%H%M%S).out 2>&1 &
# 4. three sources (6.5 h training, then Gibbs, waveforms and the figure)
LOCAL_12GB=1 nohup bash submit_3src.sbatch > output/slurm/3src_local_$(date +%y%m%d-%H%M%S).out 2>&1 &

tail -f output/slurm/radler_smoke_*.out          # follow a log (Ctrl+C stops following, not the job)
pgrep -af scripts/pipeline.sh                    # is a pipeline still running?
pkill -INT -f scripts/pipeline.sh               # stop early: training ends cleanly, the posterior is sampled
```

Run one job at a time on a single GPU (`pkill` above stops every running pipeline; the `.sbatch` files hand over to
`scripts/pipeline.sh`, so that is the process name). Without Slurm, the `#SBATCH` lines are comments: there is no
time limit and no log file, hence the redirection to `output/slurm/`. The 100 injections are meant for the cluster;
locally, run single ones.

### Options of both set-ups

- **Training frame.** All three configs train in the LISA frame (`frame: lframe`). To train in the SSB frame,
  set `frame: ssb` in the config or `export FRAME=ssb`. Single-source runs then use a GMM refinement proposal
  instead of qcflat (docs/pipelines.md).
- **Rerun after training.** `EXISTING_RUN=output/<run>` reruns only the stages after training, e.g. after an
  early stop: `EXISTING_RUN=output/<run> LOCAL_12GB=1 bash submit_radler.sbatch` (on Slurm:
  `export EXISTING_RUN=output/<run>; sbatch --export=ALL submit_radler.sbatch`).
- **Crash recovery.** falcon saves a checkpoint after every round; a crashed training (e.g. CUDA OOM) is relaunched
  in the same job on these checkpoints with the training time left (`MAX_RESUMES`, default 3).
- **Training and post stages in separate jobs.** `SKIP_POST=1` stops after training; a second job with
  `EXISTING_RUN_JOB=<training job id>` (and `--dependency=afterok:<id>`) runs the rest on that run.
- **Multi-source t_c labelling.** `config_2src.yml` / `config_3src.yml` give every node its own absolute t_c
  (`graph.s.simulator.tc_param: absolute`, plain uniform prior) and keep the sources in merger order with the
  top-level `constraint: priors.OrderedTc` (falcon drops latent draws out of order before simulating). Runs before
  2026-12-17 used `tc_param: chain` (node k learns v_k, t_ck = t_c(k-1) + v_k (6 h - t_c(k-1))); they still load,
  plot and run Gibbs unchanged. Needs falcon with `DeployedGraph(constraint=...)` (`~/falcon-mbhb-sbi-ev/falcon`).
- **Outputs.** All outputs go to `output/`: one folder per run (with its training config `config_frozen.yml`),
  `output/injections/`, and the Slurm logs in `output/slurm/`. `OUTPUT_BASE` moves the runs to another disk.

## Tests

```bash
python -m pytest tests -q                  # everything (~1 min on 8 cores)
python -m pytest tests -q -m "not slow"    # seconds: coordinates, priors, configs, data options
```

The tests run on the CPU, so a training job on the GPU does not disturb them. They cover:

- the frame and layout conversions;
- the priors;
- the config derivation for all three configs;
- the bit-for-bit reproduction of the Radler (only when the LDC file is present) and multi-source observations in
  `data/`, and the format of the injections;
- the noise normalisation of the simulator, and the rippleGW import order;
- the likelihood: the basis decomposition against direct simulation, the angle grid, and the multi-source
  importance sampling against full enumeration.

Run them before every push.
