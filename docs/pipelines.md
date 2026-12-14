# The four pipelines

Every pipeline is one call of `scripts/pipeline.sh` on one GPU. A `submit_*.sbatch` file only chooses the config,
the observation and the defaults, then hands over to the script. Run all commands from the repository root: falcon
resolves `./src` and `./data/...` in the configs against the current directory.

| pipeline   | data (`src/data.py`)   | config            | sbatch                      | final result                                  |
|------------|------------------------|-------------------|-----------------------------|-----------------------------------------------|
| Radler     | `--radler`             | `config_1src.yml` | `submit_radler.sbatch`      | `<run>/compare_1src.png`, `<run>/refine/summary.txt` |
| injections | `--injections 100`     | `config_1src.yml` | `submit_injections.sbatch`  | the same per injection; `OUTPUT_BASE/report.pdf` |
| 2 sources  | `--sources 2`          | `config_2src.yml` | `submit_2src.sbatch`        | `<run>/compare_2src.png`, `<run>/gibbs/summary.txt` |
| 3 sources  | `--sources 3`          | `config_3src.yml` | `submit_3src.sbatch`        | `<run>/compare_3src.png`, `<run>/gibbs/summary.txt` |

Everything a pipeline writes stays in the repository's `output/` folder:

- `<run>` is `output/<yymmdd-HHMMSS>-<job>-<tag>_<stamp>/`, and injection runs are in `output/injections/`;
- Slurm logs go to `output/slurm/` (`radler_<job>.out`, `inj_<array>_<task>.out`, `2src_<job>.out`, `3src_<job>.out`);
- each run keeps its derived training config as `<run>/config_frozen.yml`; nothing else is written outside the runs.

`OUTPUT_BASE` moves the runs elsewhere, e.g. to a scratch disk. The 100 injection runs take ~120 GB and ~500k files.

## Stages

```
0  src/config.py        config_*.yml -> <run>/config_frozen.yml   (frame, fast estimator, observation, noise seed)
1  falcon launch        sequential training of the posterior for --timeout seconds, then posterior sampling
   one source:
2  src/refine.py        refinement + NIS                         -> <run>/refine/
3  src/reconstruction.py posterior waveforms (SBI, SBI + NIS)    -> <run>/recon.npz
4  src/plot.py compare  SBI vs SBI + NIS corner + waveforms      -> <run>/compare_1src.png
5  src/plot.py report   injections: all finished injections      -> OUTPUT_BASE/report.pdf, report.csv
   N sources:
2  src/plot.py falcon   corner plots of falcon's draws           -> <run>/plots/
3  src/gibbs.py         Gibbs (i-SIR) block sampling             -> <run>/gibbs/
4  src/reconstruction.py posterior waveforms                     -> <run>/recon.npz
5  src/plot.py compare  SBI vs Gibbs corner + waveforms          -> <run>/compare_<N>src.png
```

### Stage 0: the training config

`src/config.py` copies the config and changes four things:

1. **Frame.** It sets the frame of the clean-signal node. The default is `lframe`, the LISA frame, where the sky
   reflections share one merger time. `FRAME=ssb` selects the SSB frame instead.
2. **Estimators.** It swaps falcon's `FlowMatching` / `DynamicSVD` for `model.FastFlowMatching` /
   `model.FastDynamicSVD`. These compute the same mathematics with less overhead. The fast-falcon round-loop options
   come with them: `FAST_LADDER`, `FROZEN_PATIENCE`, `FAST_GRAPH` and `FAST_COMPILE_EMBED`.
3. **Simulator actors.** The deterministic simulator nodes `s` and `tokens` get `SIM_ACTORS` actors each.
4. **Observation.** `OBSERVED` and `NOISE_SEED` replace the observation and falcon's training-noise seed. The
   injection pipeline uses them.

The derived config is frozen as `<run>/config_frozen.yml`.

### Stage 1: falcon

The script runs `python -m falcon.cli launch --no-interactive -c <run>/config_frozen.yml -o <run> --timeout TIMEOUT`.
Training proceeds in rounds. Each round:

- the current flow proposes parameters around the observation;
- the simulators make data for them;
- the flow is trained on the growing buffer.

After `TIMEOUT` seconds, or when no round improves for `patience_rounds`, falcon draws 5000 posterior samples into
`<run>/samples/posterior/`. Slurm's `--signal=B:INT@900` is forwarded once to falcon as SIGINT, so even a job that
reaches its wall time still writes the posterior. A second SIGINT would kill falcon while it is sampling.

Multi-source configs have one estimator node per source, `z1 .. zN`, ordered by merger time (see
[modules.md](modules.md), `priors.py`). Each node is trained with its own flow on the same simulations.

### Stage 2, one source: refinement + NIS (`src/refine.py`)

The falcon flow is already close to the posterior. The refinement makes the result exact with respect to the
likelihood:

1. **Proposal (qcflat).** The falcon conditional flow, widened by a factor of 2 and flattened above its 30 % density
   quantile. This is the default, because the configs train in the L-frame (`frame: lframe`). A run trained
   in the SSB frame (`frame: ssb` or `FRAME=ssb`) falls back to a 12-component Gaussian mixture fitted to falcon's
   draws, widened and flattened the same way. The reason: qcflat draws in the falcon flow's latent space, and for an
   SSB run that space is not the refinement's L-frame latent.
2. **Simulations.** 2 M simulations drawn from the proposal, compressed to a 64-component SVD basis.
3. **Flow.** A fresh flow (512 wide, 6 blocks), trained for up to 800k steps or 45 min.
4. **Importance sampling.** 5000 draws from the new flow are importance-sampled with the exact phi0/psi-marginal
   Whittle likelihood (`likelihood.py`).
5. **Selection.** The same importance sampling runs with the falcon flow as the proposal. The final result is
   whichever of the two has the larger effective sample size (ESS).

Outputs:

- `nis_weights_refine.npz`, `nis_weights_falcon.npz`
- `nis_weights.npz`, the selected one
- `summary.txt` / `summary.json`, with medians, 90 % intervals, the truth's quantile, ESS and PSIS k-hat
- `corner_nis_vs_sbi.png`, a quick diagnostic corner

`refined/` and `falcon_flow/` are reused on a rerun once complete (`draws.npz` + `result.json`). A job killed before
that point redoes the 2 M simulations and the training.

### Stages 3-4, one source: waveforms and the final figure

Like stages 4-5 of the multi-source pipelines, with the final NIS posterior in place of Gibbs:

- `src/reconstruction.py` simulates the whitened signal for 500 SBI draws and 500 NIS draws resampled by weight
  (angles from their grid conditional) and stores the 5/50/95 % bands of h and h - h_inj in `<run>/recon.npz`.
- `src/plot.py compare` draws `<run>/compare_1src.png` in the layout of the paper's Radler figure: the corner of SBI
  and SBI + NIS with the NIS ESS, and the A/E waveform panels from 3 h before to 20 min after the merger and from
  40 min before to 15 min after it. An injection shows the whole day and 3 h before to 20 min after the merger
  instead, with a title giving its index and optimal SNR (`meta.json`).
- Injections, stage 5: `src/plot.py report --runs OUTPUT_BASE` collects the latest finished run of every injection
  into `OUTPUT_BASE/report.pdf`: ESS against SNR, the table of index, SNR, ESS, k-hat and selected flow
  (`report.csv`), then the `compare_1src.png` of every injection. Every array task rewrites it when it finishes, so
  after the last task it holds the whole campaign. Rebuild it by hand with the same command.

Both need the observation's `components.npz` (the injected signal h_inj). `data.py` writes it for the injections,
and for Radler when `LDC1-1_MBHB_v2_FD_noiseless.hdf5` is present. Without it the pipeline skips the two stages with
a warning; the refinement results are complete either way.

### Stages 2-5, N sources: falcon -> Gibbs

The joint posterior of N overlapping sources (9 N dimensions) is sampled by Gibbs block sampling with independence
SIR moves (`src/gibbs.py`):

1. **Block flows.** For each source k, a fresh single-source flow is trained on 1 M simulations (400k steps, at
   most 20 min) from a qcflat proposal around falcon's node k. `block_k.pt` files are reused when present, including
   with `--reuse-flows <dir>`.
2. **Gibbs sweeps.** 512 chains start from falcon's posterior draws. Each sweep updates every source k in turn:
   - the residual is r = x - sum of the other sources' current signals;
   - the i-SIR move draws K - 1 = 7 candidates from block flow k, conditioned on r, adds the current state, and picks
     one of the K by weight L(r | theta_k) N(u_k) / q_k(u_k | r). The source's phi0/psi are marginalised on the grid,
     and candidates outside the prior box or the t_c order get zero weight;
   - phi0_k and psi_k are then drawn exactly from their grid conditional.

   There are 120 sweeps, 20 of which are burn-in. During the first 10 sweeps the current state is left out of the
   candidates, which pulls chains that started in the tails into the bulk.
3. **Outputs.** `draws.npz` (the post-burn-in chain states in SSB coordinates), per-source MCMC ESS and split R-hat
   (`summary.txt`, `result.json`), and the block IS ESS.

The final method for N sources is falcon -> Gibbs. No NIS or refinement runs for N > 1.

`src/reconstruction.py` simulates the whitened A/E signal of each source for 500 posterior draws of SBI (falcon) and
of Gibbs, with the angles drawn from their grid conditional. It stores the 5/50/95 % bands. `src/plot.py compare`
draws the final figure:

- the corner of all 9 N parameters, SBI vs Gibbs;
- the per-source MCMC ESS;
- the reconstruction panels at the top right.

## Running

```bash
# Radler
python src/data.py --radler
sbatch submit_radler.sbatch

# injections (Slurm array; index = injection number)
python src/data.py --injections 100
sbatch submit_injections.sbatch                 # all 100, at most 24 at a time
sbatch --array=13,80 submit_injections.sbatch   # selected ones
INJECTION=13 bash submit_injections.sbatch      # without Slurm

# two / three overlapping sources
python src/data.py --sources 2 && sbatch submit_2src.sbatch
python src/data.py --sources 3 && sbatch submit_3src.sbatch
```

Options are environment variables. Export them and submit with `sbatch --export=ALL`. The full list is in the
header of `scripts/pipeline.sh`. The common ones:

| variable        | effect                                                                                   |
|-----------------|------------------------------------------------------------------------------------------|
| `SMOKE=1`       | plumbing test of every stage: 900 s training, tiny refinement / Gibbs (`--time=01:00:00`) |
| `EXISTING_RUN`  | skip stages 0-1 and rerun the rest on a finished falcon run                              |
| `TIMEOUT`       | training time in s (1 source 14400, 2 sources 18000, 3 sources 23400)                    |
| `FRAME`         | `lframe` (default) or `ssb`                                                              |
| `OVERRIDES`     | falcon config overrides, e.g. `graph.z.estimator.max_rounds=50`                         |
| `GIBBS_ARGS`    | e.g. `--sweeps 300 --burn 50`, `--reuse-flows <run>/gibbs`                              |
| `COMPARE_ARGS`  | e.g. `--ns ns.npz --ns-recon ns_recon.npz` (nested-sampling overlay)                     |
| `LOCAL_12GB=1`  | settings of the 12 GB workstation runs (see below)                                       |
| `FALCON_PREFLIGHT_ONLY=1` | only check that torch and JAX compute on the GPU (`scripts/preflight.py`)      |

Without Slurm, run `bash submit_radler.sbatch` (and likewise for the others) on a GPU machine. The `#SBATCH` lines
are comments to bash.

### A 12 GB GPU

`LOCAL_12GB=1` applies the settings with which the paper's runs fit on an RTX 3080 Ti:

- **All runs:**
  - one actor per simulator node;
  - the training buffer in host memory (`cache_on_device=false`);
  - simulator chunk 64 in the refinement and in Gibbs (`REFINE_SIM_CHUNK`);
  - the SVD eigendecomposition on the CPU (`REFINE_EIGH_CPU`).
- **N sources, additionally:** smaller simulator, tokenizer, validation and evaluation chunks.
- **3 sources, additionally:** `FAST_GRAPH=0` and `FAST_EMBED_BF16=1`.

Set `FALCON_CUDNN_LIB` if the environment's cuDNN is older than 9.8 (see the README).

## Run times (H100 unless noted)

| pipeline       | training | stage 2+          | total     |
|----------------|----------|-------------------|-----------|
| Radler / injection | 4 h (TIMEOUT) | refine + NIS ~1 h | ~5 h |
| 2 sources      | ~3-5 h   | Gibbs ~1 h        | ~6 h      |
| 3 sources      | ~5.7 h   | Gibbs ~1.5 h      | ~8.5 h (RTX 3080 Ti: ~10 h + 3 h) |
