# `plot.py`

All figures of the pipelines. Three command-line modes:

- `falcon`: corner plots of falcon's posterior draws (stage 2 of the multi-source pipelines; any number of sources).
- `compare`: the final figure of every pipeline (stage 5 for N sources, stage 4 for one source): a corner of SBI
  against the reference posterior, with the posterior waveform reconstruction in the upper right.
- `report`: the injection campaign in one PDF (stage 5 of the injection pipeline).

[`refine.py`](refine.md) also calls `single_source_corner` for its diagnostic `corner_nis_vs_sbi.png`.

## How it is used

```bash
python src/plot.py falcon  --run-dir RUNDIR [--truth z_true.npy] [--out DIR]
python src/plot.py compare --run-dir RUNDIR [--gibbs-dir DIR | --refine-dir DIR] [--recon recon.npz]
                           [--ns FILES] [--ns-recon FILE] [--params NAMES] [--out PNG]
python src/plot.py report  --runs OUTPUT_BASE [--out PDF]
```

- `--truth` (`falcon`): `.npy` with the 11 N true SSB parameters. `compare` takes the truth from `components.npz`.
- `--gibbs-dir` / `--refine-dir` / `--recon` (`compare`): default `<run>/gibbs`, `<run>/refine`, `<run>/recon.npz`.
- `--ns` (`compare`): optional nested-sampling samples to overlay (format below); `--ns-recon`: an `.npz` with key
  `bands` (3, 2, T), the 5/50/95 % quantiles of the NS total signal.
- `--params` (`compare`): comma-separated per-source parameters for the corner, e.g.
  `log10_Mc,cos_iota,lambda,sin_beta` (default all nine).

In the pipeline, `falcon` and `report` failures are warnings. A `compare` failure stops the multi-source pipeline
and is a warning in the single-source one. Extra `compare` arguments go in `COMPARE_ARGS`.

## What each figure shows

**`falcon`** writes to `<run>/plots/`:

- `corner_source<k>.png`: the 9 free parameters of source k (SSB, t_c in hours), filled 50 %/90 % contours, truth in
  magenta if `--truth` is given;
- `corner_cross.png` (N > 1): log10 Mc, log10 D_L and t_c of every source, to show cross-source correlations;
- `summary.txt`: median and 5-95 % interval per parameter (and the truth's quantile with `--truth`).

**`compare`** writes `<run>/compare_<N>src.png`:

- **Corner** (lower left) of the free parameters of every source, per source in the order D_L, cos ι, Mc, η, Δt_c,
  λ, sin β, a1, a2. Δt_c = t_c − t_c,true in seconds. 50 %/90 % contours, 1-d histograms, truth as black dashed
  lines. SBI (falcon) is sky blue; the reference posterior is orange dashed: Gibbs for N sources, the weighted final
  NIS posterior ("SBI + NIS") for one source. NS, if given, is magenta.
- **Waveforms** (upper right, from `recon.npz` of [`reconstruction.py`](reconstruction.md)), for channels A and E
  and two time windows: on top the data (grey), the injected signal (black dashed) and the SBI median; below,
  h − h_inj with each method's median and 90 % band against the noise 1σ band (grey). Vertical lines mark the true
  merger times. Windows:
  - N sources: the whole day, and 3 h before the first merger to 20 min after the last;
  - Radler: 3 h before to 20 min after t_c, and 40 min before to 15 min after t_c;
  - an injection (a `meta.json` next to the observation): the whole day, and 3 h before to 20 min after t_c. The
    figure also gets a title with the injection index and its optimal SNR (total, A, E).
- **Text**: "N overlapping sources" and, from Gibbs' `result.json`, the MCMC ESS per source (100 / max τ over the
  source's parameters, in % of the post-burn-in samples; "n/a" if undefined). For one source: the NIS ESS in %.

**`report`** writes `<runs>/report.pdf` and `report.csv`. It uses the latest finished run (with
`compare_1src.png` and `refine/summary.json`) of every injection under `--runs`. Pages: NIS ESS against SNR with ESS
classes, a table (index, SNR, ESS, k-hat, selected flow, run), then every injection's `compare_1src.png`.

### NS sample files (`--ns`)

Comma-separated files, SSB, t_c in Julian years from `TC_ABS` like every z in the code. Accepted: an `.npz` with one
array per parameter (`log10_Mc_1, eta_1, log10_DL_1, cos_iota_1, t_c_yrs_1, lambda_1, sin_beta_1, a1_1, a2_1, …_2`;
no `_k` suffix for one source) or a `samples` array (+ optional `weights`); an `.npy`; or a `.csv`/text table. The
columns are the 9 N free parameters (+ an optional weight column) or the full 11 N layout. Each file gets equal total
weight.

## Main classes and functions

- `falcon_corners(run_dir, truth=None, out=None)`: the `falcon` mode.
- `compare_figure(run_dir, gibbs_dir=None, recon=None, ns=None, ns_recon=None, out=None, refine_dir=None,
  params=None)`: the `compare` mode.
- `injection_report(runs_dir, out=None)`: the `report` mode.
- `single_source_corner(z_nis, w, z_sbi, truth, path, title, details="")`: quick NIS-vs-SBI corner.
- `corner_grid(fig, sets, truth, cols, labels, rect, ...)`: the weighted corner used by `compare`.
- `paper_style()`: the paper look (`src/mystyle.mplstyle` plus overrides); used by `compare` and `report`.

## Pitfalls

- **`compare` needs `components.npz`** next to the observation (truth, injected signal, noise); see
  [`data.py`](data.md).
- **Missing bands are not an error.** Without `recon.npz` the figure is drawn without the waveform bands and the SBI
  median; a message is printed.
- **The waveform panels need the JAX stack**: the time axis is built through [`simulator.py`](simulator.md).
- **LaTeX.** The paper style uses `text.usetex`; without a `latex` executable it falls back to mathtext.
- **Smoke figures look broken** for one source: the smoke NIS has few draws and an ESS of about 1.
