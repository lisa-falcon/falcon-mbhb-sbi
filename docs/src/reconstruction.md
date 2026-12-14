# `reconstruction.py`

The posterior waveform reconstruction: stage 4 of the multi-source pipelines and stage 3 of the single-source ones.
For a few hundred posterior draws of each method (SBI = falcon's draws; Gibbs = the chain states of
[`gibbs.py`](gibbs.md) for N sources; NIS = the final NIS draws of [`refine.py`](refine.md) for one source), it
simulates the whitened total A/E signal h = sum_k h_k(theta_k). Each source's (phi0, psi), which is marginalised in the posterior, is drawn
from its grid conditional given the data and the other sources. The module stores pointwise 5/50/95 % quantiles of
h and of h - h_inj, where h_inj is the injected clean signal. The result `recon.npz` is the input of the waveform
panels of the comparison figure ([`plot.py`](plot.md) `compare`). The module imports [`run.py`](run.md) (`Run`,
`DEV`), [`likelihood.py`](likelihood.md) (`MarginalLogL`: basis waveforms, angle draws, signals),
[`coordinates.py`](coordinates.md) and [`report.py`](report.md). It needs the `components.npz` next to the
observation, which [`data.py`](data.md) writes for every data set (Radler only with the LDC noiseless file).

## Usage

```bash
python src/reconstruction.py --run-dir RUNDIR [--gibbs-dir DIR | --refine-dir DIR] [--methods ...] [--n 500]
                             [--grid 1440] [--sweeps 3] [--batch 50] [--seed 20261209] [--out FILE]
```

| flag | default | meaning |
|---|---|---|
| `--run-dir` | required | the falcon run |
| `--gibbs-dir` | `None` -> `<run dir>/gibbs` | N sources: folder with Gibbs' `draws.npz` |
| `--refine-dir` | `None` -> `<run dir>/refine` | one source: folder with refine.py's `nis_weights.npz` |
| `--methods` | `sbi,gibbs` (N sources), `sbi,nis` (one source) | comma-separated subset of `sbi`, `gibbs`, `nis` |
| `--n` | 500 | posterior draws per method |
| `--grid` | 1440 | (phi0, psi) grid size per axis for the angle draws |
| `--sweeps` | 3 | Gibbs sweeps over the angle pairs after the sequential pass (ignored for one source) |
| `--batch` | 50 | draws simulated together |
| `--seed` | 20261209 | seed of the angle draws (`MarginalLogL` generator) and of the NIS resampling |
| `--out` | `None` -> `<run dir>/recon.npz` | output file |

`scripts/pipeline.sh` runs it after Gibbs (N sources) or after refine.py (one source), bounded at 30 min and tried
at most twice (against a rare JAX/torch start-up hang):

```bash
timeout 1800 "$PY" -B src/reconstruction.py --run-dir "$RUNDIR" --gibbs-dir "$GDIR" --out "$RECON" $RECON_ARGS
timeout 1800 "$PY" -B src/reconstruction.py --run-dir "$RUNDIR" --refine-dir "$RDIR" --out "$RECON" $RECON_ARGS
#   RECON=$RUNDIR/recon.npz; SMOKE=1: RECON=$RUNDIR/recon_smoke.npz, RECON_ARGS="--n 40 --batch 20"
```

For one source the pipeline skips this stage and the figure, with a warning, when the observation has no
`components.npz` (Radler without the LDC noiseless file).

A failure here is only a warning. The comparison figure is then drawn without the bands.

## Inputs and outputs

**Read:**

- `Run(run_dir)`: `x_obs` (2, 8640), `n_sources`, `signal_padding`, falcon's draws (`falcon_draws()`, SSB,
  (rows, 11 N)).
- `run.scenario()`: the `components.npz` next to the observation, with `s` (N, 2, T) clean signals, `noise` (2, T)
  and `z_true`. Without it the script stops (`SystemExit`).
- `<gibbs dir>/draws.npz`, key `z_ssb` (rows, 11 N). If the file is missing, the Gibbs method is skipped with a log
  line.
- `<refine dir>/nis_weights.npz`, keys `samples` (rows, 9; free SSB columns) and `logw`. If the file is missing or
  all weights are zero, the NIS method is skipped with a log line.

**Written:** `recon.npz` (`np.savez_compressed`), with T = 8640:

| key | shape | content |
|---|---|---|
| `quantiles` | (3,) | `[5, 50, 95]` |
| `n_draws` | () | `--n` (the requested number, see Pitfalls) |
| `angle_grid` | () | `--grid` |
| `sweeps` | () | `--sweeps` |
| `seed` | () | `--seed` |
| `methods` | (M,) | names of the methods actually reconstructed |
| `noise_std` | (2,) | std over time of the injected noise realisation, per channel (A, E) |
| `<m>_h_q` | (3, 2, T) float32 | 5/50/95 % pointwise percentiles of the total whitened signal h over the draws |
| `<m>_err_q` | (3, 2, T) float32 | the same for h - h_inj |

`<m>` is `sbi`, `gibbs` or `nis`. The axes are (quantile, channel A/E, time sample) on the fixed 10 s, one-day window.
Nothing is reused on rerun; the file is overwritten.

Log output:

- the consistency check `|x - (sum h_inj + noise)|_max`, which should be at floating-point level;
- per method, the number of draws, the time, and the mean squared residual `mean |h - h_inj|^2` over draws, summed
  over both channels and all samples.

## How it works

1. `L = MarginalLogL(x_obs, 1, grid=1440, seed=seed, device=DEV, signal_padding=run.signal_padding)` is a
   single-source likelihood object. Only its waveform and angle pieces are used. `xo` is the flattened observation
   (2 T,), and h_inj = sum over sources of the clean signals of `components.npz`.
2. **Draws.**
   - `sbi`: the first `n` rows of `run.falcon_draws()`. For N sources, each saved falcon draw holds one independent
     draw per node, so this is the product of the node marginals.
   - `gibbs`: `z_ssb` from `draws.npz`, thinned to `n` rows at the evenly spaced indices
     `linspace(0, rows - 1, n).round()`.
   - `nis` (one source): `n` rows of `nis_weights.npz` drawn with replacement with probabilities equal to the
     normalised weights (`np.random.default_rng(seed).choice`), as in the paper's Radler figure.
   - Only the free columns are used; phi0 and psi in the stored rows are ignored.
3. **Signals.** In batches of `batch` draws, for every source k:

       W_k = L.basis(z[:, 11k:11k+11][:, FREE])

   gives the 4 basis waveforms (m, 4, 2 T) at (phi0, psi) in {0, pi/4}^2. The whitened signal is bilinear in
   (cos 2 phi0, sin 2 phi0) and (cos 2 psi, sin 2 psi), so h_k(alpha) = sum_j g_j(alpha) W_kj (`likelihood.py`).
4. **Angles** (`angle_gibbs`):
   - Sequential pass: for k = 1..N, alpha_k is drawn from the grid conditional given R = x - sum_{j<k} h_j (for
     k = 1, R = x).
   - Then `sweeps` Gibbs sweeps: for each k, alpha_k is redrawn given R = x - sum_{j != k} h_j. For one source
     there are no sweeps: the single draw given x is already exact.
   - Each draw is exact on the G x G grid (`MarginalLogL.sample_angles`: the phi0 index from the psi-marginal, then
     psi given phi0). The conditional density is exp(sc <h(alpha), R> - sc |h(alpha)|^2 / 2).
   - The function returns h = sum_k h_k (m, 2 T).
5. **Quantiles.** H (draws, 2, T). The script stores `np.percentile(H, [5, 50, 95], axis=0)` and the same for
   H - h_inj.

The angles here are not the Gibbs chain's own angles (`gibbs.py` does not store them) and not falcon's. They are
fresh draws from the conditional p(alpha | theta, x), so the bands reflect the full posterior including the
marginalised angles. For N > 1 the angle pairs are coupled through the cross terms. The draws then come from a short
Gibbs chain (the sequential pass plus `sweeps` sweeps), not exact joint draws.

## API reference

### `angle_gibbs(L, Ws, xo, sweeps) -> Tensor`

- `L`: a `MarginalLogL`.
- `Ws`: list of N basis tensors (m, 4, D).
- `xo`: the observation (D,) on the device.
- Returns the total signal (m, D) after a sequential pass and `sweeps` sweeps of angle draws.
- Uses and advances `L.gen`.

### `nis_draws(refine_dir, n, seed) -> ndarray | None`

`n` rows (11 columns, SSB; phi0 = pi and psi = pi/2 as placeholders) resampled from `<refine_dir>/nis_weights.npz`
by weight; `None` if the file is missing or has no positive weight.

### `reconstruct(run_dir, gibbs_dir=None, methods=None, n=500, grid=1440, sweeps=3, batch=50, seed=20261209, out=None, refine_dir=None) -> Path`

The whole stage; it returns the path written. `methods=None` means `("sbi", "gibbs")` for N sources and
`("sbi", "nis")` for one. It raises `SystemExit` without `components.npz`, for an unknown method name, or for `nis`
on a multi-source run. It skips `gibbs` or `nis` with a log line when their input file is missing.

### `main(argv=None)`

The CLI. `--methods` is split on commas.

## Constants, seeds and environment variables

- Defaults: `n=500`, `grid=1440` (coarser than the 5760 of the likelihood stages; the angles only shape the bands),
  `sweeps=3`, `batch=50`, `seed=20261209` (the Gibbs default seed).
- All random angle draws come from `L.gen`, a torch generator on `DEV` seeded with `seed`. A rerun on the same
  hardware reproduces the file.
- No environment variables are read here. `pipeline.sh` wraps the call in `timeout 1800` with one retry.

## Pitfalls

- **It needs `components.npz`.** `python src/data.py` writes it for every data set; for Radler only when
  `LDC1-1_MBHB_v2_FD_noiseless.hdf5` is present (see [`data.py`](data.md)). Without it the script stops.
- **Fewer draws than requested.** `n_draws` records the requested `n`. If falcon has fewer than `n` draws, `sbi`
  uses all of them. If Gibbs has fewer than `n` rows, the evenly spaced indices repeat rows.
- **Thinning spans chains, not time.** The Gibbs thinning is over the flattened, sweep-major `samples` order, so the
  500 rows are spread over sweeps and chains rather than taken from one chain.
- **Pass the Gibbs folder.** The default `--gibbs-dir` is `<run dir>/gibbs`. For a smoke run or a custom `--out` of
  `gibbs.py`, pass `--gibbs-dir` explicitly; `pipeline.sh` does.
- **`err_q` is a signal error.** It is h - h_inj, not the data residual x - h (no noise in it). Compare it with the
  per-channel noise standard deviation `noise_std`, which the comparison figure draws as the grey 1 sigma band.
- **Only the total signal is stored.** Per-source bands are not saved; adding them requires keeping the
  per-source `Hs` inside `angle_gibbs`.
