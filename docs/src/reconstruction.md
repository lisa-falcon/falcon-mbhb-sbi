# `reconstruction.py`

The posterior waveform reconstruction: stage 4 of the multi-source pipelines and stage 3 of the single-source ones.
For a few hundred posterior draws of each method it simulates the whitened total signal h = Σ_k h_k(θ_k) in the A
and E channels and stores pointwise quantiles of h and of the error h − h_inj, where h_inj is the injected clean
signal. The result `recon.npz` feeds the waveform panels of the comparison figure ([`plot.py`](plot.md) `compare`).

The methods are:

- `sbi`: falcon's posterior draws;
- `gibbs` (N sources): the chain states of [`gibbs.py`](gibbs.md);
- `nis` (one source): the final NIS draws of [`refine.py`](refine.md), resampled by weight.

## How it is used

```bash
python src/reconstruction.py --run-dir RUNDIR [--gibbs-dir DIR | --refine-dir DIR] [--methods sbi,gibbs] [--n 500]
                             [--out FILE]
```

| flag | default | meaning |
|---|---|---|
| `--gibbs-dir` | `<run>/gibbs` | N sources: folder with Gibbs' `draws.npz` |
| `--refine-dir` | `<run>/refine` | one source: folder with `nis_weights.npz` |
| `--methods` | `sbi,gibbs` (N sources), `sbi,nis` (one source) | methods to reconstruct |
| `--n` | 500 | posterior draws per method |
| `--out` | `<run>/recon.npz` | output file |

`--grid` (1440, the (phi0, psi) grid per axis), `--sweeps` (3), `--batch` (50) and `--seed` (20261209) rarely need
changing. The pipeline runs it with a 30-minute time limit and one retry; a failure is only a warning, and the
comparison figure is then drawn without the bands.

The script needs the `components.npz` next to the observation (the clean signals and the noise of the data set),
which [`data.py`](data.md) writes. For Radler it exists only when the LDC noiseless file is present.

## How it works

1. **Draws.** `sbi`: the first `n` falcon draws. `gibbs`: `n` chain states, evenly spaced over `draws.npz`.
   `nis`: `n` draws resampled with replacement according to the NIS weights.
2. **Signals.** For every draw and source, the likelihood's basis waveforms ([`likelihood.py`](likelihood.md)) give
   h_k as a function of the source's (phi0, psi).
3. **Angles.** (phi0, psi) is marginalised in the posterior, so each source's angles are drawn from their grid
   conditional given the data and the other sources: one sequential pass (source k given the sources before it),
   then `--sweeps` Gibbs sweeps over the angle pairs (none for one source, where one draw is already exact).
4. **Quantiles.** Pointwise percentiles over the draws of h and of h − h_inj.

The log prints a consistency check |x − (Σ h_inj + noise)|_max (should be at round-off level) and, per method, the
mean squared error |h − h_inj|² averaged over the draws.

## Outputs

`recon.npz` (overwritten on every call), with T = 8640 samples of the one-day window and `<m>` = `sbi`, `gibbs` or
`nis`:

| key | shape | content |
|---|---|---|
| `<m>_h_q` | (3, 2, T) | 5/50/95 % pointwise quantiles of h (channels A, E) |
| `<m>_err_q` | (3, 2, T) | the same for h − h_inj |
| `<m>_h_sig` | (7, 2, T) | the −3σ, −2σ, −1σ, median, +1σ, +2σ, +3σ percentiles of h (`SIGMA_PCT`) |
| `<m>_h_range` | (2, 2, T) | pointwise minimum and maximum of h |
| `noise_std` | (2,) | standard deviation of the injected noise per channel |
| `methods`, `n_draws`, `angle_grid`, `sweeps`, `seed`, `quantiles` | | settings |

## Main classes and functions

- `reconstruct(run_dir, gibbs_dir=None, methods=None, n=500, ..., out=None, refine_dir=None)`: the whole stage;
  returns the path written.
- `angle_gibbs(L, Ws, xo, sweeps)`: draws every source's angles and returns the total signal.
- `nis_draws(refine_dir, n, seed)`: `n` weight-resampled NIS draws, or `None` if there are none.

## Pitfalls

- **`err_q` is a signal error**, h − h_inj, without noise. Compare it with `noise_std` (the grey 1σ band of the
  figure).
- **Missing inputs are skipped.** Without `draws.npz` or `nis_weights.npz` the method is left out with a log line;
  without `components.npz` the script stops.
- **For a smoke Gibbs run pass `--gibbs-dir`** (`gibbs_smoke/`); the default is `<run>/gibbs`.
- **Only the total signal is stored**, not per-source bands.
- **`n_draws` records the requested `n`.** If falcon has fewer draws, `sbi` uses all of them.
