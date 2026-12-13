# `report.py`

Shared diagnostics and text output. It contains:

- importance-sampling diagnostics: ESS and the PSIS Pareto k-hat;
- MCMC diagnostics: integrated autocorrelation time and split R-hat;
- weighted quantiles;
- the posterior summary tables printed in `summary.txt`;
- timestamped logging and NaN-safe JSON writing.

It is used by:

- [`refine.py`](refine.md): NIS weights, `summary.txt` / `summary.json`, `result.json`;
- [`gibbs.py`](gibbs.md): block IS ESS, autocorrelation times, R-hat, `result.json`;
- [`plot.py`](plot.md): `display`, `wquantile`, `summary_table`;
- [`reconstruction.py`](reconstruction.md) and [`flows.py`](flows.md): `log`.

It imports only [`coordinates.py`](coordinates.md) (`N_COLS`, `TC_COL`, `HOUR_YR`, `FREE`, `LABELS`), and arviz lazily
for PSIS.

## Usage

```python
import numpy as np
import report as R

R.log("stage 2 started")                                   # [HH:MM:SS] stage 2 started
d = R.weight_diagnostics(logw)                             # {'ess', 'efficiency', 'max_weight', 'n', 'n_finite',
                                                           #  'khat', 'ess_psis'}
w = R.normalized(logw)                                     # self-normalised weights, sum 1
q05, q50, q95 = R.wquantile(z[:, 0], w, [0.05, 0.5, 0.95])

tau = R.autocorr_time(chain[:, :, p])                      # chain: (n_iter, n_chain, n_param)
rhat = R.split_rhat(chain[:, :, p])

lines = R.summary_table({"NIS": (z_nis, w), "SBI": (z_sbi, None)}, truth)   # z: (rows, 11 N) SSB
print("\n".join(lines))
R.write_json("result.json", dict(ess=d["ess"], khat=d["khat"]))
```

There is no command line.

## Inputs and outputs

- **Log weights** `logw`: a `(n,)` float array. `-inf` marks zero weight (rows outside the prior box). `NaN` and
  `+inf` are also treated as zero weight.
- **Chains** `x`: `(n_iter, n_chain)` for one scalar parameter.
- **Parameter sets** for `summary_table` and `display`: `(rows, 11 N)` z in falcon's column order, SSB, with t_c in
  Julian years from `TC_ABS`. `display` converts t_c to hours.
- **Files.** `write_json` writes a JSON file through `<path>.tmp` and an atomic rename. Nothing is read.

## How it works

### Importance weights

The weights are `w_i = exp(logw_i - max logw)`, normalised to sum 1 (`normalized`). Then

    ESS = (sum w)^2 / sum w^2 = 1 / sum w_i^2,       efficiency = ESS / n.

`weight_diagnostics` also runs arviz's Pareto-smoothed importance sampling (`arviz.stats.psislw`) on the log weights:

- `khat`, the fitted generalised-Pareto shape, flags heavy right tails of the weights. Above 0.7 the estimate is
  unreliable.
- `ess_psis` is the ESS of the smoothed weights.

PSIS is a robustness check only. If it fails, the dict gets `psis_error` instead, and `khat` stays `None`.

### Weighted quantiles

`wquantile(x, w, q)`:

1. sorts x;
2. forms the normalised cumulative weights `c_i = sum_{j<=i} w_j / sum w`;
3. linearly interpolates `q` on `(c, x_sorted)`.

Values of q below `c_0` return the smallest x.

### Autocorrelation time

`autocorr_time(x)`, with `x` of shape `(n, chains)`:

1. Subtract each chain's mean.
2. Compute each chain's autocovariance with an FFT zero-padded to `2n` (`irfft(|rfft|^2)[:n]`, unnormalised), and
   average over chains.
3. Set `rho_k = acf_k / acf_0`.
4. Initial positive sequence: `tau = 1 + 2 sum (rho_k + rho_(k+1))` over `k = 1, 3, 5, ...`. The sum stops at the
   first pair whose sum is not positive.

The ESS of the chain is `n_iter n_chain / tau`. `gibbs.py` reports the joint MCMC ESS as
`(post-burn-in samples) / max_p tau_p`. On an AR(1) chain with phi = 0.9 (exact tau = 19), 20000 x 8 samples give
tau ≈ 18.5.

### Split R-hat

`split_rhat(x)` splits every chain into its first and second half (`n = n_iter // 2` each; an odd last iteration is
dropped), which gives `2 chains` chains of length n. With W the mean within-chain variance and `B = n Var(means)`,

    R-hat = sqrt( ((n - 1)/n W + B/n) / W ).

This is the classic split R-hat of Gelman et al., without rank normalisation.

### Summary table

For each source and each free parameter (`coordinates.FREE`), `summary_table` prints:

- the weighted median and 5 % / 95 % quantiles of every set;
- the truth, and `q(truth)`: the weighted fraction of the first set below the truth.

t_c is shown in hours.

## API reference

### `log(*msg)`

Prints `[HH:MM:SS]` and the arguments, and flushes stdout.

### `finite(obj)`

Recursively converts an object for JSON:

- non-finite floats become `None`;
- NumPy scalars become Python scalars;
- tuples become lists;
- dicts and lists are traversed.

Other objects are returned unchanged.

### `write_json(path, obj)`

Writes `json.dumps(finite(obj), indent=1, default=str)` plus a newline to `<path>.tmp`, then renames it over `path`.
Objects JSON cannot encode (e.g. Paths) are written as their `str`.

### `normalized(logw) -> ndarray`

Self-normalised weights `(n,)`. Non-finite entries get weight 0. The result is all zeros if no entry is finite.

### `ess_of(logw) -> float`

`1 / sum w^2` of the normalised weights, or 0 if no weight is finite.

### `weight_diagnostics(logw) -> dict`

Keys, passed through `finite`:

- `ess`;
- `efficiency` = `ess / n`;
- `max_weight`, the largest normalised weight;
- `n`, all entries;
- `n_finite`;
- `khat`, the PSIS k-hat, or `None`;
- `ess_psis` when PSIS succeeds, or `psis_error` when it fails.

### `wquantile(x, w, q)`

Weighted quantile(s) of a 1-d `x` with weights `w` (they need not be normalised) at `q` (scalar or array).

### `autocorr_time(x) -> float`

Integrated autocorrelation time of `x (n_iter, n_chain)`, in iterations. NaN if the lag-0 autocovariance is not
positive (constant chains).

### `split_rhat(x) -> float`

Split R-hat of `x (n_iter, n_chain)`. NaN if the within-chain variance is zero.

### `display(z) -> ndarray`

A float64 copy of `z (..., 11 N)` with every source's t_c column divided by `coordinates.HOUR_YR`, i.e. in hours
from `TC_ABS`.

### `summary_table(sets, truth=None, n_sources=1) -> list[str]`

Arguments:

- `sets`: `{name: (z (rows, 11 N), weights or None)}`. `None` means equal weights. The first set is the reference for
  the truth's quantile.
- `truth`: `(11 N,)` or `None`.

It returns text lines. For each source:

- a header `---- source k   <name>: median [5%, 95%] | ...`, plus `| truth, q(truth) in <first set>` when a truth
  is given;
- one line per free parameter, with `median [q05, q95]` for each set (6 significant digits) and `truth, q` (q with 3
  decimals);
- an empty line.

The parameter names are `coordinates.LABELS`, with t_c shown as `t_c [h]`.

## Constants, seeds and environment variables

None. The module is deterministic (PSIS included).

## Pitfalls

- **`ess` is the self-normalised ESS.** It measures the spread of the weights, not how well the proposal covers
  regions it never visits. Check `khat` as well: above 0.7 the ESS is not trustworthy.
- **`+inf` log weights are dropped**, not treated as dominant. A genuine `+inf` signals a bug upstream; look at
  `n_finite`.
- **`n` counts all rows**, including zero-weight ones. `efficiency` is therefore relative to all draws, including
  those outside the prior box.
- **Pairing in `autocorr_time`.** The pairs are `(rho_1 + rho_2), (rho_3 + rho_4), ...`, whereas Geyer's pairs start
  at lag 0, `(rho_0 + rho_1), (rho_2 + rho_3), ...`. Both are the same truncated sum `1 + 2 sum rho_k`, but they stop
  at a different lag parity. There is no monotone-sequence correction.
- **The MCMC diagnostics need many chains.** `gibbs.py` computes them on `(sweeps - burn, chains)` arrays with 512
  chains: it relies on many chains rather than long ones.
- **`display` assumes 11-column blocks.** Passing only the 9 free columns (`(rows, 9 N)`) rescales the wrong columns.
  `summary_table` likewise expects the full `(rows, 11 N)` z. Fill phi0 and psi with anything: they are not shown.
