# `report.py`

Shared diagnostics and text output:

- importance-sampling diagnostics: effective sample size (ESS) and the PSIS Pareto k-hat;
- MCMC diagnostics: bulk and tail ESS and R-hat (Vehtari et al. 2021, via arviz);
- weighted quantiles and the posterior summary tables of `summary.txt`;
- timestamped logging and NaN-safe JSON writing.

[`refine.py`](refine.md) and [`gibbs.py`](gibbs.md) use it for their weights, chains and result files;
[`plot.py`](plot.md) uses the quantiles and tables.

## How it is used

```python
import report as R

R.log("stage 2 started")                                  # [HH:MM:SS] stage 2 started
d = R.weight_diagnostics(logw)                            # ess, efficiency, max_weight, khat, ...
w = R.normalized(logw)                                    # weights summing to 1
q05, q50, q95 = R.wquantile(z[:, 0], w, [0.05, 0.5, 0.95])

m = R.mcmc_diagnostics(chain[:, :, p])                    # chain: (n_iter, n_chain, n_param)

lines = R.summary_table({"NIS": (z_nis, w), "SBI": (z_sbi, None)}, truth)   # z: (rows, 11 N), SSB
R.write_json("result.json", d)
```

There is no command line.

## How it works

**Importance weights.** The log weights are normalised, `w_i ∝ exp(log w_i)`; non-finite entries get weight 0. The
self-normalised ESS is `(sum w)² / sum w² = 1 / sum w_i²`, and the efficiency is `ESS / n`. arviz's Pareto-smoothed
importance sampling (PSIS) adds `khat`, which flags a heavy tail of the weights (above 0.7 the estimate is
unreliable), and the ESS of the smoothed weights.

**MCMC chains.** For one parameter with chains `x (n_iter, n_chain)`, `mcmc_diagnostics` returns the bulk ESS
(rank-normalised), the tail ESS (5 % and 95 % quantiles), `ess = min(bulk, tail)`, `tau = n_iter n_chain / ess`
(samples per effective sample) and the rank-normalised split R-hat. All use split chains and include the
between-chain variance.

**Summary table.** For each source and free parameter: the weighted median and 5 %/95 % quantiles of every set, and,
with a truth, its value and its quantile in the first set. t_c is shown in hours.

## Main classes and functions

- `log(*msg)`: prints with a `[HH:MM:SS]` stamp and flushes.
- `write_json(path, obj)`: writes JSON atomically; NaN and inf become `null`, NumPy scalars become Python numbers.
- `normalized(logw)`, `ess_of(logw)`: normalised weights and their ESS.
- `weight_diagnostics(logw)`: `ess`, `efficiency`, `max_weight`, `n`, `n_finite`, `khat`, `ess_psis`
  (`psis_error` instead if arviz fails).
- `wquantile(x, w, q)`: weighted quantile(s); `w` need not be normalised.
- `mcmc_diagnostics(x)`: `ess_bulk`, `ess_tail`, `ess`, `tau`, `rhat` of one parameter.
- `display(z)`: a copy of `z (..., 11 N)` with t_c in hours.
- `summary_table(sets, truth=None, n_sources=1)`: text lines; `sets = {name: (z, weights or None)}`.

## Pitfalls

- **ESS measures the spread of the weights only.** It cannot see regions the proposal never visits; check `khat`
  too.
- **Non-finite log weights get weight 0**, `+inf` included. `n` and `efficiency` still count those rows.
- **`display` and `summary_table` need all 11 columns per source.** Passing only the 9 free columns rescales the
  wrong column; fill phi0 and psi with anything (they are not shown).
- **Constant chains.** `mcmc_diagnostics` returns NaN for a parameter whose chains never moved.
