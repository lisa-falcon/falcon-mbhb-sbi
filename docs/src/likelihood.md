# `likelihood.py`

The exact likelihood of the project: the Whittle likelihood of the whitened A/E data, with the coalescence phase
phi0 and the polarisation angle psi of every source marginalised on a fine angle grid. It is the target wherever a
result must be exact with respect to the data:

- the importance weights of the single-source NIS ([`refine.py`](refine.md));
- the i-SIR weights and angle draws of the Gibbs sampler ([`gibbs.py`](gibbs.md));
- the angle draws of the waveform reconstruction ([`reconstruction.py`](reconstruction.md)).

All algebra runs in torch float64, on the GPU when one is available.

## How it is used

```python
import numpy as np
import coordinates as C
from likelihood import MarginalLogL, outside_box

x = np.load("data/radler/x_obs_ours_1d.npy")                         # (2, 8640)
z = np.load("data/radler/z_true_1d.npy").astype(np.float64)[None]     # (1, 11), SSB

L = MarginalLogL(x, n_sources=1)        # 5760 x 5760 angle grid; use e.g. grid=48 on a CPU
L(z[:, C.FREE])                         # (1,) log L marginalised over phi0, psi
L.direct(z)                             # log L at the true phi0, psi, by direct simulation
```

For N sources pass `n_sources=N` and the free columns `z[:, C.free_cols(N)]`; `return_diag=True` also returns the
relative standard error of the estimate. `outside_box(zf, run.bounds)` flags rows outside the prior box. There is no
command line.

## How it works

1. **Data model.** The whitening chain of [`simulator.py`](simulator.md) makes the noise white with unit variance,
   so `log L = -sc |x - sum_k h_k|² / 2`, with `sc = 2M/n` from the simulator (0.2625 here). No constant is added.
2. **Four basis waveforms.** The waveform has only the (2, 2) mode, so one source's whitened signal is bilinear in
   `a = (cos 2phi0, sin 2phi0)` and `b = (cos 2psi, sin 2psi)`: `h = sum_j g_j W_j` with
   `g = (a0 b0, a0 b1, a1 b0, a1 b1)`. The `W_j` are the signals at `(phi0, psi)` in `{0, pi/4}²`. Four simulations
   per point therefore give the likelihood at every angle.
3. **Grid in one matrix product.** With `F(alpha) = [1, c, s, c², cs, s²]` (`c, s` of `2 alpha`), the log-likelihood
   is `F(phi0)ᵀ M F(psi)` with a 6 × 6 matrix `M` built from `<W_j, x>` and `<W_j, W_k>`. On a uniform `G × G` grid
   over `[0, pi)²` the whole surface is `F M Fᵀ`, and the marginal over the uniform angle priors is its mean:
   `log L_marg = logsumexp(grid) - log G²`. `G = 5760` resolves the phi0/psi peak at the Radler SNR (~390).
4. **N sources.** Cross terms `<W_i, W_j>` couple the sources' angles. The last source's angles are summed exactly
   on the grid; the other sources' angles are importance-sampled on the grid (`k_outer` draws from their
   conditionals at the other sources' angle modes). The estimate of `L_marg` is unbiased for the grid marginal.
5. **Gibbs pieces.** Given the other sources, one source's conditional is the single-source problem on the
   residual `r = x - sum_{j≠k} h_j`, evaluated row by row.

The tests (`tests/test_likelihood.py`) check the basis decomposition against direct simulation, and the grid
marginal and the N-source estimator against full enumeration on coarse grids.

## Main classes and functions

- `MarginalLogL(x_obs, n_sources=1, *, grid=5760, k_outer=32, device=None, seed=0, signal_padding=1)`; `seed`
  drives all random draws (outer angles, `sample_angles`); `signal_padding` must match the run's simulator.
  - `__call__(zf, return_diag=False)`: log L_marg at `(rows, 9 N)` free SSB parameters.
  - `basis(z9)`, `logl_rows(W, R)`, `sample_angles(W, R)`, `signal(W, g)`: one source on residual rows `R`
    (basis waveforms, marginal log L without `-sc|R|²/2`, an exact angle draw from the grid conditional, the
    signal).
  - `direct(z)`, `quadratic(z)`, `brute_force(zf, grid)`: checks at full `(rows, 11 N)` parameters.
- `outside_box(zf, bounds)`: boolean mask of rows outside the `(11 N, 2)` prior box (relative tolerance 1e-6).

## Pitfalls

- **SSB frame only.** All parameters are read as SSB. Convert L-frame draws with `coordinates.to_ssb` first; a
  wrong frame gives a wrong value and no error.
- **Free columns.** `__call__` takes `(rows, 9 N)` = `z[:, C.free_cols(N)]`, not the full `(rows, 11 N)`.
- **Memory.** One `G × G` float64 grid is 265 MB at G = 5760, and several are held at once. Lower `sub`/`chunk` on
  small GPUs; use a small grid on a CPU.
- **N ≥ 2 is stochastic.** Check `rel_se` from `return_diag=True`. `logl_rows` omits `-sc|R|²/2`, so compare its
  values only between candidates with the same residual.
- **`sample_angles` returns g**, the four products of `a` and `b`, not (phi0, psi). `signal(W, g)` gives the
  waveform.
