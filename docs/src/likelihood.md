# `likelihood.py`

The exact likelihood of the project: the Whittle likelihood of the whitened A/E data, with the coalescence phase
phi0 and the polarisation angle psi of every source marginalised on a fine angle grid. It is the target of every
step that has to be exact with respect to the data:

- the importance weights of the single-source refinement and NIS (`refine.py`, stage 2);
- the i-SIR weights and the angle draws of the Gibbs sampler (`gibbs.py`, stage 3);
- the angle draws of the posterior waveform reconstruction (`reconstruction.py`, stage 4).

The tests (`tests/test_likelihood.py`) check it against direct simulation and full enumeration. The module imports
`coordinates` (column layout) and, inside `MarginalLogL.__init__`, `simulator` (the `CleanSignal` node that makes
the basis waveforms). The computations run in torch float64, on the GPU when one is available.

## Usage

```python
import numpy as np
import coordinates as C
from likelihood import MarginalLogL, outside_box

x = np.load("data/radler/x_obs_ours_1d.npy")                        # (2, 8640) float32
z = np.load("data/radler/z_true_1d.npy").astype(np.float64)[None]    # (1, 11) SSB

L = MarginalLogL(x, n_sources=1)            # grid 5760, device: cuda if available
L(z[:, C.FREE])                             # (1,) log L marginalised over phi0, psi
L.direct(z)                                 # -sc|x - h|^2 / 2 at the true phi0, psi (simulation)

# two sources: the outer source's angles are importance-sampled
x2 = np.load("data/two_source_ovl/x_obs.npy")
z2 = np.load("data/two_source_ovl/z_true.npy").astype(np.float64)[None]       # (1, 22)
L2 = MarginalLogL(x2, n_sources=2, k_outer=32, seed=0)
val, rel_se, sd = L2(z2[:, C.free_cols(2)], return_diag=True)

# Gibbs pieces: one source on residual data r = x - (other sources)
import torch
R = torch.as_tensor(L.x, device=L.dev)[None]   # (m, 17280) residual rows (here: the data itself, m = 1)
W = L.basis(z[:, C.FREE])                   # (m, 4, 17280) basis waveforms, torch, on the device
ll = L.logl_rows(W, R)                      # (m,) marginal log L without -sc|R|^2/2
h = L.signal(W, L.sample_angles(W, R))      # (m, 17280) signal at angles drawn from the grid conditional

mask = outside_box(z[:, C.FREE], bounds)    # bounds: (11 N, 2), e.g. run.Run(...).bounds
```

On a CPU, use a small `grid` (the tests use 12 and 48). There is no command line.

## Inputs and outputs

- **Observation** `x_obs`: any array with 2 x 8640 entries (A then E, whitened, 10 s cadence). Stored flattened as
  `self.x`, float64, shape `(D,)` with `D = 17280`.
- **Parameters.** `__call__` takes the free SSB parameters `zf` of shape `(rows, 9 N)`: the 9 `coordinates.FREE`
  columns of each source, source after source (`z[:, C.free_cols(N)]`). `direct` and `quadratic` take full SSB
  `(rows, 11 N)` rows including phi0 and psi. `basis` takes `(rows, 9)` of one source. All parameters must be in
  the **SSB frame** (`simulator.CleanSignal` reads SSB coordinates). Convert L-frame draws with
  `coordinates.to_ssb` first.
- **Outputs.** `__call__` returns a float64 NumPy array `(rows,)` of log L (natural log, including the
  `-sc |x|^2 / 2` term), plus `rel_se`, `sd` `(rows,)` with `return_diag=True`. The Gibbs helpers return torch
  float64 tensors on `self.dev`.
- **Normalisation.** log L = `-sc |x - h|^2 / 2`, with no `log det` constant. The angle marginal is the average of L
  over the uniform prior of (phi0, psi), so it is a likelihood on the 9 N free parameters with the same constant.
- **Files.** None.

## How it works

### Data model

The whitening chain of [`simulator.py`](simulator.md) makes the noise white with unit variance per time sample, so
the Whittle log-likelihood of N sources is

    log L = -sc |x - sum_k h_k|^2 / 2,    sc = 2 M / n

with `M` the number of frequency bins in the analysis band and `n = 8640` (`ObservationPipeline.exponent_scale`;
`sc = 0.2625` for this pipeline). `|.|^2` is the plain Euclidean norm over the 17280 samples of A and E.

### Bilinear form in the angles

IMRPhenomD has only the (2, 2) mode, so the whitened signal of one source depends on phi0 and psi only through
`a = (cos 2 phi0, sin 2 phi0)` and `b = (cos 2 psi, sin 2 psi)`, and it is bilinear in them:

    h(phi0, psi) = sum_j g_j W_j,    g = (a_0 b_0, a_0 b_1, a_1 b_0, a_1 b_1)

The four basis waveforms `W_j` are the signal simulated at `(phi0, psi) = (UI[j], VI[j]) * pi/4`, i.e. at
`(0, 0), (0, pi/4), (pi/4, 0), (pi/4, pi/4)` (`BASIS_PHI0`, `BASIS_PSI`), where `g` is the unit vector `e_j`.
`waveforms` builds them: for every row of `zf` and every source it fills the 11 columns (free columns from `zf`,
phi0 and psi from the basis table), simulates all `4 N rows` signals with `simulator.CleanSignal`, and returns N
arrays `(rows, 4, D)`.

With the data projections `XB_j = <W_j, x>` and the Gram matrix `G_jk = <W_j, W_k>`, one source has

    log L(phi0, psi) = -sc |x|^2 / 2 + sc g . XB - (sc / 2) g^T G g.

### Rank-6 grid form

Let `F(alpha) = [1, c, s, c^2, c s, s^2]` with `c = cos 2 alpha`, `s = sin 2 alpha`. Then `a_u = F(phi0)[1 + u]`
and `a_u a_u' = F(phi0)[3 + u + u']`, and likewise for b. The log-likelihood is therefore a bilinear form in
`F(phi0)` and `F(psi)`:

    l(phi0, psi) = F(phi0)^T M F(psi),

    M[1 + UI_k, 1 + VI_k]                 += sc XB_k                    (k = 0..3)
    M[3 + UI_k + UI_j, 3 + VI_k + VI_j]   += -(sc / 2) G_kj             (k, j = 0..3)
    M[0, 0]                                = -(sc / 2) |x|^2            (single-source __call__ only)

(`_M`). On the uniform grid `alpha_i = i pi / G`, `i = 0..G-1`, the whole `G x G` log-likelihood surface is
`F M F^T` with `F` of shape `(G, 6)`: two matrix products with an inner dimension of 6 (`_grid`), so the surface
has rank at most 6. a and b have period pi in their angle, so the grid over `[0, pi)^2` covers the full priors
(phi0 uniform on `[0, 2 pi)`, psi uniform on `[0, pi)`). The marginal over the uniform angle prior is the grid mean:

    log L_marg = logsumexp_{i,j} l(alpha_i, alpha_j) - log G^2.

The default `G = 5760` resolves the phi0/psi peak at the Radler SNR (390). One `(G, G)` float64 grid is 265 MB.

### One source (`__call__` with N = 1)

Exact up to the grid. Rows are processed in batches of `batch` (default 256) for the waveforms, and in sub-batches
of `sub` (default 8) grids at a time for the logsumexp.

### N sources (`__call__` with N >= 2, `_one`)

Write `A_i(g_i) = sc g_i . XB_i - (sc/2) g_i^T G_ii g_i` (source i alone) and `G_ij = <W_i, W_j>` (the cross Grams,
`_grams`). Without the `|x|^2` term,

    l(g_1, ..., g_N) = sum_i A_i(g_i) - sc sum_{i<j} g_i^T G_ij g_j.

The cross terms couple the sources' angles, so the 2 N-dimensional grid sum does not factorise. `_one` evaluates it
point by point (index the sources 0..L, with `L = N - 1` the last one):

1. **Angle modes.** `g_0*` maximises source 0 alone on the grid. Each next source i maximises its conditional
   surface with data `XB_i - sum_{j<i} G_ij g_j*`. For N > 2 one more sweep updates every source given all the
   others' current modes (`_argmax_g`).
2. **Outer proposals.** For each outer source `i < L`, its conditional grid with every other source at its mode is

       P_i(g) = A_i(g) + pat_i(g),    pat_i(g) = -sc g . sum_{j != i} G_ij g_j*.

   `lz_i = logsumexp P_i`. `k_outer` indices are drawn i.i.d. from the normalised grid distribution
   `q_i = exp(P_i - lz_i)` by inverse CDF (`torch.searchsorted` on the cumulative sum, uniform numbers from
   `self.gen`).
3. **Exact inner marginal.** For each joint outer draw, the last source is summed exactly on the grid with data
   `XB_L - sum_{i<L} G_iL g_i`:

       inner = logsumexp_grid(...) - log G^2.

4. **Importance weights.** Target over proposal, with the `A_i` cancelling:

       d = -sum_{i<L} pat_i(g_i) - sc sum_{i<j<L} g_i^T G_ij g_j + inner,

       log L_marg = sum_{i<L} lz_i - L log G^2 + log( (1/k) sum_draws exp(d) ) - (sc/2) |x|^2.

The estimate of `L_marg` (not of its log) is unbiased for the grid marginal. The diagnostics are
`rel_se = std(w) / mean(w) / sqrt(k)` with `w = exp(d - max d)`, and `sd = std(d)`. Both are NaN for
`k_outer = 1`.
Rows are processed in batches of `batch` (default 64) for the waveforms, then one point at a time. The inner grids
are computed `inner_chunk = 4` at a time.

### Single source on residual data (Gibbs pieces)

Given the other sources, source k's conditional is the single-source problem on the residual
`r = x - sum_{j != k} h_j`. `basis` gives its `W`, `_block_M` forms `M` with `XB = W r` and `G = W W^T` per row.

- `logl_rows(W, R)`: `logsumexp_grid - log G^2` per row, **without** `-sc |r|^2 / 2`. That term is the same for all
  candidates of one chain, so it cancels in i-SIR.
- `sample_angles(W, R)`: an exact draw from the grid conditional of (phi0, psi). It draws the phi0 index from the
  marginal `softmax(logsumexp over psi)`, then the psi index from `softmax(grid[i_phi0])`, both with
  `torch.multinomial` and `self.gen`. It returns `g (m, 4)`, not the angles.
- `signal(W, g)`: `h = sum_j g_j W_j` per row.

### Checks

- `direct(z_ssb)`: `-sc |x - sum_k s_k|^2 / 2` from a direct simulation at the given angles.
- `quadratic(z_ssb)`: the same from the four-waveform decomposition. It checks the bilinear form and the cross terms.
- `brute_force(zf_one, grid)`: the exact grid marginal at one point, all `(grid^2)^L` outer angle combinations
  enumerated in chunks of 4096 and the last source summed on the grid. It is feasible only on coarse grids.

The tests require `direct == quadratic` (rtol 1e-6, atol 1e-3), `__call__ == brute_force` for one source (relative
1e-6, grid 48), and the two-source IS estimate within `max(4 rel_se, 0.05)` of enumeration (grid 12,
`k_outer = 512`).

## API reference

### `class MarginalLogL`

```python
MarginalLogL(x_obs, n_sources=1, *, grid=5760, k_outer=32, device=None, chunk=128, seed=0, signal_padding=1)
```

- `x_obs`: the observation (2 x 8640 entries).
- `n_sources`: N.
- `grid`: G, points per angle.
- `k_outer`: default number of outer angle draws per point (N >= 2).
- `device`: torch device. `None`, or a `cuda` device when CUDA is unavailable, gives `cuda` if available, else
  `cpu` (`_device`).
- `chunk`: rows per jitted simulator call (`simulator.CleanSignal(chunk=...)`).
- `seed`: seed of `self.gen`, a `torch.Generator` on the device. It drives the outer-angle draws and
  `sample_angles`.
- `signal_padding`: as the run's `s` node (`Run.signal_padding`). It must match the simulator used in training.

Attributes: `x` (float64 `(D,)`), `node` (the `CleanSignal`), `n`, `scale` (sc), `xx` (`|x|^2`), `k_outer`, `dev`,
`grid`, `F` `(G, 6)`, `ab` `(G, 2)` (`(cos 2 alpha, sin 2 alpha)`), `gen`.

Methods:

- `__call__(zf, batch=None, k_outer=None, return_diag=False, sub=8)`: log L_marg at `(rows, 9 N)` free SSB
  parameters. Returns `(rows,)` float64, or `(out, rel_se, sd)` with `return_diag`. `rel_se` and `sd` are zero for
  N = 1. `batch` defaults to 256 (N = 1) or 64 (N >= 2).
- `waveforms(zf, n_sources=None) -> list`: N float64 NumPy arrays `(rows, 4, D)`, the basis waveforms.
- `basis(z9) -> Tensor`: `(rows, 9)` of one source -> `(rows, 4, D)` on the device.
- `logl_rows(W, R, chunk=8) -> Tensor`: `(m,)` single-source log L_marg of residual rows, without `-sc|R|^2/2`.
- `sample_angles(W, R) -> Tensor`: `(m, 4)` g at angles drawn from the grid conditional. It loops over rows (one
  `(G, G)` grid each) and advances `self.gen`.
- `signal(W, g) -> Tensor` (static): `(m, 4, D), (m, 4) -> (m, D)`.
- `direct(z_ssb) -> ndarray`: direct-simulation log L at full `(rows, 11 N)` SSB parameters.
- `quadratic(z_ssb) -> ndarray`: the same through the basis decomposition.
- `brute_force(zf_one, grid, chunk=4096) -> (float, MarginalLogL)`: exact enumeration on a coarse grid at one
  point `(1, 9 N)`. It also returns a shallow copy of this object set to that grid (it shares the simulator and
  the generator).

Private helpers: `_set_grid(grid)` (builds `F`, `ab`), `_M(XB, GR)` (the 6 x 6 matrices, `(r, 6, 6)`), `_grid(M)`
(`(r, G, G)` surfaces; rows index phi0, columns psi), `_g(idx)` (flat grid index -> g), `_argmax_g(data, Gii)`,
`_grams(Ws)` (data projections and all cross Grams), `_one(XB, GG, k_outer, inner_chunk=4)` (one N-source point,
returns `(log L without -sc|x|^2/2, rel_se, sd)`), `_block_M(W, R)`.

### `outside_box(zf, bounds) -> ndarray`

Boolean `(rows,)`: rows of `(rows, 9 N)` free parameters outside the `(11 N, 2)` box `bounds` (only the free
columns are compared), with a tolerance of `1e-6` times each column's width. `refine.py` and `gibbs.py` give such
rows zero weight. Pass the bounds from `Run.bounds`.

### `_device(device) -> torch.device`

See the constructor.

## Constants, seeds and environment variables

- `UI = (0, 0, 1, 1)`, `VI = (0, 1, 0, 1)`: basis j sits at `(phi0, psi) = (UI[j], VI[j]) * pi/4`, `g_j = a_UI b_VI`.
- `BASIS_PHI0 = [0, 0, pi/4, pi/4]`, `BASIS_PSI = [0, pi/4, 0, pi/4]`.
- Defaults: `grid = 5760`, `k_outer = 32`, `chunk = 128`, `seed = 0`. Callers: `refine.py` passes
  `grid = RECIPE["evaluation"]["angle_grid"]` (5760). `gibbs.py` and `reconstruction.py` use one-source instances
  with their own `--grid` and `--seed` (Gibbs: 5760, seed 20261209, `k_outer = 1`).
- The only randomness is `self.gen` (outer draws, `sample_angles`). Results are reproducible for a fixed seed and
  call sequence on the same device.
- No environment variables are read here. The simulator's import-order rule applies (see [data.md](../data.md)).

## Pitfalls

- **SSB frame only.** `__call__`, `basis`, `direct` and `quadratic` interpret parameters as SSB. Passing L-frame
  draws gives a wrong likelihood and no error.
- **Free columns, source-major.** `__call__` wants `(rows, 9 N)` as `z[:, C.free_cols(N)]`, not `(rows, 11 N)`.
- **Memory.** Each `(G, G)` grid is 265 MB at G = 5760. `__call__` (N = 1) holds `sub = 8` grids, `logl_rows`
  `chunk = 8`, `_one` four inner grids, plus intermediates. Lower `sub`/`chunk` on small GPUs. On a CPU, G = 5760
  is very slow; use a small grid for experiments.
- **Float32 waveforms.** The simulator returns float32 signals (`simulator._Node._padded`). The basis is upcast to
  float64, so the algebra is float64 but the waveforms carry float32 rounding. `direct` and `quadratic` agree to
  ~1e-5 nat on the Radler truth.
- **N >= 2 is stochastic.** The value depends on `k_outer` and `self.gen`. Use `return_diag=True` and check `rel_se`
  if the outer sources' conditionals are far from their modes. With `k_outer = 1`, `rel_se` and `sd` are NaN (and
  torch warns about `std()` with zero degrees of freedom).
- **`logl_rows` omits `-sc |R|^2 / 2`.** Its values are comparable only between candidates that share the same
  residual row.
- **`sample_angles` returns g**, the four products `(a_0 b_0, a_0 b_1, a_1 b_0, a_1 b_1)`, not (phi0, psi). The
  angles are not recoverable uniquely, and they are not needed: `signal(W, g)` gives the waveform.
- **Grid marginal.** All results are marginals over the discrete grid, not the continuum integral. G = 5760 is
  converged at the Radler SNR, but louder signals need a finer grid.
- **Model assumption.** The four-waveform decomposition holds because the waveform has only the (2, 2) mode. A
  waveform with higher modes would break the bilinear form. `quadratic` against `direct` is the check.
