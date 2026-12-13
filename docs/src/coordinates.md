# `coordinates.py`

The parameter conventions of the whole project. It defines falcon's 11-column source vector `z` and its 9 free
columns, converts the time/sky/polarisation columns between the LISA frame (L-frame) and the Solar System
Barycentre (SSB) frame, converts between the per-node layout of the multi-source configs and the joint
`(rows, 11 N)` layout, and is the only bridge to `mbhb_ns` (the physics package of blackjax-mbhb): the column
mapping `z <-> theta11`, the LDC header -> `z` conversion, and the import order of rippleGW and mbhb_ns. It imports
nothing from this repository (only NumPy at module level; mbhb_ns, rippleGW and JAX lazily). Every other module of
`src/` uses it: [`simulator.py`](simulator.md) (frame conversion and `z_to_theta11` in the falcon nodes),
[`data.py`](data.md) (truths, ordering check), `priors.py`, `likelihood.py`, `run.py`, `refine.py`, `gibbs.py`,
`report.py`, `plot.py`, and the multi-source configs (`config_2src.yml`, `config_3src.yml` mention
`coordinates.chain_to_joint` for the `tc_range` of the `s` node).

## Usage

There is no command line. Typical calls:

```python
import numpy as np
import coordinates as C

z_ssb = np.load("data/radler/z_true_1d.npy").astype(np.float64)   # (11,)
z_l = C.ssb_to_lframe_z(z_ssb)                 # (1, 11), columns 5-8 in the L-frame
back = C.lframe_to_ssb_z(z_l)                  # (1, 11), SSB again (to ~1e-8, angles modulo their period)

C.to_ssb(draws, run_frame)                     # (rows, 11 N) in 'lframe' or 'ssb' -> SSB, source by source
C.free_cols(2)                                 # the 18 free columns of a 2-source z

joint = C.chain_to_joint([z1, z2, z3])         # node blocks (t_c1, v_2, v_3) -> (rows, 33), absolute ordered t_c
blocks = C.joint_to_chain(joint)               # and back

mbhb_ns = C.import_mbhb_ns()                   # the ONLY way to import mbhb_ns (rippleGW first)
theta = C.z_to_theta11(z_ssb)                  # (1, 11) in mbhb_ns PARAM_NAMES_11 order, SSB
```

## Inputs and outputs

No files are read or written. All functions take array-likes and return `float64` NumPy arrays (inputs are cast
with `np.asarray(..., dtype=np.float64)` and made 2-D with `np.atleast_2d`, so a single `(11,)` row comes back as
`(1, 11)`).

The 11 columns of one source (falcon z order, which is the order of the config priors):

| col | name (`LABELS`) | unit / range in the configs | frame-dependent |
|---|---|---|---|
| 0 | `log10_Mc` | log10 of the detector-frame chirp mass in solar masses | no |
| 1 | `eta` | symmetric mass ratio | no |
| 2 | `log10_DL` | log10 of the luminosity distance in Mpc | no |
| 3 | `cos_iota` | cosine of the inclination (falcon sign convention, see below) | no |
| 4 | `phi0` | phase, [0, 2 pi) | no; marginalised |
| 5 | `t_c_yrs` | merger time in Julian years from `TC_ABS` | yes |
| 6 | `lambda` | ecliptic longitude, [0, 2 pi) | yes |
| 7 | `sin_beta` | sine of the ecliptic latitude | yes |
| 8 | `psi` | polarisation, [0, pi) | yes; marginalised |
| 9, 10 | `a1`, `a2` | aligned spin components | no |

N sources are N such blocks side by side, `(rows, 11 N)`. The free columns (`FREE`) leave out `phi0` (4) and `psi`
(8), so a posterior lives on 9 N columns.

`theta11` is the mbhb_ns parameter matrix `(rows, 11)` in `mbhb_ns.params.PARAM_NAMES_11` order. In the tested
installation that order is `log10_Mc, eta, log10_dL, cos_iota, phic, tc, lambda, beta, chi1, chi2, psi` (psi is
last, unlike z); the code never hard-codes it but looks the columns up by name (`_mbhb_columns`). `tc` is absolute
time in seconds and `beta` is the latitude itself, not its sine. theta11 is always SSB.

## How it works

### Frames

Columns 5-8 (t_c, lambda, sin_beta, psi) are either SSB or L-frame coordinates. The L-frame time is the retarded
time at the constellation centre; the L-frame sky angles are measured relative to the constellation plane, which is
inclined by zeta = pi/3 and rotates with the orbital phase alpha = Omega t + phase0 (with
`CONSTELLATION_PHASE = 0`). The formulas are ported line by line from lisabeta (`lisabeta/lisa/lisatools.py`:
`tSSBfromLframe`, `tLfromSSBframe`, `ConvertLframeParamsToSSBframe`, `ConvertSSBframeParamsToLframe`; rigid,
not frozen constellation) with lisabeta's constants (`_AU_SI`, `_C_SI`, `_OMEGA`), so the results are
bit-identical; `tests/test_coordinates.py::test_frame_conversion_matches_lisabeta` compares them when lisabeta is
installed. With R = AU / c (`_ROC`, about 499 s):

- SSB -> L time (`_t_l_from_ssb`):
  t_L = t_S - R cos(beta_S) cos(Omega t_S + phase0 - lambda_S)
- L -> SSB time (`_t_ssb_from_l`), with p = Omega t_L + phase0 - lambda_S:
  t_S = t_L + R cos(beta_S) cos(p) - (1/2) Omega R^2 cos^2(beta_S) sin(2 p)
- Sky latitude (from the code, after collecting terms):
  sin beta_L = cos(zeta) sin beta_S - sin(zeta) cos beta_S cos(lambda_S - alpha), and
  sin beta_S = cos(zeta) sin beta_L + sin(zeta) cos beta_L cos(lambda_L - alpha).
  Longitude and the polarisation shift are the `arctan2` expressions of `ssb_params_to_lframe` /
  `lframe_params_to_ssb`; psi is reduced modulo pi (`_modpi`).

`ssb_params_to_lframe` evaluates alpha at the SSB time directly. `lframe_params_to_ssb` does not know the SSB time
in advance, so it iterates three fixed-point steps: start with t_S = t_L, compute alpha = Omega t_S + phase0, the
SSB sky angles, then t_S from `_t_ssb_from_l`. The psi shift uses the alpha of the last iteration (the one computed
from the second-to-last t_S), exactly as lisabeta.

The z-level wrappers `lframe_to_ssb_z` / `ssb_to_lframe_z` do the unit and sign bookkeeping around these:

1. absolute time t = `TC_ABS + z[:, 5] * SECONDS_PER_YEAR`;
2. beta = arcsin(clip(z[:, 7], -1, 1));
3. the polarisation passed to the lisabeta functions is `-z[:, 8]` (falcon's psi is the negative of lisabeta's /
   mbhb_ns's psi), and the result is mapped back with `mod(-psi, pi)`;
4. outputs: t_c back to years from `TC_ABS`, lambda `mod 2 pi`, `sin(beta)`, psi in [0, pi).

Only columns 5-8 change. The time shift between frames is at most R ~ 500 s (`test_lframe_shift_is_small` checks
< 600 s).

Why the L-frame: the flows are trained there by default because the sky reflections of LISA share one L-frame
merger time; truths, likelihoods and reports are in the SSB frame.

### Multi-source chain layout

Multi-source runs train one estimator node per source. To keep every node's prior independent of the others while
ordering the sources by merger time, column 5 of nodes k > 1 is not a time but a fraction v_k in [0, 1]:

- node 1: column 5 = t_c1 (absolute, years from `TC_ABS`);
- node k > 1: column 5 = v_k, and t_ck = t_c(k-1) + v_k (hi - t_c(k-1)), where hi is the upper end of `tc_range`.

`chain_to_joint` applies this recursion (clipping v_k to [0, 1] first); `joint_to_chain` inverts it,
v_k = (t_ck - t_c(k-1)) / (hi - t_c(k-1)), and raises if the joint t_c are not ordered. The lower end `lo` of
`tc_range` is parsed but not used by either function. The ordering is done in whatever frame the blocks are in;
for the L-frame simulator nodes this is the L-frame (see [`simulator.py`](simulator.md), `CleanSignalChain`).

### The mbhb_ns bridge

`z_to_theta11` maps column by column (SSB z only):

| mbhb_ns | from z |
|---|---|
| `log10_Mc`, `eta`, `log10_dL` | z0, z1, z2 |
| `cos_iota` | -z3 (iota -> pi - iota) |
| `phic` | mod(z4 + `PHASE_ANCHOR`, 2 pi) |
| `tc` | `TC_ABS` + z5 * `SECONDS_PER_YEAR` [s] |
| `lambda` | z6 |
| `beta` | arcsin(clip(z7, -1, 1)) |
| `psi` | -z8 |
| `chi1`, `chi2` | z9, z10 |

`theta11_to_z` is the inverse (phi0 wrapped to [0, 2 pi); psi is returned as `-psi` without wrapping).

`ldc_params_to_z` reads the LDC header dict through `mbhb_ns.ldc.ldc_params_to_injection` (masses -> Mc, eta;
`Distance` Gpc -> Mpc; spins `Spin * cos(PolarAngleOfSpin)`; iota, psi from the initial orbital angular momentum via
`iota_psi_from_L`; `tc = CoalescenceTime`), converts with `theta11_to_z`, then overrides two columns:
`z[4] = mod(PhaseAtCoalescence, 2 pi)` (falcon's phi0 is the LDC phase itself, so the simulator's mbhb_ns `phic` is
`PhaseAtCoalescence + PHASE_ANCHOR`), and `z[8] = mod(z[8], pi)`. t_c comes out as
`(CoalescenceTime - TC_ABS) / SECONDS_PER_YEAR`, i.e. 0 for Radler.

### Import order

`import_mbhb_ns` exists because the import order is part of the physics. `import mbhb_ns` sets
`jax_enable_x64 = True`; rippleGW builds module-level constants at import, so a rippleGW imported before mbhb_ns
keeps 32-bit constants. Every simulation of the project used that order. The function:

1. if `mbhb_ns` is not yet in `sys.modules`: imports `ripplegw.waveforms`; if it has no `IMRPhenomXHM` attribute,
   installs a stub module `ripplegw.waveforms.IMRPhenomXHM` whose `gen_IMRPhenomXHM_hphc` raises
   `NotImplementedError` (the docstring says rippleGW 0.0.9 lacks this module, which mbhb_ns imports but this
   project does not use);
2. else, if `ripplegw` is not in `sys.modules`: raises `RuntimeError` (mbhb_ns was imported first);
3. imports `mbhb_ns` and JAX and sets `jax_compilation_cache_dir` to `None` (mbhb_ns points it at its author's
   cache directory on import);
4. returns the `mbhb_ns` module.

## API reference

### Column helpers

**`free_cols(n_sources: int = 1) -> list`**
The 9 N free column indices of an `(11 N)`-column z: `[11 k + c for k in range(n_sources) for c in FREE]`.

**`split_sources(z) -> list`**
`(rows, 11 N)` -> list of N `float64` copies `(rows, 11)`. Raises `ValueError` if the column count is not a multiple
of 11.

**`full_rows(z9) -> np.ndarray`**
`(rows, 9)` free columns -> `(rows, 11)`, with placeholders phi0 = pi and psi = pi/2 (mid-prior). If the input
already has 11 columns it is returned unchanged (as `float64`, not copied). Used by `refine.py`.

### Frames

**`lframe_params_to_ssb(t_l, lam_l, beta_l, psi_l, phase0=0.0)`** -> `(t_s, lam_s, beta_s, psi_s)`
lisabeta's `ConvertLframeParamsToSSBframe` with three fixed-point iterations. Inputs and outputs in lisabeta
conventions: absolute seconds, radians, beta (not sin beta), lisabeta's psi sign. Scalars or arrays.

**`ssb_params_to_lframe(t_s, lam_s, beta_s, psi_s, phase0=0.0)`** -> `(t_l, lam_l, beta_l, psi_l)`
lisabeta's `ConvertSSBframeParamsToLframe`. Same conventions.

**`lframe_to_ssb_z(z) -> np.ndarray`** / **`ssb_to_lframe_z(z) -> np.ndarray`**
One-source z `(rows, 11)` from one frame to the other; returns a new `float64` array in which only columns 5-8
differ. The input must be a single source: the functions index columns 5-8 and do not check the column count.

**`to_ssb(z, frame: str) -> np.ndarray`**
`(rows, 11 N)` in `frame` -> SSB, source by source. `frame == "ssb"` returns a copy; `"lframe"` converts;
anything else raises `ValueError`.

**`to_frame(z_ssb, frame: str) -> np.ndarray`**
`(rows, 11 N)` SSB -> `frame`. `"ssb"` returns a copy; every other value (not only `"lframe"`) is converted to the
L-frame. There is no validation, unlike `to_ssb`.

Private helpers: `_modpi(x)` = `np.remainder(x, pi)`; `_t_ssb_from_l`, `_t_l_from_ssb` (time conversions above).

### Distributed nodes

**`chain_to_joint(blocks, tc_range=TC_RANGE) -> np.ndarray`**
Per-node blocks `[z1, z2, ...]`, each `(rows, 11)` (block 1 with absolute t_c1, blocks k > 1 with v_k in column 5)
-> joint `(rows, 11 N)` `float64` with absolute, ordered t_c. v_k is clipped to [0, 1]; t_c1 is not clipped. Raises
`ValueError` if a block does not have 11 columns. The input arrays are copied, not modified.

**`joint_to_chain(z, tc_range=TC_RANGE) -> list`**
Inverse: joint `(rows, 11 N)` with ordered t_c -> list of N blocks. Raises `ValueError` if any row has
t_ck < t_c(k-1). Division by `hi - t_c(k-1)` is not guarded (t_c(k-1) = hi would give inf/nan).

### mbhb_ns bridge

**`import_mbhb_ns()`** -> the `mbhb_ns` module. See "Import order". Side effects: imports rippleGW, mbhb_ns, JAX;
enables JAX x64 (via mbhb_ns); possibly installs the IMRPhenomXHM stub in `sys.modules`; resets
`jax_compilation_cache_dir`.

**`_mbhb_columns() -> dict`**
`{name: index}` of `mbhb_ns.params.PARAM_NAMES_11`. Calls `import_mbhb_ns()` first.

**`z_to_theta11(z) -> np.ndarray`**
SSB z `(rows, 11)` -> theta11 `(rows, 11)` (table above). Used by every simulator node.

**`theta11_to_z(theta11) -> np.ndarray`**
theta11 -> z. Inverse of `z_to_theta11` up to the 2 pi wrap of phi0 and floating-point rounding of t_c.

**`ldc_params_to_z(params: dict) -> np.ndarray`**
The `(11,)` SSB truth of an LDC MBHB source from its HDF5 header dict (`H5LISA/GWSources/<source>`, as returned in
`mbhb_ns.ldc.load_merger_window(...)["params"]`). `float64`; [`data.py`](data.md) saves it as `float32`.

## Constants, seeds and environment variables

| name | value | meaning |
|---|---|---|
| `LABELS` | `["log10_Mc", "eta", "log10_DL", "cos_iota", "phi0", "t_c_yrs", "lambda", "sin_beta", "psi", "a1", "a2"]` | column names |
| `FREE` | `[0, 1, 2, 3, 5, 6, 7, 9, 10]` | the 9 free columns of one source |
| `NAMES9` | `[LABELS[c] for c in FREE]` | names of the free columns (used by `gibbs.py`) |
| `TEX` | dict col -> LaTeX label | plot labels (used by `plot.py`) |
| `N_COLS` | 11 | columns per source |
| `TC_COL` | 5 | the t_c column |
| `TC_ABS` | 24960000.0 s | the Radler merger time; t_c = 0 is this instant |
| `SECONDS_PER_YEAR` | 365.25 * 24 * 3600 | Julian year |
| `HOUR_YR` | 1 / (365.25 * 24) | one hour in Julian years |
| `PHASE_ANCHOR` | 0.758773 | falcon phi0 = mbhb_ns phi_c - `PHASE_ANCHOR` |
| `CONSTELLATION_PHASE` | 0.0 | phase0 of the L-frame conversion |
| `TC_RANGE` | (-6 h, +6 h) in years = (-0.0006844626967830253, 0.0006844626967830253) | the t_c prior of every config |
| `FRAMES` | `("lframe", "ssb")` | valid frame names (used by `config.py`) |
| `_AU_SI` | 149597870700.0 m | lisabeta constant |
| `_C_SI` | 299792458.0 m/s | lisabeta constant |
| `_OMEGA` | 1.9909865927683785e-07 rad/s | lisabeta `EarthOrbitOmega_SI` |
| `_ROC` | `_AU_SI / _C_SI` (~499.0 s) | light travel time over 1 AU |
| `_COSZ`, `_SINZ` | cos(pi/3), sin(pi/3) | constellation inclination zeta = pi/3 |

No seeds. No environment variables are read.

## Pitfalls

- **Import mbhb_ns only through `import_mbhb_ns()`** (or `simulator.import_stack()`, which calls it). Importing
  mbhb_ns before rippleGW changes the waveforms at the 1e-4 level and breaks the bit-for-bit reproduction of
  `data/`. The guard only detects the case where rippleGW has not been imported at all; if some other code imported
  rippleGW after mbhb_ns, both are in `sys.modules` and no error is raised. `tests/test_simulator.py::
  test_import_order` checks the order in `sys.modules`.
- **The sign conventions are deliberate.** falcon's cos_iota and psi are the negatives of mbhb_ns's (iota ->
  pi - iota, psi -> -psi), and phi0 is offset by `PHASE_ANCHOR`. Changing any of them changes the meaning of every
  stored truth and posterior.
- **`lframe_to_ssb_z` / `ssb_to_lframe_z` are single-source.** Passing an `(rows, 11 N)` array converts only the
  first source's columns silently; use `to_ssb` / `to_frame` for N sources.
- **`to_frame` accepts any frame string** and treats everything except `"ssb"` as the L-frame.
- **t_c ordering is frame-dependent.** The L-frame and SSB merger times differ by up to ~500 s, so sources ordered
  in one frame need not be ordered in the other. The multi-source configs order in the L-frame;
  [`data.py`](data.md) checks the L-frame order of the multi-source truths.
- **`tc_range` must match the node-1 t_c prior** of the config (the configs pass it to the `s` node explicitly).
  Only its upper end enters the chain mapping.
- **Float64.** All functions work in float64; the Radler truth file is float32, so cast it
  (`.astype(np.float64)`) before comparisons that rely on exact values.
