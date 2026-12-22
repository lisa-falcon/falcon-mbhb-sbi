# `coordinates.py`

The parameter conventions of the whole project. It defines:

- falcon's 11-column source vector `z` and its 9 free columns;
- the conversion of the time and sky columns between the LISA frame (L-frame) and the Solar System Barycentre (SSB);
- the layout of N sources (per-node blocks and the joint `(rows, 11 N)` array);
- the bridge to `mbhb_ns`, the physics package of mbhb-ns (`z <-> theta11`, LDC header -> `z`, import order).

Every other module of `src/` uses it. It imports only NumPy at module level (mbhb_ns, rippleGW and JAX lazily).

## How it is used

No command line. Typical calls:

```python
import numpy as np
import coordinates as C

z = np.load("data/radler/z_true_1d.npy").astype(np.float64)   # (11,) SSB truth
z_l = C.ssb_to_lframe_z(z)               # (1, 11), columns 5-8 in the L-frame
theta = C.z_to_theta11(z)                # (1, 11) mbhb_ns parameters (imports mbhb_ns the right way)

z3 = np.load("data/three_source_ovl/z_true.npy")     # (33,) SSB truths of 3 sources
z3_l = C.to_frame(z3, "lframe")                       # (1, 33), source by source; C.to_ssb goes back
blocks = C.joint_to_blocks(z3_l)                     # 3 node blocks (1, 11)
ok = C.tc_ordered(C.blocks_to_joint(blocks))          # (1,) True: t_c1 <= t_c2 <= t_c3
C.free_cols(3)                                        # the 27 free columns of a 3-source z
```

All functions take array-likes and return float64 NumPy arrays; a single `(11,)` row comes back as `(1, 11)`.

## How it works

**The source vector.** One source is 11 numbers, in the order of the config priors:

| col | name | meaning |
|---|---|---|
| 0, 1 | `log10_Mc`, `eta` | log10 detector-frame chirp mass [M_sun], symmetric mass ratio |
| 2, 3 | `log10_DL`, `cos_iota` | log10 luminosity distance [Mpc], cosine of the inclination |
| 4 | `phi0` | phase, [0, 2 pi); marginalised |
| 5 | `t_c_yrs` | merger time in Julian years from `TC_ABS` (the Radler merger, 24960000 s) |
| 6, 7 | `lambda`, `sin_beta` | ecliptic longitude, sine of the ecliptic latitude |
| 8 | `psi` | polarisation, [0, pi); marginalised |
| 9, 10 | `a1`, `a2` | aligned spin components |

phi0 and psi are marginalised everywhere, so a posterior lives on the 9 `FREE` columns. N sources are N blocks
side by side.

**Frames.** Columns 5-8 are either SSB or L-frame coordinates; the other columns do not depend on the frame. The
L-frame time is the retarded time at the constellation centre, and the L-frame sky angles are measured relative to
the rotating constellation plane. The formulas are those of lisabeta (`lisatools.py`, rigid constellation,
constellation phase 0), ported with lisabeta's constants; `tests/test_coordinates.py` compares them with lisabeta
when it is installed. The two merger times differ by at most AU/c ≈ 500 s. The flows are trained in the L-frame by
default; truths, likelihoods and reports use the SSB frame.

**N sources.** A multi-source run has one estimator node per source. Node k holds an ordinary 11-column block whose
column 5 is the absolute merger time of source k (`graph.s.simulator.tc_param: absolute`). The joint z puts the
blocks side by side. The sources are labelled by merger order: `tc_ordered` tests t_c1 <= ... <= t_cN, the same
test as falcon's constraint `priors.OrderedTc`. The order is tested in the frame the blocks are in.

**mbhb_ns conventions.** `z_to_theta11` maps z (SSB) to mbhb_ns's parameter matrix, looking the columns up by name
in `mbhb_ns.params.PARAM_NAMES_11`. The differences are: cos_iota -> -cos_iota, psi -> -psi, phi_c = phi0 +
`PHASE_ANCHOR` (mod 2 pi), t_c in absolute seconds, and the latitude beta (not sin beta).

**LDC truths.** `ldc_params_to_z` reads an LDC header through `ldc_params_to_injection` (masses ->
Mc, eta; distance Gpc -> Mpc; spins `Spin * cos(PolarAngleOfSpin)`; iota and psi from the initial orbital angular
momentum, LDC manual eqs. 16-17: `iota_psi_from_L`) and converts with `theta11_to_z`. It then sets phi0 = `PhaseAtCoalescence`
(mod 2 pi) and reduces psi to [0, pi). t_c is `(CoalescenceTime - TC_ABS)` in years, so 0 for Radler.

**Import order.** rippleGW must be imported before mbhb_ns: `import mbhb_ns` switches JAX to 64 bit, and rippleGW
builds constants at import, so the order changes the waveforms at the 1e-4 level. Every simulation of the project
used rippleGW first. `import_mbhb_ns()` enforces this and installs a stub for rippleGW's missing (unused)
IMRPhenomXHM module.

## Main classes and functions

- `LABELS`, `FREE`, `NAMES9`, `TEX`: column names, the 9 free columns, their names, LaTeX labels.
- `TC_ABS`, `SECONDS_PER_YEAR`, `HOUR_YR`, `TC_RANGE` (±6 h in years, the t_c prior of every config), `PHASE_ANCHOR`.
- `free_cols(n)`, `split_sources(z)`, `full_rows(z9)`: column helpers (`full_rows` fills phi0 = pi, psi = pi/2).
- `ssb_to_lframe_z(z)`, `lframe_to_ssb_z(z)`: one source `(rows, 11)`; only columns 5-8 change.
- `to_ssb(z, frame)`, `to_frame(z_ssb, frame)`: N sources, `frame` is `"lframe"` or `"ssb"`.
- `ssb_params_to_lframe`, `lframe_params_to_ssb`: the lisabeta formulas on (t [s], lambda, beta, psi).
- `blocks_to_joint(blocks)`, `joint_to_blocks(z)`: node blocks <-> joint z.
- `tc_ordered(z)`: `(rows,)` mask of rows with ordered merger times.
- `import_mbhb_ns()`: the only way to import mbhb_ns.
- `z_to_theta11(z)`, `theta11_to_z(theta)`: z (SSB) <-> mbhb_ns parameters.
- `ldc_params_to_z(params)`: the `(11,)` SSB truth of an LDC source from its header; used by [`data.py`](data.md).
- `ldc_params_to_injection(params)`, `iota_psi_from_L(params)`: the LDC header in mbhb_ns parameters; its iota, psi.

## Pitfalls

- **Import mbhb_ns only through `import_mbhb_ns()`** (or `simulator.import_stack()`). It raises an error if mbhb_ns
  is already imported and rippleGW is not.
- **The sign conventions are deliberate.** Changing the cos_iota or psi sign or `PHASE_ANCHOR` changes the meaning
  of every stored truth and posterior.
- **`ssb_to_lframe_z` / `lframe_to_ssb_z` take one source.** On `(rows, 11 N)` they silently convert only the first
  source; use `to_ssb` / `to_frame`.
- **t_c order depends on the frame.** Sources ordered in the L-frame need not be ordered in the SSB frame.
- **float32 truths.** `data/radler/z_true_1d.npy` is float32; cast it to float64 before exact comparisons.
