# `simulator.py`

The physics of the project: whitened LISA A/E time series of massive black hole binaries in the fixed one-day
window around the Radler merger, simulated in batched, jitted JAX on top of `mbhb_ns` (IMRPhenomD via rippleGW and
the LISA TDI response, from blackjax-mbhb) and `mbhb_sbi` (the analysis grid and whitening of the real data). It
provides (1) `ObservationPipeline`, the signal / noise / whitening chain; (2) the falcon simulator nodes of the
configs (`CleanSignal[Lframe]` for graph node `s` of `config_1src.yml`, `CleanSignalChain[Lframe]` for node `s` of
the multi-source configs, `AddNoise` for node `x`); (3) `whiten_ldc_window`, which whitens the real LDC data with
the same chain; (4) `simulate_dataset`, the offline simulator of the refinement (`refine.py`, stage 2) and of the
Gibbs block flows (`gibbs.py`, stage 3). It imports [`coordinates.py`](coordinates.md) (as `C`) from this
repository. Users: falcon's training actors (stage 1, through the configs' `_target_`), [`data.py`](data.md),
`likelihood.py` (which uses `CleanSignal` and `exponent_scale`), `refine.py`, `gibbs.py`, `config.py`
(`FRAME_TARGETS`) and `plot.py` (`import_stack`).

## Usage

No command line. Python:

```python
import numpy as np, jax
import coordinates as C, simulator

bp = simulator.pipeline(1)                         # process-wide ObservationPipeline, signal_padding 1
z = np.load("data/radler/z_true_1d.npy").astype(np.float64)
theta = C.z_to_theta11(z[None])                    # (1, 11) mbhb_ns parameters, SSB
s = bp.clean(theta)                                # (1, 2, 8640) float64, whitened clean A/E
n = bp.noise(jax.random.PRNGKey(3), theta)         # (1, 2, 8640) float64, whitened noise, unit variance
snr = np.sqrt(bp.exponent_scale * np.sum(s ** 2))  # ~390 for Radler

# falcon nodes (as built by the configs)
node_s = simulator.CleanSignalLframe(chunk=256, signal_padding=1)
node_x = simulator.AddNoise(chunk=256, seed=0)
s = node_s.simulate_batch(len(z_l), z_l)           # z_l (rows, 11) in the L-frame -> (rows, 2, 8640) float32
x = node_x.simulate_batch(len(z_l), s, z_l)        # s + noise, float32
```

In the configs:

```yaml
s:  {parents: [z],      simulator: {_target_: simulator.CleanSignalLframe, signal_padding: 1, chunk: 256}}
s:  {parents: [z1, z2], simulator: {_target_: simulator.CleanSignalChainLframe, tc_range: [...], signal_padding: 1, chunk: 256}}
x:  {parents: [s, z],   simulator: {_target_: simulator.AddNoise, chunk: 256, seed: 0}}   # parents [s, z1] for N sources
```

## Inputs and outputs

No files are read or written by this module.

| object | input | output |
|---|---|---|
| `ObservationPipeline.clean`, `.noise` | theta `(B, 11)` mbhb_ns order, SSB, float64 | `(B, 2, 8640)` float64 (JAX x64 is on) |
| `ObservationPipeline.clean_td`, `.noise_td` | theta `(B, 11)` | `(B, 2, 8640)` physical (unwhitened, untapered) A/E |
| `ObservationPipeline.process_td` | `(B, 2, 8640)` physical A/E | `(B, 2, 8640)` whitened |
| `CleanSignal.simulate_batch` | z `(rows, 11)` SSB | `(rows, 2, 8640)` float32 |
| `CleanSignalLframe.simulate_batch` | z `(rows, 11)`, columns 5-8 L-frame | same |
| `CleanSignalChain[Lframe].simulate_batch` | N blocks `(rows, 11)` (node layout, see coordinates) | `(rows, 2, 8640)` float32, sum over sources |
| `AddNoise.simulate_batch` | s `(rows, 2, 8640)`, z `(rows, >= 11)` | `(rows, 2, 8640)` float32 |
| `whiten_ldc_window` | dict from `mbhb_ns.ldc.load_merger_window` | `(2, 8640)` float32 |
| `simulate_dataset` | theta `(m, 11)` z in `frame`, `x_obs` with 2 x 8640 entries | see API |

Axis 1 is the channel (0 = A, 1 = E); axis 2 is time at 10 s cadence. The timestamps (`time_seconds`) are absolute
LDC time `t_start + 10 s * j`, j = 0..8639, with `t_start = TC_ABS - 43200 s` (the window is
[TC_ABS - 12 h, TC_ABS + 12 h - 10 s]). The whitened data are dimensionless with unit noise variance per sample.

## How it works

### The grid (from `mbhb_sbi.data.make_grid`)

`make_grid()` (duration 86400 s, dt 10 s) gives n = 8640 samples, the Tukey window (alpha 0.2) `win`, and the
analysis band: the rfft bins between the leading-order chirp frequencies of the Radler truth 8 h and 3 s before its
merger (`mbhb_ns.utils.standard_analysis_band`). In the tested installation that is 0.44-13.6 mHz, M = 1134 bins,
df = 1/86400 Hz. `whiten = sqrt(4 df / S(f))` per band bin and channel, with the diagonal A/E PSD. The band and
window are fixed for every source. `t_start` is taken from `mbhb_sbi.tokens._window_t_start` (the start time of
the standard merger window).

### Signal (`signal_td_one`, per theta)

1. `resp.signal(theta, fs, lisa)[:, :2]`: the A/E frequency-domain response at the synthesis frequencies
   fs = rfftfreq(n_synthesis, dt)[1:] (DC excluded), in mbhb_ns's absolute-time convention.
2. **Smooth turn-on.** With tau = t_c - `content_start`, the leading-order frequency at `content_start` is
   f_lo = (K Mc^(5/3) tau)^(-3/8), K = `_FREQ_TIME_CONST` = (256/5) pi^(8/3) (G/c^3)^(5/3), Mc in kg.
   The spectrum is multiplied by 0.5 - 0.5 cos(pi u), u = clip((f/f_lo - 1)/0.1, 0, 1): zero below f_lo, one above
   1.1 f_lo. This removes the part of the chirp that would precede the synthesis buffer (the code comment: "smooth
   synthesis turn-on (not the taper)").
3. **Time origin.** Multiplication by exp(+2 pi i f `synthesis_t_start`) moves the origin so that sample 0 of the
   inverse FFT is at `synthesis_t_start`.
4. A zero DC bin is prepended; `irfft(n=n_synthesis) / dt` gives the time series (the 1/dt turns the
   continuous-FT normalisation into DFT samples).
5. `signal_padding == 1`: the synthesis buffer is the one-day window itself. `>= 2`: a buffer of
   `signal_padding * n` samples is synthesised and its central n samples (`crop_start = (n_synthesis - n) // 2`) are
   kept.

`content_start = synthesis_t_start + 0.05 * n_synthesis * dt` (a 5 % inset): TC_ABS - 10.8 h for padding 1,
TC_ABS - 21.6 h for padding 2. `_checked` rejects any theta with t_c <= `content_start`.

### Window chain (`process_one`)

fd = dt * rfft(win * td); band bins multiplied by `whiten`; all other bins zero; y = irfft(fd, n) * n / (2 sqrt(M)),
transposed to `(2, n)`. For noise with unit-variance real and imaginary parts per band bin, Parseval gives
Var(y_j) = (4M/n^2)(n^2/4M) = 1: pure noise has unit variance per time sample (the tokenizer and the likelihood rely
on this; `tests/test_simulator.py::test_noise_is_white_unit_variance` checks it away from the taper). The same
identity gives the Whittle log-likelihood in the whitened time domain:

  log L = -(sc/2) |x - h|^2 + const,  sc = `exponent_scale` = 2M/n (= 0.2625 here),

and the optimal SNR sqrt(sc |s|^2).

### Noise (`noise_td_one`, per key)

The 3x3 (A, E, T) PSD matrix S(f) of `mbhb_ns.noise.noise_psd_matrix` is evaluated once at the interior rfft
frequencies (DC and, for even n, Nyquist excluded), Hermitian-symmetrised, and Cholesky-factorised (`_chol`). For a
key, z ~ complex standard normal (`E[z z^H] = I`, shape `(n_int, 3)`), coloured as L z sqrt(n / (2 dt)), placed in
bins 1..n/2-1, and inverse-FFT'd; channels A and E are kept. The scaling gives E|dt * DFT|^2 = T S(f) / 2 with
T = n dt, i.e. one-sided PSD S. The noise is then whitened by the same `process_one`. Since the chain is linear,
x = process(signal) + process(noise), and several sources simply add.

### Jitted kernels

`__init__` builds `jax.jit(jax.vmap(...))` versions of `signal_td_one`, `process_one`, `noise_td_one`, and the
fused `clean` (signal + process) and `noise` (noise + process). Compilation happens at the first call for each
batch shape, which is why `pipeline()` caches one instance per process and the falcon nodes pad every call to a
fixed `chunk`.

### falcon nodes

`_Node._padded(fn, theta)` cuts theta into blocks of `chunk` rows; a short last block is padded by repeating its
last row, and the padded rows' outputs are discarded. Outputs are cast to float32. The code comment: falcon asks for
odd batch sizes when the buffer is nearly full, and padding means the kernels compile once.

- `CleanSignal` converts z to SSB (`ssb`), then `C.z_to_theta11`, then `bp.clean`.
- `CleanSignalLframe.ssb` is `C.lframe_to_ssb_z`.
- `CleanSignalChain.simulate_batch(batch_size, *zs)`: `C.chain_to_joint(zs, tc_range)` in the node's own frame
  (so for the `Lframe` variant the t_c ordering is in the L-frame), splits the joint z per source, converts each to
  SSB, stacks the N sources into one `(N * rows, 11)` padded call, reshapes to `(N, rows, 2, 8640)` and sums over
  sources (in float32).
- `AddNoise` keeps one JAX PRNG key; every padded call takes a fresh subkey with `jax.random.split`, and
  `bp.noise` splits that subkey into one key per row. z is used only for the row count.

### Offline data sets (`simulate_dataset`)

1. Simulators: `CleanSignalLframe` if `frame == "lframe"`, otherwise `CleanSignal`; `AddNoise(seed=1000 + seed)`;
   both with `chunk = REFINE_SIM_CHUNK` (default 512).
2. **Basis.** Clean signals of the first rows (in steps of `batch` up to `min(m, n_basis)`; see Pitfalls) are
   flattened to `S` `(n_b, D)`, D = 2 * 8640, and the uncentred SVD (falcon DynamicSVD convention) is computed from
   the Gram matrix G = S S^T in float64 with `torch.linalg.eigh` (on the CPU if `REFINE_EIGH_CPU=1`). The top
   `n_components` eigenpairs (eigenvalues clamped >= 0) give V = U^T S / sqrt(ev), `(k, D)` float32 with orthonormal
   rows, and lam = ev / n_b (the eigenvalues of S^T S / n_b).
3. **Projection.** For each batch of `batch` rows: clean s, noisy x = s + noise; cx = X V^T. For the batches that
   start before row 20000, the noise projections (X - S) V^T are kept; `noise_std` is their per-component standard
   deviation over the first 20000 rows. A progress line is logged every 50 batches.
4. c_obs = x_obs V^T (float32).

Torch runs on CUDA if available, else on the CPU.

## API reference

### mbhb_ns stack

**`import_stack()`** -> `(mbhb_sbi.data, mbhb_sbi.tokens.to_whitened_td)`
Calls `C.import_mbhb_ns()` (rippleGW before mbhb_ns), imports the two mbhb_sbi helpers and JAX, and sets
`jax_compilation_cache_dir` to `None`.

### `class ObservationPipeline(signal_padding: int = 1)`

Raises `ValueError` unless `signal_padding` is an integer >= 1 (bools rejected). Construction imports the stack,
builds the grid, the LISA response object (`resp.build_lisa()`), the noise Cholesky factor and the jitted kernels.

Attributes: `grid`, `n` (8640), `dt` (10.0), `model` (`"fixed_observation_window_v1"`, a label; not used
elsewhere), `band_idx`, `fs_band`, `whiten` `(M, 2)`, `win` `(n,)`, `M`, `t_start`, `signal_padding`,
`n_synthesis`, `crop_start`, `synthesis_t_start`, `time_seconds` `(n,)`, `synthesis_frequencies`,
`content_start`.

| member | description |
|---|---|
| `exponent_scale` (property) | 2M/n; log L = -scale \|x - h\|^2 / 2 (+ const) |
| `_checked(thetas)` | float64 `(B, 11)` finite, and t_c (column 5, absolute s) > `content_start`; else `ValueError`. Returns a JAX array |
| `clean(thetas)` | whitened clean signals `(B, 2, n)` |
| `noise(key, thetas)` | whitened noise `(B, 2, n)`: `jax.random.split(key, len(thetas))`, one realisation per row. thetas only give the batch size and are not checked |
| `clean_td(thetas)` | untapered physical A/E at the fixed timestamps `(B, 2, n)` |
| `noise_td(key, thetas)` | untapered physical A/E noise `(B, 2, n)` |
| `process_td(arrays)` | the window chain on physical `(B, 2, n)` arrays; `ValueError` on other shapes |
| `reference_clean(thetas)` | unbatched NumPy re-implementation of `clean` (a check of the jitted path) |

`clean_td`, `noise_td`, `process_td` and `reference_clean` are not called elsewhere in `src/` or `tests/`.

**`pipeline(signal_padding: int = 1) -> ObservationPipeline`**
The process-wide instance per `int(signal_padding)`, cached in `_PIPELINES` (jit compilation is slow).

**`whiten_ldc_window(window: dict) -> np.ndarray`**
An LDC time-domain window (`mbhb_ns.ldc.load_merger_window`) -> `(2, n)` float32, via
`mbhb_sbi.data.process_window` (Tukey taper, dt * rfft, band, absolute-time phase ramp, whitening) and
`to_whitened_td` (undoes the ramp with the same `t_start`, irfft, scale n / (2 sqrt M)). This is a separate
NumPy implementation of the same chain as `process_one`. Used by `data.make_radler`.

### falcon nodes

**`class _Node(n_half=N_HALF, chunk=256, signal_padding=1)`**
Holds `_bp = pipeline(signal_padding)` (asserts `_bp.n == n_half`), `n_half`, `_chunk`.
`_padded(fn, theta)`: fixed-shape batching as described above; returns float32. Fails on an empty theta
(`np.concatenate` of an empty list).

**`class CleanSignal(_Node)`**, `frame = "ssb"`
`ssb(z)`: float64 2-D z unchanged. `simulate_batch(batch_size, z)` -> `(rows, 2, 8640)` float32 (`batch_size` is
ignored; the row count of z is used).

**`class CleanSignalLframe(CleanSignal)`**, `frame = "lframe"`
`ssb(z) = C.lframe_to_ssb_z(z)`.

**`class CleanSignalChain(CleanSignal)`** (`frame = "ssb"`, inherited)
`__init__(tc_range=C.TC_RANGE, **kwargs)`; `kwargs` go to `_Node`. `simulate_batch(batch_size, *zs)`: sum of the N
clean signals, see "How it works".

**`class CleanSignalChainLframe(CleanSignalChain)`**, `frame = "lframe"`
Sky/time columns of every block in the L-frame, converted source by source after the chain mapping.

**`class AddNoise(_Node)`**
`__init__(seed: int | None = 0, **kwargs)`: `seed=None` draws 4 bytes from `os.urandom`. Stores
`_key = jax.random.PRNGKey(seed)`.
`_next_key()`: splits `_key`, keeps one half as the new state, returns the other.
`simulate_batch(batch_size, s, z)` -> `float32(s) + noise`, where z is cut to its first 11 columns and only gives the
row count.

**`FRAME_TARGETS`** -> `{"single": {"lframe": "simulator.CleanSignalLframe", "ssb": "simulator.CleanSignal"},
"chain": {"lframe": "simulator.CleanSignalChainLframe", "ssb": "simulator.CleanSignalChain"}}`; `config.py` switches
the `_target_` of node `s` with it.

**`target_frame(target: str) -> str`**
`"lframe"` or `"ssb"` for a clean-signal `_target_` string; `ValueError` for unknown targets.

### Offline data sets

**`simulate_dataset(theta, frame, x_obs, *, seed, n_components, n_basis, batch, signal_padding=1, log=print)`**

- `theta`: `(m, 11)` z of ONE source per row, in `frame` (`"lframe"`; any other value is treated as SSB).
- `x_obs`: the observation, any shape with 2 x 8640 entries.
- `seed`: the noise stream is `AddNoise(seed=1000 + seed)`.
- `n_components`: k, the number of basis vectors; `n_basis`: rows used for the basis; `batch`: rows per step.
- `log`: callable for progress lines.

Returns `(cx, c_obs, lam, noise_std, V, seconds)`:
`cx` `(m, k)` float32; `c_obs` `(k,)` float32; `lam` `(k,)` float64; `noise_std` `(k,)` float32; `V` `(k, D)`
float32 NumPy; `seconds`, the wall time of the projection loop (the basis step is not included). Side effects:
GPU memory use; `torch.cuda.empty_cache()` after the basis.

Callers: `refine.py` (`frame="lframe"`, `seed` = the refinement seed, `n_components=64`, `n_basis=16384`,
`batch=4096` by default) and `gibbs.py` (`frame=run.frame`, `seed + 100 * k` for source k).

## Constants, seeds and environment variables

| name | value | meaning |
|---|---|---|
| `N_HALF` | 8640 | samples per channel (one day at 10 s) |
| `_PIPELINES` | `{}` | cache: one `ObservationPipeline` per `signal_padding` |
| `FRAME_TARGETS` | see API | config targets per frame |

| seed | where |
|---|---|
| `AddNoise(seed=0)` | default; the configs set `seed: 0` for node `x`; `config.py` replaces it when `--noise-seed` / `NOISE_SEED` is given (the injection pipeline passes the injection's `training_noise_seed`) |
| `1000 + seed` | the noise stream of `simulate_dataset` |

| environment variable | default | effect |
|---|---|---|
| `XLA_PYTHON_CLIENT_PREALLOCATE` | set to `"false"` at import with `os.environ.setdefault` | JAX does not grab the GPU memory torch actors share |
| `REFINE_SIM_CHUNK` | 512 | rows per jitted call in `simulate_dataset` (`LOCAL_12GB=1` sets 64 in `pipeline.sh`) |
| `REFINE_EIGH_CPU` | `"0"` | `"1"`: Gram eigendecomposition on the CPU |

## Pitfalls

- **Import order.** Reach mbhb_ns only through `import_stack()` / `coordinates.import_mbhb_ns()` (see
  [`coordinates.py`](coordinates.md)); otherwise the waveforms change at the 1e-4 level.
- **`XLA_PYTHON_CLIENT_PREALLOCATE`** is set with `setdefault` at import; it only takes effect if JAX has not
  initialised a backend yet.
- **Chunk size changes the noise.** `AddNoise` draws one subkey per padded call and splits it into `chunk` row keys,
  so the noise rows produced from a given seed depend on `chunk` (and on how the caller splits batches). The same
  holds for `simulate_dataset` with `REFINE_SIM_CHUNK`: runs with `LOCAL_12GB=1` (chunk 64) see different noise
  realisations from runs with the default 512. The jitted batch shape may also change floating-point results at the
  last-bit level; [`data.py`](data.md) therefore fixes the chunk it uses.
- **Fixed seed and several actors.** falcon gives every actor of a node the same arguments; with a fixed `seed`,
  several `AddNoise` actors replay each other's noise. Keep `num_actors: 1` for node `x` (the configs say so).
- **t_c support.** t_c must be later than `content_start` (TC_ABS - 10.8 h for `signal_padding=1`); `_checked`
  raises otherwise. The ±6 h prior satisfies this. A wider t_c prior needs `signal_padding >= 2`.
- **Band and window are fixed** by the Radler truth (`make_grid` uses `mbhb_ns.params.injection_array()`), whatever
  source is simulated.
- **float32 outputs.** The nodes return float32; `ObservationPipeline` methods return float64. The multi-source sum
  and `x = s + n` are done in float32.
- **`simulate_dataset` basis size.** The basis loop runs `for j in range(0, min(m, n_basis), batch)` and takes full
  `batch` slices, so the basis uses `min(m, ceil(n_basis / batch) * batch)` rows, not exactly `n_basis` (with the
  refinement defaults 16384 / 4096 these agree). `lam` is normalised by that actual row count.
- **Rank.** If `n_components` exceeds the rank of the basis signals, clamped zero eigenvalues make
  `U^T S / sqrt(ev)` divide by zero.
- **`frame` in `simulate_dataset`** is not validated: anything other than `"lframe"` means SSB.
- **TF32.** `simulate_dataset` multiplies float32 tensors on the GPU but does not import
  [`precision.py`](precision.md); TF32 is off only if the calling process imported it (refine.py and gibbs.py do,
  through `flows.py` -> `model.py`).
