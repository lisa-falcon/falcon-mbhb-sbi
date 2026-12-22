# `simulator.py`

The physics of the project: whitened LISA A/E time series of massive black hole binaries in a fixed one-day window
around the Radler merger. Waveform and response come from `mbhb_ns` (IMRPhenomD via rippleGW and the LISA TDI
response, from mbhb-ns); the analysis band and its whitening come from `mbhb_sbi.data.make_grid`. This module
evaluates them in batched, jitted JAX and provides:

- `ObservationPipeline`: the signal, noise and whitening chain;
- the falcon simulator nodes of the configs: `CleanSignal[Lframe]` and `CleanSignalChain[Lframe]` (node `s`),
  `AddNoise` (node `x`);
- `whiten_ldc_window`: the same whitening applied to the real LDC data (used by [`data.py`](data.md));
- `simulate_dataset`: projected training data for the offline flows of `refine.py` and `gibbs.py`.

## How it is used

In the configs (falcon builds the nodes from `_target_`):

```yaml
s:  {parents: [z],          simulator: {_target_: simulator.CleanSignalLframe, signal_padding: 1, chunk: 256}}
s:  {parents: [z1, z2, z3], simulator: {_target_: simulator.CleanSignalChainLframe, tc_range: [...], tc_param: absolute, signal_padding: 1, chunk: 256}}
x:  {parents: [s, z],       simulator: {_target_: simulator.AddNoise, chunk: 256, seed: 0}}   # parents [s, z1] for N sources
```

In Python:

```python
import numpy as np, jax
import coordinates as C, simulator

bp = simulator.pipeline(1)                         # cached ObservationPipeline, signal_padding 1
z = np.load("data/radler/z_true_1d.npy").astype(np.float64)
theta = C.z_to_theta11(z)                          # (1, 11) mbhb_ns parameters, SSB
s = bp.clean(theta)                                # (1, 2, 8640) float64, whitened clean A/E
n = bp.noise(jax.random.PRNGKey(3), theta)         # (1, 2, 8640) float64, whitened noise
snr = np.sqrt(bp.exponent_scale * np.sum(s ** 2))  # 390 for Radler

z_l = C.ssb_to_lframe_z(z)                         # the nodes take falcon's z
s = simulator.CleanSignalLframe(chunk=256).simulate_batch(1, z_l)   # (1, 2, 8640) float32
x = simulator.AddNoise(chunk=256, seed=0).simulate_batch(1, s, z_l) # s + noise, float32
```

## How it works

Every sample is `(2, 8640)`: channels A and E at 10 s cadence over one day, `TC_ABS - 12 h` to `TC_ABS + 12 h`.

1. **Signal.** The A/E frequency-domain response is evaluated on the synthesis grid, multiplied by a smooth
   turn-on below the chirp frequency at the start of the buffer, and inverse-FFT'd to the fixed timestamps.
   `signal_padding: 1` synthesises the day directly; `>= 2` synthesises a longer buffer and keeps the central day.
2. **Window chain.** Tukey taper -> `dt * rfft` -> analysis band -> whitening `sqrt(4 df / S(f))` -> `irfft`,
   scaled so that pure noise has unit variance per time sample. The band (0.44-13.6 mHz, M = 1134 bins) and the
   window are fixed by the Radler truth, for every source.
3. **Noise.** Stationary LISA noise: the (A, E, T) PSD matrix is Cholesky-factorised once; each key gives one
   complex Gaussian realisation, which goes through the same window chain.
4. **Likelihood scale.** In the whitened time domain the Whittle log-likelihood is
   `log L = -sc |x - h|^2 / 2`, with `sc = exponent_scale = 2M/n` (0.2625). The optimal SNR is `sqrt(sc |s|^2)`.

The chain is linear, so `x = clean signal + processed noise`, and several sources simply add.

**Nodes.** `CleanSignal` reads z in the SSB frame, `CleanSignalLframe` converts columns 5-8 from the L-frame first
(`coordinates.lframe_to_ssb_z`). `CleanSignalChain[Lframe]` takes one block per source, simulates all sources in one
call and returns the sum. `AddNoise` adds noise from its own PRNG stream; z only gives the batch size. Every call is
cut into blocks of exactly `chunk` rows (the last block padded), so the jitted kernels compile once.

**Offline data sets.** `simulate_dataset(theta, frame, x_obs, ...)` simulates one source per row, adds noise
(`AddNoise(seed=1000 + seed)`), and projects the data onto an SVD basis of the first `n_basis` clean signals
(uncentred, computed from their Gram matrix, as falcon's DynamicSVD). It returns the projected data, the projected
observation, the eigenvalues, the per-component noise std, the basis and the simulation time.

## Main classes and functions

- `import_stack()`: imports mbhb_ns in the right order (see [`coordinates.py`](coordinates.md)) and returns
  `(mbhb_sbi.data, to_whitened_td)`.
- `window_t_start(grid)`: the time of the first sample of the fixed window (the start of mbhb_ns's standard one-day
  merger window, also that of the Radler window).
- `process_window(window, grid)`: a TD window `{A, E, t_s, dt}` -> the whitened band vector `(4 M,)` (Tukey taper,
  `dt * rfft`, analysis band, phase origin at absolute time 0, whitening).
- `to_whitened_td(x, grid)`: whitened band vector(s) -> whitened TD `(..., 2, 8640)`, unit noise variance per sample.
- `ObservationPipeline(signal_padding=1)`: `clean(theta)`, `noise(key, theta)`, `exponent_scale`; also
  `clean_td`, `noise_td` (unwhitened A/E), `process_td` (the window chain) and `reference_clean` (a NumPy check).
- `pipeline(signal_padding=1)`: the process-wide cached `ObservationPipeline` (jit compilation is slow).
- `CleanSignal`, `CleanSignalLframe`: one source, `simulate_batch(batch_size, z)`.
- `CleanSignalChain`, `CleanSignalChainLframe(tc_range, tc_param="absolute")`: N sources,
  `simulate_batch(batch_size, *zs)`; column 5 of every block is that source's t_c, and `tc_range` is the nodes'
  t_c prior range (read by `run.py` for the prior box).
- `AddNoise(seed=0)`: `simulate_batch(batch_size, s, z)`; `seed=None` draws a seed from the OS.
- `whiten_ldc_window(window)`: LDC window (`data.load_merger_window`) -> `(2, 8640)` float32
  (`process_window` + `to_whitened_td`).
- `simulate_dataset(theta, frame, x_obs, *, seed, n_components, n_basis, batch, signal_padding=1)`.
- `FRAME_TARGETS`, `target_frame(target)`: the clean-signal `_target_` of each frame.

Environment: `REFINE_SIM_CHUNK` (rows per jitted call in `simulate_dataset`, default 512) and `REFINE_EIGH_CPU=1`
(Gram eigendecomposition on the CPU) save GPU memory; `scripts/pipeline.sh` sets 64 and 1 with `LOCAL_12GB=1`.

## Pitfalls

- **Import order.** Reach mbhb_ns only through `import_stack()` or `coordinates.import_mbhb_ns()`.
- **Keep `num_actors: 1` for node `x`.** falcon gives every actor the same arguments, so several `AddNoise`
  actors with a fixed seed replay each other's noise.
- **`chunk` is part of the noise stream.** `AddNoise` draws one key per padded call, so the same seed with another
  `chunk` (or `REFINE_SIM_CHUNK`) gives other noise realisations.
- **t_c must be later than the buffer start** (`content_start`, `TC_ABS - 10.8 h` for `signal_padding: 1`);
  `clean` raises otherwise. The ±6 h prior is fine; a wider t_c prior needs `signal_padding >= 2`.
- **dtypes.** The nodes return float32; `ObservationPipeline` methods return float64.
