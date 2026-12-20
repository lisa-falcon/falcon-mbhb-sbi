# Data

All observations of the four pipelines ship with the repository in `data/`. They were built on the CPU by
`src/data.py`; how it works is in [src/data.md](src/data.md).

```
data/
  radler/            x_obs_ours_1d.npy, z_true_1d.npy, components.npz
  injections/        settings.json, injection_000 .. injection_099/{x_obs.npy, z_true.npy, meta.json, components.npz}
  two_source_ovl/    x_obs.npy, z_true.npy, components.npz, summary.json
  three_source_ovl/  the same for three sources
```

## Common format

- **`x_obs`**: `(2, 8640)` float32, the whitened A and E channels at a 10 s cadence over one day. The day is a fixed
  window centred on the Radler merger time `TC_ABS`. Simulations use the same whitening, which gives pure noise unit
  variance per sample ([src/simulator.md](src/simulator.md)).
- **`z_true`**: 11 numbers per source, SSB frame, in the column order of the configs. N sources are N blocks of 11.

  ```
  0 log10_Mc   1 eta   2 log10_DL [Mpc]   3 cos_iota   4 phi0   5 t_c [Julian yr from TC_ABS]
  6 lambda     7 sin_beta   8 psi   9 a1   10 a2
  ```

  phi0 and psi are marginalised everywhere, so the posteriors have 9 parameters per source.
- **`components.npz`**: `s`, the clean signal of every source `(N, 2, 8640)`; `noise`, `(2, 8640)`; `z_true`. They
  satisfy `s.sum(0) + noise = x_obs`. `s` is the injected signal h_inj of the waveform panels of the final figures.

## Radler (`radler/`)

The LDC1-1 MBHB-0 data set ("Radler"): noisy TDI data, converted to A and E, cut to the day around the merger and
whitened.

- `z_true_1d.npy` (float32): the truth from the LDC file header, converted to z
  ([src/coordinates.md](src/coordinates.md)). t_c = 0, since the window is centred on the merger. Optimal SNR 390.
- `components.npz`: `s` is the LDC noiseless signal through the same window and whitening; `noise = x_obs - s`.

The two LDC files (`LDC1-1_MBHB_v2_FD.hdf5` and `LDC1-1_MBHB_v2_FD_noiseless.hdf5`) are not in git. They are needed
only to rebuild these files.

## Injections (`injections/`)

100 sources drawn uniformly from the single-source prior of `config_1src.yml`, each with its own noise: the coverage
test of the paper. Injection i gets three uint32 seeds from the master seed 20261029 (`SeedSequence`):

| seed | used for |
|---|---|
| `parameter_seed` | its parameters |
| `noise_seed` | the noise of its observation |
| `training_noise_seed` | falcon's simulator noise when training on it (`NOISE_SEED` of the pipeline) |

Injection i depends only on (master seed, i), so the first ten of any population size are the same. `meta.json`
holds the seeds, the optimal SNR and the truth; `settings.json` holds the master seed and the prior box.

## Multi-source (`two_source_ovl/`, `three_source_ovl/`)

N overlapping mergers in the same day, in one noise realisation (seed 20261207, independent of falcon's training
noise):

| source | parameters | SSB merger time, 2 sources | SSB merger time, 3 sources | optimal SNR |
|---|---|---|---|---|
| 1 | Radler | −15 min | −30 min | 390 |
| 2 | injection 054 | +15 min | 0 | 306 |
| 3 | injection 097 | – | +30 min | 319 |

Only the merger times differ from the original sources: t_c,k = (k − (N−1)/2) × 0.5 h, k = 0 .. N−1. The configs
order the sources by merger time in the training frame (L-frame), so the L-frame merger times must also increase;
`src/data.py` checks this. `summary.json` lists the SNRs, the pairwise overlaps and the merger times in both frames.

## Rebuilding

The rebuild commands are in the [README](../README.md). `src/data.py` never overwrites: a step whose outputs exist
is skipped, so delete the files first. The Radler and multi-source files are reproduced bit for bit;
`tests/test_data.py` checks this (Radler only when the LDC file is present). Bit-for-bit reproduction needs
rippleGW to be imported before mbhb_ns ([src/coordinates.md](src/coordinates.md)).
