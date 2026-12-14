# Data

All observations are built by `src/data.py` on the CPU. The Radler and multi-source observations are reproducible bit
for bit, and `tests/test_data.py` rebuilds them and compares. `data/injections/` holds the 100 injections of the
paper; `--injections N` draws a new population from the prior in the same format (see below). The script requires at least one option, and it never overwrites: a step whose outputs
exist says so and is skipped. Delete the files to rebuild them.

```
data/
  LDC1-1_MBHB_v2_FD.hdf5          the LDC1-1 ("Radler") file, downloaded (not in git)
  LDC1-1_MBHB_v2_FD_noiseless.hdf5  its noiseless version, downloaded (not in git; only for components.npz)
  radler/            x_obs_ours_1d.npy, z_true_1d.npy, components.npz
  injections/        settings.json, injection_000 .. injection_099/{x_obs.npy, z_true.npy, meta.json, components.npz}
  two_source_ovl/    x_obs.npy, z_true.npy, components.npz, summary.json
  three_source_ovl/  the same for three sources
```

## The common format

- **Observations.** Every observation `x_obs` is a `(2, 8640)` float32 array: the whitened A and E channels at a
  10 s cadence over one day. The day is the fixed window centred on the Radler merger time, `TC_ABS`.
- **Whitening.** The chain is Tukey taper -> rfft -> analysis band -> division by the noise amplitude -> irfft. It is
  normalised so that pure noise has unit variance per sample. Simulations go through the identical chain
  (`simulator.py`).
- **Log-likelihood.** It is `-sc |x - h|^2 / 2` with `sc = 2M/n` (`ObservationPipeline.exponent_scale`).
- **Truths.** `z_true` holds 11 numbers per source in the SSB frame, in falcon's column order:

```
0 log10_Mc   1 eta   2 log10_DL [Mpc]   3 cos_iota   4 phi0   5 t_c [Julian yr from TC_ABS]
6 lambda     7 sin_beta   8 psi   9 a1   10 a2
```

  phi0 and psi are marginalised in every likelihood and posterior. N sources are N blocks side by side.
- **`components.npz`** (every data set): `s`, the N clean (noiseless) signals `(N, 2, 8640)` float32, `noise`
  `(2, 8640)` float32 and `z_true`, with `s.sum(0) + noise = x_obs`. Only the waveform reconstruction and the final
  figure use it: `s` is the injected signal h_inj there.

## `--radler`

The LDC1-1 MBHB-0 data ("Radler", noisy, frequency-domain generation). The products below ship with the repository;
the LDC files are needed only to rebuild or check them:

```bash
wget https://lisa-ldc.in2p3.fr/media/uploads/LDC1-1_MBHB_v2_FD.hdf5 -P data/
wget https://lisa-ldc.in2p3.fr/media/uploads/LDC1-1_MBHB_v2_FD_noiseless.hdf5 -P data/     # for components.npz
python src/data.py --radler
```

The files may sit in `data/` or in `data/radler/`.

- **`x_obs_ours_1d.npy`.**
  1. `mbhb_ns.ldc.load_merger_window` reads the 8640 TDI samples (X, Y, Z) centred on the merger and forms A, E, T.
  2. `simulator.whiten_ldc_window` whitens A and E with the simulation chain.
- **`z_true_1d.npy`** (float32, as in the paper). It comes from the file header (`H5LISA/GWSources/MBHB-0`) through
  `coordinates.ldc_params_to_z`:
  - Mc and eta from `Mass1` and `Mass2`, which are already detector-frame;
  - `log10_DL` from `Distance` (Gpc -> Mpc);
  - a1 and a2 from `Spin * cos(PolarAngleOfSpin)`;
  - lambda, and sin_beta from `EclipticLatitude`;
  - iota and psi from the initial orbital angular momentum (`InitialPolarAngleL`, `InitialAzimuthalAngleL`; LDC
    manual eqs. 16-17), with psi reduced to [0, pi);
  - phi0 = `PhaseAtCoalescence`;
  - t_c = 0, because the window is centred on the merger.

  The optimal SNR of this truth is 390.
- **`components.npz`** (only with `LDC1-1_MBHB_v2_FD_noiseless.hdf5`; otherwise a note is printed and everything
  else works). `s` is the LDC noiseless signal through the same window and whitening as `x_obs`, i.e. the injected
  signal of the paper's Radler figure (identical to the paper's `radler_clean_1d.npy`); `noise = x_obs - s`. It is
  built on the next `--radler` call when the noiseless file appears, without touching `x_obs` and `z_true`. It is
  not replaced by our waveform model at the truth, which differs from the LDC signal by up to 0.06 (noise sigma 1).

## `--injections N`

```bash
python src/data.py --injections 100            # [--seed 20261029] [--chunk 4]; ~20 s
```

`data/injections/` ships the 100 injections of the paper's coverage test, which the injection pipeline uses. The
command draws a population from the single-source prior of `config_1src.yml` in the same format; it is not meant to
regenerate the shipped files (they exist, so it skips them; build a new population in another folder or after
deleting them):

- **Seeds.** Injection i gets three uint32 seeds from `SeedSequence(seed).spawn(N)[i]`:
  - `parameter_seed`, for its parameters (uniform in the prior box);
  - `noise_seed`, for its observation noise;
  - `training_noise_seed`, for falcon's simulator during its training (`submit_injections.sbatch` passes it as
    `NOISE_SEED`).
- **Reproducibility.** Row i depends only on (seed, i). `--injections 10` gives the first ten of the 100, and an
  interrupted run resumes with identical results.
- **Signals.** Clean signals are computed in chunks of 4, aligned to absolute indices. The noise of each injection
  is one realisation from its own key.
- **`meta.json`.** It records the seeds, the optimal SNR and the truth.
- **`components.npz`.** The clean signal and the noise of `x_obs`. Injection folders made before this file existed
  get it on the next `--injections N` call; their `x_obs` is recomputed and must match bit for bit (otherwise the
  script stops and changes nothing).

## `--sources N`

```bash
python src/data.py --sources 2                 # data/two_source_ovl/
python src/data.py --sources 3                 # data/three_source_ovl/
#   [--spacing 0.5] [--indices 54,97,34] [--seed 20261029] [--noise-seed 20261207] [--out DIR]
```

N overlapping mergers in one day:

- **Source 1** is the Radler truth.
- **Sources 2..N** are the injections listed in `--indices`: 54, 97 and 34 of the seed-20261029 population. They
  are read from `data/injections/` when present, and otherwise drawn from the same population.
- **Merger times.** Only the merger times are moved: `t_c,k = (k - (N-1)/2) * spacing` hours, k = 0..N-1. With the
  default 0.5 h spacing, the 2-source mergers are at -15 / +15 min and the 3-source mergers at -30 / 0 / +30 min.
- **Noise.** One noise realisation (seed 20261207) is used for every N, and it is independent of falcon's training noise.
- **Ordering check.** The configs order the sources by merger time in the L-frame, so the script checks that the
  L-frame merger times are increasing and inside the ±6 h prior. The L-frame and SSB `t_c` differ by up to ~500 s.

Outputs:

- `x_obs.npy`;
- `z_true.npy`, `(11 N,)`, SSB;
- `components.npz`, with `s` (the N clean signals, `(N, 2, 8640)`), `noise` and `z_true`. The waveform
  reconstruction plots the true signals from it.
- `summary.json`, with the SNRs (Radler 390, injection 54 306, injection 97 319), the pairwise overlaps and the
  L-frame times.

## Reproducibility note: import order

`import mbhb_ns` switches JAX to 64-bit. rippleGW builds module-level constants when it is imported, so a rippleGW
imported before mbhb_ns keeps 32-bit constants. Every simulation of the project, training included, used that order.
Importing mbhb_ns first changes the waveforms at the 1e-4 level, and the data would no longer be reproduced bit for
bit.

The code therefore reaches mbhb_ns only through `coordinates.import_mbhb_ns()`, which imports rippleGW first, or
through `simulator.import_stack()`, which calls it. Do the same in new code. `tests/test_simulator.py` checks the
order.
