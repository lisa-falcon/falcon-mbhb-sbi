# `data.py`

Builds the observations that the pipelines analyse: the Radler observation from the LDC1-1 file, single-source
injections drawn from the prior, and N-source overlapping observations. It runs once, on the CPU, before any
training. The files it writes, their format and the parameters of every data set are described in
[data.md](../data.md); this page describes the script.

## How it is used

```bash
python src/data.py --radler                       # data/radler/{x_obs_ours_1d.npy, z_true_1d.npy, components.npz}
python src/data.py --injections 100               # data/injections/injection_NNN/{x_obs.npy, z_true.npy, meta.json, components.npz}
python src/data.py --sources 2                    # data/two_source_ovl/{x_obs.npy, z_true.npy, components.npz, summary.json}
python src/data.py --sources 3 --spacing 0.5      # data/three_source_ovl/...
```

At least one of `--radler`, `--injections N`, `--sources N` is required; they combine and run in that order.
Other options: `--seed` (injection population, default 20261029), `--chunk` (injections per jitted call, default 4),
`--spacing` (hours between mergers, default 0.5), `--indices` (injections used as sources 2..N, default `54,97,34`),
`--noise-seed` (multi-source noise, default 20261207), `--out` (output folder of `--sources`).

`--radler` needs `LDC1-1_MBHB_v2_FD.hdf5` in `data/` or `data/radler/`; `components.npz` also needs
`LDC1-1_MBHB_v2_FD_noiseless.hdf5` (without it that file is skipped with a note). The download commands are in
[data.md](../data.md).

## How it works

All observations go through the same whitening as the simulations ([`simulator.py`](simulator.md)), and all truths
are 11-column SSB vectors ([`coordinates.py`](coordinates.md)).

- **`--radler`.** Loads the one-day window centred on the merger (`load_merger_window`), whitens it
  (`simulator.whiten_ldc_window`) and reads the truth from the file header (`coordinates.ldc_params_to_z`).
  `components.npz` is the noiseless LDC signal through the same chain, with `noise = x_obs - s`.
- **`--injections N`.** Reads the 11 uniform priors of `config_1src.yml` (`graph.z`). Injection i gets three uint32
  seeds from `SeedSequence(seed).spawn(...)[i]`: `parameter_seed` (its parameters, drawn uniformly in the prior box
  and used as SSB coordinates), `noise_seed` (its noise) and `training_noise_seed` (passed by `scripts/pipeline.sh`
  to falcon as `graph.x.simulator.seed`). Injection i depends only on (seed, i), so `--injections 10` gives the
  first ten of `--injections 100`. `x_obs` = clean signal + noise.
- **`--sources N`.** Source 1 is the Radler truth, sources 2..N are the injections in `--indices` (read from
  `data/injections/`, or drawn from the `--seed` population if absent). Only the merger times are changed:
  t_c,k = (k - (N - 1)/2) × spacing hours from `TC_ABS` (SSB), k = 0..N-1. The L-frame merger times must also be
  increasing and inside ±6 h, because the multi-source configs order the sources in the L-frame; otherwise the
  script stops. x = sum of the N clean signals + one noise realisation (`AddNoise(seed=noise_seed)`).
  `summary.json` lists the SNRs, the overlaps and the merger times in both frames.

Each step prints a summary line (shape, std and SNR for Radler; SNR range for injections; times, SNRs and overlaps
for sources).

## Main classes and functions

- `main(argv=None)`: the command line.
- `make_radler(out)`, `make_injections(n, seed, chunk, out)`, `make_sources(n, spacing, indices, seed, noise_seed, out)`:
  the three steps.
- `prior_bounds(config)`: the `(11, 2)` prior box of `config_1src.yml`.
- `draw_population(bounds, n, seed)`: parameters `(n, 11)` and the per-injection seeds.
- `partner_truths(indices, seed)`, `source_folder(n, spacing)`, `find_ldc_file(name)`: helpers of the steps.
- `load_merger_window(path, duration=86400)`: the one-day TDI window of an LDC file centred on the merger, in A/E/T,
  with the source header (`params`).
- `INJECTION_SEED = 20261029`, `SOURCES_NOISE_SEED = 20261207`, `SOURCES_INDICES = (54, 97, 34)`.

## Pitfalls

- **Importing `data` restarts the process.** Unless `_FALCON_MBHB_DATA_ENV=1` is set, the module re-executes
  itself (`os.execve`) with `JAX_PLATFORMS=cpu`, no visible GPU and `OMP_NUM_THREADS=4` (if unset), so that the
  data do not depend on the GPU. To import it from Python, set that variable first and put JAX on the CPU yourself
  (as `tests/conftest.py` does).
- **It never overwrites.** A step whose outputs exist is skipped; delete the files to rebuild. `--injections` refuses
  a folder whose `settings.json` was made with another seed, chunk or prior box.
- **Bit-for-bit reproduction** of the Radler and multi-source files (checked by `tests/test_data.py`) needs the CPU
  backend and rippleGW imported before mbhb_ns. For injections the chunk is part of the result, which is why it is
  stored in `settings.json`.
- **Shipped injections.** `data/injections/` holds the paper's 100 injections; use them as they are.
  `--injections` makes new injections and does not rebuild that folder exactly.
- **`--sources N` with N >= 5** needs an explicit `--indices` (the default lists three injections).
