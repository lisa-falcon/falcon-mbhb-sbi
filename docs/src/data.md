# `data.py`

Builds the observations of the four pipelines (stage "0. data" of the README, run once on the CPU before any
training): the Radler observation from the LDC1-1 file (`--radler`), the coverage-test injections drawn from the
single-source prior (`--injections N`), and the N-source overlapping observations (`--sources N`). Its outputs in
`data/` are the `observed:` files of the configs (and, for injections, `OBSERVED` / `NOISE_SEED` of
`submit_injections.sbatch`); the truths are read by the post-training stages. It imports
[`coordinates.py`](coordinates.md) (as `C`) at module level and [`simulator.py`](simulator.md) inside the build
functions. `tests/test_data.py` rebuilds the committed Radler and multi-source observations and compares them bit for bit;
the shipped `data/injections/` are the paper's injections, which `--injections N` does not regenerate (it draws a
new population from the prior). The data layout
and the parameter derivations are described in [../data.md](../data.md).

## Usage

```bash
python src/data.py --radler                       # data/radler/{x_obs_ours_1d.npy, z_true_1d.npy, components.npz}
python src/data.py --injections 100               # data/injections/injection_NNN/{x_obs.npy, z_true.npy, meta.json, components.npz}
python src/data.py --sources 2                    # data/two_source_ovl/{x_obs.npy, z_true.npy, components.npz, summary.json}
python src/data.py --sources 3 --spacing 0.5      # data/three_source_ovl/...
```

At least one of `--radler`, `--injections N`, `--sources N` is required (otherwise `argparse` exits with "give at
least one of ..."). Options combine and run in the order radler -> injections -> sources.

| flag | type | default | used by | meaning |
|---|---|---|---|---|
| `--radler` | flag | off | | build `data/radler` from the LDC1-1 file |
| `--injections N` | int | none | | build N injections in `data/injections` |
| `--sources N` | int | none | | build an N-source overlapping observation |
| `--seed` | int | 20261029 (`INJECTION_SEED`) | injections, sources | injection population seed |
| `--chunk` | int | 4 | injections | injections per jitted signal call |
| `--spacing` | float | 0.5 | sources | hours between adjacent mergers |
| `--indices` | str | `"54,97,34"` | sources | comma-separated injections used as sources 2..N |
| `--noise-seed` | int | 20261207 (`SOURCES_NOISE_SEED`) | sources | noise seed of the multi-source observation |
| `--out` | Path | from N and `--spacing` | sources | output folder of `--sources` |

`--injections 0` or `--sources 0` count as "not given". The script needs `LDC1-1_MBHB_v2_FD.hdf5` in `data/radler/`
or `data/` for `--radler` (and for `--sources` when `data/radler/z_true_1d.npy` is missing):

```bash
wget https://lisa-ldc.in2p3.fr/media/uploads/LDC1-1_MBHB_v2_FD.hdf5 -P data/
wget https://lisa-ldc.in2p3.fr/media/uploads/LDC1-1_MBHB_v2_FD_noiseless.hdf5 -P data/     # only for data/radler/components.npz
```

From Python (with `_FALCON_MBHB_DATA_ENV=1` set beforehand, see Pitfalls):

```python
import os; os.environ["_FALCON_MBHB_DATA_ENV"] = "1"; os.environ["JAX_PLATFORMS"] = "cpu"
from pathlib import Path
import data
b = data.prior_bounds()                                  # (11, 2)
z, seeds = data.draw_population(b, 100, data.INJECTION_SEED)
data.make_sources(2, out=Path("/some/scratch/two"))      # what tests/test_data.py does (into tmp_path)
```

## Inputs and outputs

Read:

- `data/radler/LDC1-1_MBHB_v2_FD.hdf5` or `data/LDC1-1_MBHB_v2_FD.hdf5` (`find_ldc_file`), through
  `mbhb_ns.ldc.load_merger_window`;
- `config_1src.yml`, `graph.z.simulator.priors` (the prior box);
- for `--sources`: `data/radler/z_true_1d.npy`, `data/injections/injection_NNN/z_true.npy` and
  `data/injections/settings.json` when present.

Written (all observations `(2, 8640)` float32 = whitened A, E at 10 s over the fixed day centred on `TC_ABS`; all
truths in the SSB frame, falcon column order of [`coordinates.py`](coordinates.md)):

| folder | file | content |
|---|---|---|
| `data/radler/` | `x_obs_ours_1d.npy` | `(2, 8640)` float32, the whitened LDC window |
| | `z_true_1d.npy` | `(11,)` **float32** (the paper's truth file is float32) |
| | `components.npz` | `s` `(1, 2, 8640)` float32 (the LDC noiseless signal, whitened), `noise` = x_obs - s, `z_true` `(11,)` float64; only with the noiseless file |
| `data/injections/` | `settings.json` | `seed`, `chunk`, `bounds` (11 x 2), `labels`, `config` (`"config_1src.yml"`), `n` |
| `injection_NNN/` | `x_obs.npy` | `(2, 8640)` float32, clean + noise |
| | `z_true.npy` | `(11,)` float64 |
| | `meta.json` | `index`, `campaign_seed`, `parameter_seed`, `noise_seed`, `training_noise_seed`, `snr`, `z_true`, `labels` |
| | `components.npz` | `s` `(1, 2, 8640)` float32 (clean), `noise` `(2, 8640)` float32, `z_true` `(11,)` float64 |
| `<word>_source_<tag>/` | `x_obs.npy` | `(2, 8640)` float32 |
| | `z_true.npy` | `(11 N,)` float64 |
| | `components.npz` | `s` `(N, 2, 8640)` float32 (clean signals), `noise` `(2, 8640)` float32, `z_true` `(11 N,)` float64 |
| | `summary.json` | `n_sources`, `spacing_hours`, `sources`, `injection_seed`, `noise_seed`, `tc_ssb_hours`, `tc_lframe_hours`, `snr_sources`, `snr_total`, `overlap_matrix`, `labels`, `z_true_ssb` |

`<word>` is `two`, `three`, `four`, `five` (`COUNT_WORDS`), else the digits of N; `<tag>` is `ovl` when
`np.isclose(spacing, 0.5)`, else `f"{spacing:g}h"` (e.g. `two_source_1h`).

Each step prints one summary line (shape, std and optimal SNR for Radler; SNR median and range for injections;
merger times, SNRs and overlaps for sources).

## How it works

### Start-up: re-execution on the CPU

At import, unless `_FALCON_MBHB_DATA_ENV == "1"`, the module replaces the current process (`os.execve`) with
`python <abs path of data.py> <args>` and the environment `_FALCON_MBHB_DATA_ENV=1`, `JAX_PLATFORMS=cpu`,
`CUDA_VISIBLE_DEVICES=""`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `OMP_NUM_THREADS` (kept if set, else `4`). The
reason (module docstring): the data must not depend on the GPU's floating-point paths. It then puts `src/` on
`sys.path` and imports `coordinates`.

### Skipping

Every step first checks its outputs. `_skip(folder, names)` prints "... already exist; skipped (delete them to
rebuild)" when all named files exist. Radler checks `x_obs_ours_1d.npy, z_true_1d.npy`, and `components.npz`
separately; sources check `x_obs.npy, z_true.npy, components.npz` (not `summary.json`); injections check
`x_obs.npy, z_true.npy, meta.json, components.npz` per injection and build only the missing ones (an injection
lacking only `components.npz` is recomputed and must reproduce its `x_obs.npy` bit for bit).

### `--radler` (`make_radler`)

1. `C.import_mbhb_ns()` (rippleGW first), then `load_merger_window(h5)`: the 8640 TDI samples centred on
   `CoalescenceTime`, converted to A, E, T, plus the header dict `params`.
2. `x = simulator.whiten_ldc_window(window)`: the same whitening as every simulation.
3. `z = C.ldc_params_to_z(window["params"])` (float64); saved as float32.
4. The optimal SNR printed is computed from the float64 `z` with `simulator.pipeline(1).clean` and
   `exponent_scale` (about 390).
5. `components.npz` (`_radler_components`, also when the observation already exists): `find_ldc_file(LDC_NOISELESS)`;
   if missing, a note with the `wget` command and nothing else. Otherwise
   `s = whiten_ldc_window(load_merger_window(noiseless))` (float32, the same window: both files share the time
   stamps and `CoalescenceTime`), `noise = x_obs - s`, `z_true` from `z_true_1d.npy`.

### `--injections N` (`make_injections`)

1. **Prior box.** `prior_bounds()` reads the 11 `[uniform, lo, hi]` entries of `graph.z.simulator.priors` in
   `config_1src.yml`; any other form raises `ValueError`.
2. **Settings.** If `settings.json` exists, its contents without `n` must equal the current `seed`, `chunk`,
   `bounds`, `labels`, `config`; otherwise `SystemExit` ("use another folder or delete it"). It is (re)written
   before building with `n = max(n, n_before)`.
3. **Population** (`draw_population`). `np.random.SeedSequence(seed).spawn(max(n, 2))[:n]`; each child spawns three
   streams, and each stream's `generate_state(1, uint32)[0]` gives `parameter_seed`, `noise_seed`,
   `training_noise_seed`. Parameters: `default_rng(parameter_seed).uniform(lo, hi)` over the 11 columns. A child
   depends only on (seed, i), so row i is independent of N, of the chunking and of restarts
   (`test_population_is_prefix_stable`). All 3 n seeds must be distinct, else `RuntimeError`.
4. **Signals.** `theta = C.z_to_theta11(z)` (the drawn z are used as SSB coordinates). For each chunk
   `[start, start + chunk)` aligned to absolute indices that contains an injection to build, the block is padded to
   `chunk` rows by repeating its last row and passed to `bp.clean` (`bp = simulator.pipeline(1)`); the result is cast
   to float32.
5. **Noise.** Per injection, independent of batching: `bp.noise(jax.random.PRNGKey(noise_seed), theta[i:i+1])[0]`
   (one key, a fixed one-row split), float32.
6. `x = clean + noise` (float32). Non-finite values raise `RuntimeError`. Writes `x_obs.npy`, `z_true.npy`
   (float64), `meta.json` with the optimal SNR sqrt(sc |s|^2) of the float32 clean signal, and `components.npz`
   (`s = clean[None]`, `noise`, `z_true`). For an injection that already has the first three files, `x` must equal
   the stored `x_obs.npy` bit for bit (else `SystemExit`), and only `components.npz` is written.

`training_noise_seed` is not used here; `scripts/pipeline.sh` passes it to falcon as `graph.x.simulator.seed` for
that injection.

### `--sources N` (`make_sources`)

1. Checks: N >= 2 and at least N - 1 entries in `--indices` (else `SystemExit`). The Radler truth is built first if
   missing (`make_radler()`).
2. **Truths.** Source 1: `data/radler/z_true_1d.npy` (float32, cast to float64). Sources 2..N:
   `partner_truths(indices[:N-1], seed)` reads `injection_NNN/z_true.npy`; any missing ones are redrawn with
   `draw_population(prior_bounds(), max(missing) + 1, seed)` (nothing is written to `data/injections`). If some are
   present, some missing, and `settings.json` holds another seed, it raises `SystemExit`.
3. **Merger times.** Only column 5 changes: t_c,k = (k - (N - 1)/2) * spacing hours (SSB, from `TC_ABS`),
   k = 0..N-1. All other parameters, including the sky positions, keep their values.
4. **Ordering check.** `C.ssb_to_lframe_z(zs)` gives the L-frame merger times (the frame in which the multi-source
   priors order t_c). They must be strictly increasing and strictly inside `TC_RANGE` (±6 h); otherwise
   `SystemExit`.
5. **Simulation.** `simulator.CleanSignal(chunk=max(2, N), signal_padding=1)` gives the N clean signals in one call.
   The noise is `simulator.AddNoise(seed=noise_seed, chunk=1).simulate_batch(1, zeros, zs[:1])[0]`, i.e. one
   realisation from the first subkey of `PRNGKey(noise_seed)`. x = (s_1 + ... + s_N + noise) as float32, summed in
   source order.
6. **Diagnostics.** SNR_k = sqrt(sc |s_k|^2), total SNR of the summed clean signal, and the overlap matrix
   O_ij = sc <s_i, s_j> / (SNR_i SNR_j), sc = `exponent_scale` = 2M/n.

## API reference

### Helpers

| function | description |
|---|---|
| `_exists(paths) -> bool` | all paths exist |
| `_rel(path) -> str` | path relative to the repository if inside it, else absolute |
| `_skip(folder, names) -> bool` | prints the skip message and returns True when all `folder/name` exist |
| `_write_json(path, obj)` | `json.dumps(obj, indent=1)` plus newline |
| `_snr(x, scale) -> float` | sqrt(scale * sum(x^2)) in float64 |

### Radler

**`find_ldc_file(name: str = LDC_FILE) -> Path | None`**: the first existing of `data/radler/<name>`,
`data/<name>` (`LDC_FILE` or `LDC_NOISELESS`).

**`make_radler(out: Path = DATA / "radler") -> None`**: see above: `_radler_observation` unless its two files exist
(`SystemExit` with the `wget` command when the LDC file is missing), then `_radler_components`.

### Injections

**`prior_bounds(config: Path = CONFIG_1SRC) -> np.ndarray`**: `(11, 2)` float box of the single-source prior.

**`draw_population(bounds, n: int, seed: int)`** -> `(z (n, 11) float64, seeds: list of dicts)`. Requires n >= 1
and 0 <= seed < 2^32 (`ValueError`); `RuntimeError` on a seed collision.

**`make_injections(n: int, seed: int = INJECTION_SEED, chunk: int = 4, out: Path = DATA / "injections") -> None`**:
see above.

### Multi-source

**`source_folder(n: int, spacing: float) -> Path`**: `DATA / f"{word}_source_{tag}"`.

**`partner_truths(indices, seed: int, injections: Path = DATA / "injections")`** -> list of `(11,)` float64 arrays
in the order of `indices`.

**`make_sources(n, spacing=0.5, indices=SOURCES_INDICES, seed=INJECTION_SEED, noise_seed=SOURCES_NOISE_SEED,
out=None) -> None`**: see above. `out=None` means `source_folder(n, spacing)`.

### CLI

**`main(argv=None)`**: parses the flags above and calls `make_radler`, `make_injections`, `make_sources` in that
order. `--indices` is split on commas (empty entries dropped) and converted to int.

## Constants, seeds and environment variables

| name | value | meaning |
|---|---|---|
| `SRC`, `REPO` | `src/`, the repository root | resolved from `__file__` |
| `DATA` | `REPO / "data"` | output root (independent of the CWD) |
| `CONFIG_1SRC` | `REPO / "config_1src.yml"` | source of the prior box |
| `LDC_FILE` | `"LDC1-1_MBHB_v2_FD.hdf5"` | |
| `LDC_URL` | `https://lisa-ldc.in2p3.fr/media/uploads/LDC1-1_MBHB_v2_FD.hdf5` | |
| `INJECTION_SEED` | 20261029 | the injection campaign of the paper |
| `SOURCES_NOISE_SEED` | 20261207 | the shared noise of the multi-source observations |
| `SOURCES_INDICES` | (54, 97, 34) | injections used as sources 2, 3, 4 |
| `SEED_KEYS` | `("parameter_seed", "noise_seed", "training_noise_seed")` | per-injection seed names, in spawn order |
| `COUNT_WORDS` | {2: "two", 3: "three", 4: "four", 5: "five"} | folder names |

| environment variable | read / set | effect |
|---|---|---|
| `_FALCON_MBHB_DATA_ENV` | read | `"1"`: do not re-execute (set by the re-exec itself and by `tests/conftest.py`) |
| `JAX_PLATFORMS`, `CUDA_VISIBLE_DEVICES`, `XLA_PYTHON_CLIENT_PREALLOCATE` | set on re-exec | `cpu`, `""`, `false` |
| `OMP_NUM_THREADS` | read, set on re-exec | kept if set, else `4` |

## Pitfalls

- **Importing `data` re-executes the process.** Without `_FALCON_MBHB_DATA_ENV=1`, `import data` (not only running
  the script) calls `os.execve` and replaces the importing interpreter by `python src/data.py <its argv>`. Set the
  variable first, as `tests/conftest.py` does; then also make sure JAX is on the CPU yourself.
- **Bit-for-bit reproduction** depends on: the CPU backend; the rippleGW-before-mbhb_ns import order
  ([`coordinates.py`](coordinates.md)); the chunk alignment (`--chunk` is stored in `settings.json`, and a folder
  built with another chunk is refused, because the batch shape of the jitted call is part of what is reproduced);
  the padding of a short chunk by repeating its last row; the one-key-per-injection noise; `chunk=max(2, N)` and
  `chunk=1` in `make_sources`; and the float32 casts and summation order.
- **Never overwrites.** Changed code does not regenerate existing outputs; delete the files. For sources, only
  `x_obs.npy`, `z_true.npy`, `components.npz` are checked, so a missing `summary.json` alone is not rebuilt.
- **`--seed` is not checked against complete injection folders.** `partner_truths` compares the seed in
  `settings.json` only when some of the requested injections are missing and some present. If all are present it
  uses them whatever `--seed` says; if all are missing it redraws them from `--seed` without comparing.
- **Different noise constructions.** Injections use `PRNGKey(noise_seed)` directly (one-row split); the
  multi-source noise uses the first subkey of `PRNGKey(noise_seed)` through `AddNoise`. Both are fixed and
  reproduced, but do not reuse one recipe for the other.
- **Population frame.** Injection parameters are drawn uniformly in the box of `config_1src.yml` and used as SSB
  coordinates, while the training configs use the same box as an L-frame prior by default (`frame: lframe`). The
  t_c of the two frames differ by up to ~500 s.
- **Radler truth dtype.** `z_true_1d.npy` is float32; the printed SNR uses the float64 truth before the cast.
- **Default `--indices`** has 3 entries, so `--sources N` with N >= 5 needs an explicit `--indices`.
