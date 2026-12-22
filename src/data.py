"""Build the observations of the four pipelines (CPU only; at least one option is required).

    python src/data.py --radler                       # data/radler/{x_obs_ours_1d.npy, z_true_1d.npy, components.npz}
    python src/data.py --injections 100               # data/injections/injection_NNN/{x_obs.npy, z_true.npy, meta.json, components.npz}
    python src/data.py --sources 2                    # data/two_source_ovl/{x_obs.npy, z_true.npy, components.npz, summary.json}
    python src/data.py --sources 3 --spacing 0.5      # data/three_source_ovl/...

Options can be combined; they run in the order radler -> injections -> sources. Outputs that already exist are never
overwritten: the step says so and is skipped (delete the files to rebuild them).

--radler
    The LDC1-1 ("Radler") observation: a one-day window of the noisy TDI data centred on the merger
    (load_merger_window), whitened by the same chain as every simulation (simulator.whiten_ldc_window),
    and the source's 11-column SSB truth read from the file header (coordinates.ldc_params_to_z). Needs
    LDC1-1_MBHB_v2_FD.hdf5 in data/radler/ or data/:
        wget https://lisa-ldc.in2p3.fr/media/uploads/LDC1-1_MBHB_v2_FD.hdf5 -P data/
    components.npz (the injected signal of the waveform-reconstruction figure; s = the LDC noiseless signal through
    the same window and whitening, noise = x_obs - s) needs LDC1-1_MBHB_v2_FD_noiseless.hdf5 next to it; without it
    that file is skipped with a note, and everything else works:
        wget https://lisa-ldc.in2p3.fr/media/uploads/LDC1-1_MBHB_v2_FD_noiseless.hdf5 -P data/

--injections N  [--seed 20261029] [--chunk 4]
    N injections drawn from the single-source prior of config_1src.yml. Injection i gets three uint32 seeds from
    SeedSequence(seed).spawn(N)[i] (parameters, observation noise, falcon training noise): the population is
    independent of N, of the chunking and of restarts, so `--injections 10` gives the first ten of the 100.
    x_obs = clean signal + one noise realisation, both through the whitening chain; components.npz holds the two
    (s, noise). meta.json holds the seeds; scripts/pipeline.sh passes training_noise_seed to falcon
    (graph.x.simulator.seed) for that injection. Injections made before components.npz existed get it on the next
    run, recomputed and checked bit for bit against their x_obs.npy.

--sources N  [--spacing 0.5] [--indices 54,97,34] [--noise-seed 20261207] [--out DIR]
    N overlapping sources in one window: source 1 is the Radler truth, sources 2..N are the injections listed in
    --indices (their z_true.npy in data/injections/; when that folder lacks them, the same parameters are drawn with
    the --injections population of --seed, without writing injections). Only the merger times are moved:
        t_c,k = (k - (N - 1) / 2) * spacing  hours from TC_ABS (SSB frame),   k = 0 .. N-1
    and all sources share one noise realisation (--noise-seed). The default folder is <two|three|..>_source_ovl for
    spacing 0.5 h, <..>_source_<spacing>h otherwise.

All JAX work runs on the CPU (the script re-executes itself with JAX_PLATFORMS=cpu): the data must not depend on
the GPU's floating-point paths, and a login node is enough (Radler ~1 min, 100 injections ~10 min, sources ~1 min).
"""
from __future__ import annotations

import os
import sys

if os.environ.get("_FALCON_MBHB_DATA_ENV") != "1":     # CPU JAX, few BLAS threads; re-exec once with these set
    env = dict(os.environ, _FALCON_MBHB_DATA_ENV="1", JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="",
               XLA_PYTHON_CLIENT_PREALLOCATE="false", OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "4"))
    os.execve(sys.executable, [sys.executable, os.path.abspath(__file__), *sys.argv[1:]], env)

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

SRC = Path(__file__).resolve().parent
REPO = SRC.parent
sys.path.insert(0, str(SRC))

import coordinates as C                                                # noqa: E402

DATA = REPO / "data"
CONFIG_1SRC = REPO / "config_1src.yml"
LDC_FILE = "LDC1-1_MBHB_v2_FD.hdf5"
LDC_URL = f"https://lisa-ldc.in2p3.fr/media/uploads/{LDC_FILE}"
LDC_NOISELESS = "LDC1-1_MBHB_v2_FD_noiseless.hdf5"
LDC_NOISELESS_URL = f"https://lisa-ldc.in2p3.fr/media/uploads/{LDC_NOISELESS}"
INJECTION_SEED = 20261029            # default seed of --injections
SOURCES_NOISE_SEED = 20261207        # the shared noise of the multi-source observations
SOURCES_INDICES = (54, 97, 34)       # injections used as sources 2, 3, 4 of the multi-source tests
SEED_KEYS = ("parameter_seed", "noise_seed", "training_noise_seed")
COUNT_WORDS = {2: "two", 3: "three", 4: "four", 5: "five"}


def _exists(paths) -> bool:
    return all(Path(p).exists() for p in paths)


def _rel(path) -> str:
    """path relative to the repository when inside it."""
    path = Path(path).resolve()
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def _skip(folder, names) -> bool:
    if _exists(folder / n for n in names):
        print(f"{_rel(folder)}: {', '.join(names)} already exist; skipped (delete them to rebuild)")
        return True
    return False


def _write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1) + "\n")


def _snr(x, scale) -> float:
    return float(np.sqrt(scale * np.sum(np.asarray(x, np.float64) ** 2)))


# ---------------------------------------------------------------------------------------------- Radler
def find_ldc_file(name: str = LDC_FILE) -> Path | None:
    for p in (DATA / "radler" / name, DATA / name):
        if p.is_file():
            return p
    return None


LDC_SOURCE_GROUP = "H5LISA/GWSources/MBHB-0"     # the source header (scalar datasets: Mass1, Distance, ...)
LDC_TDI_DATASET = "H5LISA/PreProcess/TDIdata"     # (N, 4): t, X, Y, Z


def load_merger_window(path, duration: float = 86400.0) -> dict:
    """The window of an LDC file's TDI data centred on the merger, in A/E/T (LDC manual eq. 57).

    Reads only the rows needed. Returns {t_s, t_rel_s, A, E, T, dt, Tobs, N, tc_abs_s, params}: t_s the absolute
    sample times [s], params the source header (LDC_SOURCE_GROUP)."""
    import h5py

    with h5py.File(path, "r") as f:
        src = f[LDC_SOURCE_GROUP]
        params = {k: (v[()].decode() if isinstance(v[()], bytes) else v[()]) for k, v in src.items() if k != "hphcData"}
        tdi = f[LDC_TDI_DATASET]
        t_probe = tdi[:2048, 0]
        dt = float(np.median(np.diff(t_probe)))
        tc = float(params["CoalescenceTime"])
        n_keep = int(round(duration / dt))
        start = int(round(((tc - 0.5 * n_keep * dt) - float(t_probe[0])) / dt))
        if start < 0 or start + n_keep > tdi.shape[0]:
            raise ValueError(f"{path}: window [{start}:{start + n_keep}] outside TDIdata shape {tdi.shape}")
        crop = tdi[start:start + n_keep]

    t, X, Y, Z = crop[:, 0], crop[:, 1], crop[:, 2], crop[:, 3]
    t_s = t.astype(np.float64)
    return dict(t_s=t_s, t_rel_s=t_s - tc, A=(Z - X) / np.sqrt(2.0), E=(X - 2.0 * Y + Z) / np.sqrt(6.0),
                T=(X + Y + Z) / np.sqrt(3.0), dt=dt, Tobs=float(n_keep * dt), N=n_keep, tc_abs_s=tc, params=params)


def make_radler(out: Path = DATA / "radler") -> None:
    names = ("x_obs_ours_1d.npy", "z_true_1d.npy")
    if not _skip(out, names):
        _radler_observation(out, names)
    _radler_components(out, names)


def _radler_components(out: Path, names) -> None:
    """components.npz: the LDC noiseless signal through the same window and whitening as x_obs (s, (1, 2, T)),
    noise = x_obs - s, and the truth; the injected signal h_inj of the reconstruction figure."""
    dest = out / "components.npz"
    if dest.exists():
        print(f"{_rel(dest)} already exists; skipped (delete it to rebuild)")
        return
    h5 = find_ldc_file(LDC_NOISELESS)
    if h5 is None:
        print(f"radler: no {LDC_NOISELESS} in data/radler/ or data/, so no {_rel(dest)} (the injected signal of "
              f"the waveform-reconstruction figure; everything else works without it). Download it with\n"
              f"    wget {LDC_NOISELESS_URL} -P {_rel(DATA)}")
        return
    C.import_mbhb_ns()
    import simulator

    s = np.asarray(simulator.whiten_ldc_window(load_merger_window(str(h5))), np.float32).reshape(2, -1)
    x = np.load(out / names[0]).reshape(2, -1)
    z = np.load(out / names[1]).astype(np.float64)
    np.savez(dest, s=s[None], noise=(x - s).astype(np.float32), z_true=z)
    print(f"radler: wrote {_rel(dest)} from {h5.name}; SNR of the noiseless signal "
          f"{_snr(s, simulator.pipeline(1).exponent_scale):.1f}, std of x_obs - s {np.round((x - s).std(1), 3)}")


def _radler_observation(out: Path, names) -> None:
    h5 = find_ldc_file()
    if h5 is None:
        raise SystemExit(f"{LDC_FILE} not found in data/radler/ or data/. Download it with\n"
                         f"    wget {LDC_URL} -P {DATA}")
    C.import_mbhb_ns()                                # rippleGW before mbhb_ns (see there)
    import simulator

    window = load_merger_window(str(h5))
    x = simulator.whiten_ldc_window(window)
    z = C.ldc_params_to_z(window["params"])
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / names[0], x)
    np.save(out / names[1], z.astype(np.float32))     # the paper's truth file is float32
    bp = simulator.pipeline(1)
    s = bp.clean(C.z_to_theta11(z[None]))[0]
    print(f"radler: wrote {_rel(out)}/{{{', '.join(names)}}} from {h5.name}; "
          f"x {x.shape} {x.dtype}, std {x.std():.3f}, SNR of the truth {_snr(s, bp.exponent_scale):.1f}")


# ---------------------------------------------------------------------------------------------- injections
def prior_bounds(config: Path = CONFIG_1SRC) -> np.ndarray:
    """(11, 2) box of the single-source prior (graph.z of config_1src.yml)."""
    spec = yaml.safe_load(Path(config).read_text())["graph"]["z"]["simulator"]
    priors = spec["priors"]
    if len(priors) != C.N_COLS or any(p[0] != "uniform" for p in priors):
        raise ValueError(f"{config}: expected 11 uniform priors in graph.z")
    return np.array([p[1:3] for p in priors], dtype=float)


def draw_population(bounds, n: int, seed: int):
    """n injections: parameters (n, 11) and per-injection seeds. Row i depends only on (seed, i)."""
    if n < 1 or not 0 <= seed < 2 ** 32:
        raise ValueError("need n >= 1 and a uint32 master seed")
    z, seeds = [], []
    for child in np.random.SeedSequence(seed).spawn(max(n, 2))[:n]:
        streams = child.spawn(3)
        row = {key: int(s.generate_state(1, dtype=np.uint32)[0]) for key, s in zip(SEED_KEYS, streams)}
        z.append(np.random.default_rng(row["parameter_seed"]).uniform(bounds[:, 0], bounds[:, 1]))
        seeds.append(row)
    flat = [v for row in seeds for v in row.values()]
    if len(set(flat)) != len(flat):
        raise RuntimeError("seed collision: choose another master seed")
    return np.asarray(z), seeds


def make_injections(n: int, seed: int = INJECTION_SEED, chunk: int = 4, out: Path = DATA / "injections") -> None:
    bounds = prior_bounds()
    settings = dict(seed=int(seed), chunk=int(chunk), bounds=bounds.tolist(), labels=C.LABELS,
                    config=CONFIG_1SRC.name)
    n_before = 0
    if (out / "settings.json").exists():
        old = json.loads((out / "settings.json").read_text())
        n_before = int(old.pop("n", 0))
        if old != settings:
            raise SystemExit(f"{_rel(out)}/settings.json was made with other settings "
                             f"(seed {old.get('seed')}, chunk {old.get('chunk')}); use another folder or delete it")
    names = ("x_obs.npy", "z_true.npy", "meta.json", "components.npz")
    folder = [out / f"injection_{i:03d}" for i in range(n)]
    todo = [i for i in range(n) if not _exists(folder[i] / f for f in names)]
    if not todo:
        print(f"injections: {_rel(out)}/injection_000..{n - 1:03d} already exist; skipped "
              f"(delete them to rebuild)")
        return
    import jax
    import simulator

    z, seeds = draw_population(bounds, n, seed)
    theta = C.z_to_theta11(z)
    bp = simulator.pipeline(1)
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "settings.json", dict(settings, n=max(n, n_before)))
    print(f"injections: {len(todo)} of {n} to build (seed {seed}, chunk {chunk}) -> {_rel(out)}/")
    snrs = {}
    for start in range(0, n, chunk):                  # chunks aligned to absolute indices: bit-stable on restart
        idx = [i for i in todo if start <= i < start + chunk]
        if not idx:
            continue
        stop = min(n, start + chunk)
        block = theta[start:stop]
        if len(block) < chunk:
            block = np.concatenate([block, np.repeat(block[-1:], chunk - len(block), axis=0)])
        clean = bp.clean(block)[:stop - start].astype(np.float32)
        for i in idx:
            # One PRNG key per injection and a fixed one-row split: the noise does not depend on the batching.
            noise = bp.noise(jax.random.PRNGKey(seeds[i]["noise_seed"]), theta[i:i + 1])[0].astype(np.float32)
            x = clean[i - start] + noise
            if not all(np.isfinite(a).all() for a in (clean[i - start], noise, x)):
                raise RuntimeError(f"non-finite signal or noise in injection {i}")
            folder[i].mkdir(parents=True, exist_ok=True)
            snrs[i] = _snr(clean[i - start], bp.exponent_scale)
            if _exists(folder[i] / f for f in names[:3]):   # an older injection: add components.npz only
                if not np.array_equal(np.load(folder[i] / "x_obs.npy"), x):
                    raise SystemExit(f"{_rel(folder[i])}/x_obs.npy differs from its recomputation; not touched")
            else:
                np.save(folder[i] / "x_obs.npy", x)
                np.save(folder[i] / "z_true.npy", z[i])
                _write_json(folder[i] / "meta.json", dict(index=i, campaign_seed=int(seed), **seeds[i],
                                                           snr=snrs[i], z_true=z[i].tolist(), labels=C.LABELS))
            np.savez(folder[i] / "components.npz", s=clean[i - start][None], noise=noise, z_true=z[i])
        print(f"  injections {start:03d}-{stop - 1:03d} done", flush=True)
    v = np.array(list(snrs.values()))
    print(f"injections: {len(v)} built or completed; optimal SNR median {np.median(v):.0f}, "
          f"range {v.min():.0f}-{v.max():.0f}")


# ---------------------------------------------------------------------------------------------- multi-source
def source_folder(n: int, spacing: float) -> Path:
    word = COUNT_WORDS.get(n, f"{n}")
    tag = "ovl" if np.isclose(spacing, 0.5) else f"{spacing:g}h"
    return DATA / f"{word}_source_{tag}"


def partner_truths(indices, seed: int, injections: Path = DATA / "injections"):
    """z (len(indices), 11) of the listed injections: from data/injections when present, else redrawn."""
    out, missing = {}, []
    for i in indices:
        p = injections / f"injection_{i:03d}" / "z_true.npy"
        if p.exists():
            out[i] = np.load(p).astype(np.float64)
        else:
            missing.append(i)
    if missing:
        if (injections / "settings.json").exists():
            have = json.loads((injections / "settings.json").read_text())["seed"]
            if have != seed and len(missing) < len(indices):
                raise SystemExit(f"{injections} holds the seed-{have} population, not seed {seed}")
        print(f"sources: injections {missing} not in {_rel(injections)}/; drawing their parameters "
              f"from the seed-{seed} population (as --injections would)")
        z, _ = draw_population(prior_bounds(), max(missing) + 1, seed)
        out.update({i: z[i] for i in missing})
    return [out[i] for i in indices]


def make_sources(n: int, spacing: float = 0.5, indices=SOURCES_INDICES, seed: int = INJECTION_SEED,
                 noise_seed: int = SOURCES_NOISE_SEED, out: Path | None = None) -> None:
    if n < 2:
        raise SystemExit("--sources needs N >= 2 (one source: use --radler or --injections)")
    if len(indices) < n - 1:
        raise SystemExit(f"--indices lists {len(indices)} injections; {n - 1} are needed")
    out = Path(out) if out else source_folder(n, spacing)
    names = ("x_obs.npy", "z_true.npy", "components.npz")
    if _skip(out, names):
        return
    radler = DATA / "radler" / "z_true_1d.npy"
    if not radler.exists():
        print("sources: the Radler truth is missing; building data/radler first")
        make_radler()
    import simulator

    indices = list(indices[:n - 1])
    zs = np.stack([np.load(radler).astype(np.float64)] + partner_truths(indices, seed))
    tc_h = [(k - (n - 1) / 2.0) * spacing for k in range(n)]
    zs[:, C.TC_COL] = np.asarray(tc_h) * C.HOUR_YR
    lo, hi = (t / C.HOUR_YR for t in C.TC_RANGE)
    tl = C.ssb_to_lframe_z(zs)[:, C.TC_COL] / C.HOUR_YR               # the frame the priors order t_c in
    if np.any(np.diff(tl) <= 0) or tl.min() <= lo or tl.max() >= hi:
        raise SystemExit(f"L-frame merger times {np.round(tl, 3)} h are not increasing inside the prior "
                         f"[{lo:+.1f}, {hi:+.1f}] h; choose another spacing or other sources")

    clean = simulator.CleanSignal(chunk=max(2, n), signal_padding=1)
    noisy = simulator.AddNoise(seed=noise_seed, chunk=1, signal_padding=1)
    scale = clean._bp.exponent_scale
    noise = noisy.simulate_batch(1, np.zeros((1, 2, clean.n_half), np.float32), zs[:1])[0]
    s = np.asarray(clean.simulate_batch(n, zs))                       # (N, 2, 8640)
    total = s[0].copy()
    for k in range(1, n):
        total = total + s[k]
    x = (total + noise).astype(np.float32)

    snrs = [_snr(s[k], scale) for k in range(n)]
    overlap = [[float(scale * np.sum(s[i].astype(np.float64) * s[j]) / (snrs[i] * snrs[j])) for j in range(n)]
               for i in range(n)]
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "x_obs.npy", x)
    np.save(out / "z_true.npy", zs.reshape(-1))
    np.savez(out / "components.npz", s=s, noise=noise, z_true=zs.reshape(-1))
    _write_json(out / "summary.json", dict(
        n_sources=n, spacing_hours=spacing, sources=["radler"] + [f"injection_{i:03d}" for i in indices],
        injection_seed=seed, noise_seed=noise_seed, tc_ssb_hours=tc_h, tc_lframe_hours=tl.tolist(),
        snr_sources=snrs, snr_total=_snr(total, scale), overlap_matrix=overlap, labels=C.LABELS,
        z_true_ssb=zs.reshape(-1).tolist()))
    print(f"sources: wrote {_rel(out)}/ (radler + injections {indices}); t_c SSB {np.round(tc_h, 3)} h, "
          f"L-frame {np.round(tl, 3)} h; SNR {np.round(snrs, 1)}, total {_snr(total, scale):.1f}; overlaps "
          + ", ".join(f"{i + 1}{j + 1}: {overlap[i][j]:+.3f}" for i in range(n) for j in range(i + 1, n)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--radler", action="store_true", help="build data/radler from the LDC1-1 file")
    ap.add_argument("--injections", type=int, metavar="N", help="build N injections in data/injections")
    ap.add_argument("--sources", type=int, metavar="N", help="build an N-source overlapping observation")
    ap.add_argument("--seed", type=int, default=INJECTION_SEED, help="injection population seed (default %(default)s)")
    ap.add_argument("--chunk", type=int, default=4, help="injections per jitted signal call (default %(default)s)")
    ap.add_argument("--spacing", type=float, default=0.5, help="hours between adjacent mergers (default %(default)s)")
    ap.add_argument("--indices", default=",".join(map(str, SOURCES_INDICES)),
                    help="injections used as sources 2..N (default %(default)s)")
    ap.add_argument("--noise-seed", type=int, default=SOURCES_NOISE_SEED,
                    help="noise seed of the multi-source observation (default %(default)s)")
    ap.add_argument("--out", type=Path, help="output folder of --sources (default from N and --spacing)")
    a = ap.parse_args(argv)
    if not (a.radler or a.injections or a.sources):
        ap.error("give at least one of --radler, --injections N, --sources N")
    if a.radler:
        make_radler()
    if a.injections:
        make_injections(a.injections, seed=a.seed, chunk=a.chunk)
    if a.sources:
        make_sources(a.sources, spacing=a.spacing, indices=[int(v) for v in a.indices.split(",") if v],
                     seed=a.seed, noise_seed=a.noise_seed, out=a.out)


if __name__ == "__main__":
    main()
