"""The physics: whitened LISA A/E data of MBHB sources in the fixed one-day Radler window, and its falcon nodes.

Waveform and response come from mbhb_ns (mbhb-ns: IMRPhenomD via rippleGW + the LISA response); this module
evaluates them in batched, jitted JAX calls and applies the observation preprocessing of the real Radler data:

    signal:  PhenomD + response on the synthesis FFT grid, smooth low-frequency turn-on, irfft -> TD at the fixed
             observation timestamps (signal_padding 1: direct one-day FFT; >= 2: longer buffer, central crop)
    window:  Tukey taper -> dt * rfft -> analysis band -> whitening sqrt(4 df / PSD) -> irfft, scaled so that pure
             noise has UNIT VARIANCE PER TD SAMPLE (the tokenizer and the likelihood rely on it)
    noise:   stationary LISA noise (PSD Cholesky computed once), per-key complex normal draws, same window chain

Every sample has shape (2, 8640): channels A and E, 10 s cadence, one day. The window chain is linear, so the noisy
data is clean signal + processed noise, and several sources simply add.

falcon graph nodes (the ``_target_`` of graph.s / graph.x in the configs):

    one source:     z --> s = CleanSignalLframe(z) --> x = AddNoise(s, z) --> tokens
    N sources:      z1..zN --> s = CleanSignalChainLframe(z1, .., zN) --> x = AddNoise(s, z1) --> tokens

The ``Lframe`` variants read columns 5-8 of z as LISA-frame coordinates (coordinates.py); ``CleanSignal`` /
``CleanSignalChain`` read SSB coordinates. ``AddNoise`` uses z only for the batch size: the noise distribution does
not depend on the parameters.

``simulate_dataset`` is the offline simulator of the refinement and of the Gibbs block flows: noisy data sets for
given parameters, projected onto an SVD basis of the clean signals.
"""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")      # torch actors share the GPU

import numpy as np

import coordinates as C

N_HALF = 8640                     # samples per channel (one day at 10 s)
_PIPELINES = {}                   # one ObservationPipeline per signal_padding, per process


# ---------------------------------------------------------------------------------------------- mbhb_ns stack
def import_stack():
    """Import mbhb_sbi's data grid (and with it mbhb_ns, JAX); returns (mbhb_sbi.data, to_whitened_td).
    The import order matters: see coordinates.import_mbhb_ns."""
    C.import_mbhb_ns()
    from mbhb_sbi import data as sbdata
    import jax
    jax.config.update("jax_compilation_cache_dir", None)
    return sbdata, to_whitened_td


_T_START = {}                     # window_t_start per (n_td, dt)


def window_t_start(grid) -> float:
    """Time [s] of the first sample of the fixed observation window: the start of mbhb_ns's standard one-day merger
    window (simulate_td of the reference injection), which is also the start of the Radler window."""
    key = (grid.n_td, grid.dt)
    if key not in _T_START:
        C.import_mbhb_ns()
        from mbhb_ns.params import injection_array
        from mbhb_ns.simulate import simulate_td
        w = simulate_td(np.asarray(injection_array()), key=None, duration=grid.n_td * grid.dt, dt=grid.dt,
                        fixed_shape=True)
        _T_START[key] = float(np.asarray(w["t_s"])[0])
    return _T_START[key]


def process_window(window: dict, grid) -> np.ndarray:
    """A TD window {A, E, t_s, dt[, N]} -> the whitened band vector (4 M,) = [Re A, Im A, Re E, Im E]: Tukey taper
    (alpha mbhb_sbi.data.TUKEY_ALPHA), dt * rfft, analysis band, origin at the absolute time 0 (phase ramp
    e^{-2 pi i f t_s[0]}), whitening sqrt(4 df / PSD)."""
    from scipy.signal.windows import tukey
    from mbhb_sbi.data import TUKEY_ALPHA

    win = tukey(window["N"] if "N" in window else len(window["A"]), TUKEY_ALPHA)
    d = window["dt"] * np.fft.rfft(win[:, None] * np.stack([window["A"], window["E"]], -1), axis=0)[grid.band_mask]
    d = d * np.exp(-2j * np.pi * np.asarray(grid.fs_band) * float(window["t_s"][0]))[:, None]
    d = d * grid.whiten
    return np.concatenate([d[:, 0].real, d[:, 0].imag, d[:, 1].real, d[:, 1].imag])


def to_whitened_td(x: np.ndarray, grid) -> np.ndarray:
    """Whitened band vector(s) (..., 4 M) (process_window) -> whitened TD data (..., 2, n) on the window's samples:
    undo the phase ramp of the window start (window_t_start), embed the band in the full rfft grid, irfft, scaled
    by n / (2 sqrt(M)) so that whitened noise has unit variance per TD sample."""
    x = np.asarray(x)
    M = len(grid.fs_band)
    assert x.shape[-1] == 4 * M
    lead = x.shape[:-1]
    xf = x.reshape(-1, 4 * M)
    d = np.stack([xf[:, 0 * M:1 * M] + 1j * xf[:, 1 * M:2 * M],
                  xf[:, 2 * M:3 * M] + 1j * xf[:, 3 * M:4 * M]], axis=1)
    d = d * np.exp(2j * np.pi * np.asarray(grid.fs_band) * window_t_start(grid))[None, None, :]
    n = grid.n_td
    full = np.zeros(lead + (2, n // 2 + 1), dtype=complex).reshape(-1, 2, n // 2 + 1)
    full[:, :, np.asarray(grid.band_mask)] = d
    y = np.fft.irfft(full, n=n, axis=-1) * (n / (2.0 * np.sqrt(M)))
    return y.reshape(lead + (2, n))


class ObservationPipeline:
    """Batched, jitted signal / noise simulation in the fixed observation window (see the module docstring).

    Methods take mbhb_ns parameter matrices theta (B, 11) (coordinates.z_to_theta11) and return (B, 2, n) float64:
    ``clean(theta)``, ``noise(key, theta)`` (theta for the batch size only), and the pieces ``clean_td``,
    ``noise_td`` (untapered physical A/E) and ``process_td`` (the window chain).
    """

    def __init__(self, signal_padding: int = 1):
        if (not isinstance(signal_padding, (int, np.integer)) or isinstance(signal_padding, (bool, np.bool_))
                or signal_padding < 1):
            raise ValueError("signal_padding must be an integer >= 1")
        sbdata, _ = import_stack()
        import jax
        import jax.numpy as jnp
        from mbhb_ns import noise as noise_mod
        from mbhb_ns import response as resp
        from mbhb_ns.constants import MSUN
        from mbhb_ns.utils import _FREQ_TIME_CONST

        self._jax, self._jnp = jax, jnp
        self.grid = grid = sbdata.make_grid()
        lisa = resp.build_lisa()
        n, dt = grid.n_td, grid.dt
        self.n, self.dt = n, dt
        self.model = "fixed_observation_window_v1"
        freqs = np.fft.rfftfreq(n, dt)
        self.band_idx = jnp.asarray(np.flatnonzero(np.asarray(grid.band_mask)))
        self.fs_band = jnp.asarray(np.asarray(grid.fs_band))
        self.whiten = jnp.asarray(np.asarray(grid.whiten))             # (M, 2)
        self.win = jnp.asarray(np.asarray(grid.win))
        self.M = len(np.asarray(grid.fs_band))
        # noise colouring: PSD Cholesky once (parameter independent)
        interior = freqs[1:-1] if n % 2 == 0 else freqs[1:]
        psd = noise_mod.noise_psd_matrix(jnp.asarray(interior))
        self._chol = jnp.linalg.cholesky(0.5 * (psd + jnp.conj(jnp.swapaxes(psd, -1, -2))))
        self._n_int = len(interior)
        # fixed observation window and the synthesis grid
        self.t_start = window_t_start(grid)
        self.signal_padding = int(signal_padding)
        self.n_synthesis = self.signal_padding * n
        self.crop_start = (self.n_synthesis - n) // 2
        self.synthesis_t_start = self.t_start - self.crop_start * dt
        self.time_seconds = self.t_start + np.arange(n) * dt
        fs = jnp.asarray(np.fft.rfftfreq(self.n_synthesis, dt)[1:])
        self.synthesis_frequencies = fs
        # numerical low-frequency support start (5% inset); t_c must be later than this
        self.content_start = self.synthesis_t_start + .05 * self.n_synthesis * dt
        origin = jnp.exp(2j * jnp.pi * fs * self.synthesis_t_start)

        def signal_td_one(theta):
            spectrum = resp.signal(theta, fs, lisa)[:, :2]
            tau = theta[5] - self.content_start
            f_lo = (_FREQ_TIME_CONST * (10.0 ** theta[0] * MSUN) ** (5.0 / 3.0) * tau) ** (-3.0 / 8.0)
            u = jnp.clip((fs / f_lo - 1.0) / .1, 0.0, 1.0)              # smooth synthesis turn-on (not the taper)
            turn_on = .5 - .5 * jnp.cos(jnp.pi * u)
            spectrum = spectrum * turn_on[:, None] * origin[:, None]
            spectrum = jnp.concatenate([jnp.zeros((1, 2), dtype=spectrum.dtype), spectrum], axis=0)
            td = jnp.fft.irfft(spectrum, n=self.n_synthesis, axis=0) / dt
            if self.signal_padding == 1:
                return td
            return td[self.crop_start:self.crop_start + n]

        def process_one(td):
            fd = dt * jnp.fft.rfft(self.win[:, None] * td, axis=0)
            band = fd[self.band_idx] * self.whiten
            full = jnp.zeros((n // 2 + 1, 2), dtype=band.dtype)
            full = full.at[self.band_idx].set(band)
            return (jnp.fft.irfft(full, n=n, axis=0) * (n / (2.0 * np.sqrt(self.M)))).T

        def noise_td_one(key):
            from mbhb_ns.noise import _complex_standard_normal
            z = _complex_standard_normal(key, (self._n_int, 3))
            co = jnp.einsum("fij,fj->fi", self._chol, z) * jnp.sqrt(n / (2.0 * dt))
            stop = n // 2 if n % 2 == 0 else n // 2 + 1
            spectrum = jnp.zeros((n // 2 + 1, 3), dtype=jnp.complex128)
            spectrum = spectrum.at[1:stop].set(co)
            return jnp.fft.irfft(spectrum, n=n, axis=0)[:, :2]

        self._signal_td_b = jax.jit(jax.vmap(signal_td_one))
        self._process_b = jax.jit(jax.vmap(process_one))
        self._noise_td_b = jax.jit(jax.vmap(noise_td_one))
        self._clean_b = jax.jit(jax.vmap(lambda th: process_one(signal_td_one(th))))
        self._noise_b = jax.jit(jax.vmap(lambda k: process_one(noise_td_one(k))))
        self._mc_const, self._msun, self._resp, self._lisa = _FREQ_TIME_CONST, MSUN, resp, lisa

    @property
    def exponent_scale(self) -> float:
        """Whittle normalisation of the whitened TD data: log L = -scale |x - h|^2 / 2 (+ const)."""
        return 2.0 * self.M / self.n

    def _checked(self, thetas):
        th = np.asarray(thetas, dtype=np.float64)
        if th.ndim != 2 or th.shape[1] != 11 or not np.isfinite(th).all():
            raise ValueError("thetas must be a finite (batch, 11) array")
        if np.any(th[:, 5] <= self.content_start):
            raise ValueError("t_c precedes the synthesis support start; increase signal_padding or narrow the prior")
        return self._jnp.asarray(th)

    def clean(self, thetas) -> np.ndarray:
        """Whitened clean signals (B, 2, n)."""
        return np.asarray(self._clean_b(self._checked(thetas)))

    def noise(self, key, thetas) -> np.ndarray:
        """Whitened noise (B, 2, n): one realisation per row from ``key`` (thetas give the batch size only)."""
        keys = self._jax.random.split(key, len(thetas))
        return np.asarray(self._noise_b(keys))

    def clean_td(self, thetas) -> np.ndarray:
        """Untapered physical A/E at the fixed timestamps (B, 2, n)."""
        return np.asarray(self._signal_td_b(self._checked(thetas))).transpose(0, 2, 1)

    def noise_td(self, key, thetas) -> np.ndarray:
        """Untapered physical A/E noise (B, 2, n)."""
        keys = self._jax.random.split(key, len(thetas))
        return np.asarray(self._noise_td_b(keys)).transpose(0, 2, 1)

    def process_td(self, arrays) -> np.ndarray:
        """The window chain on physical A/E arrays (B, 2, n)."""
        td = np.asarray(arrays)
        if td.ndim != 3 or td.shape[1:] != (2, self.n):
            raise ValueError(f"expected (batch, 2, {self.n}) time series")
        return np.asarray(self._process_b(self._jnp.asarray(td.transpose(0, 2, 1))))

    def reference_clean(self, thetas) -> np.ndarray:
        """Unbatched NumPy version of ``clean`` (synthesis, crop, window chain): a check of the jitted path."""
        fs = np.asarray(self.synthesis_frequencies)
        out = []
        for th in np.asarray(self._checked(thetas)):
            fd = np.asarray(self._resp.signal(self._jnp.asarray(th), self._jnp.asarray(fs), self._lisa))[:, :2]
            flo = (self._mc_const * (10. ** th[0] * self._msun) ** (5. / 3.) * (th[5] - self.content_start)) ** (-3. / 8.)
            turn_on = .5 - .5 * np.cos(np.pi * np.clip((fs / flo - 1.) / .1, 0., 1.))
            fd = fd * turn_on[:, None] * np.exp(2j * np.pi * fs * self.synthesis_t_start)[:, None]
            td = np.fft.irfft(np.concatenate([np.zeros((1, 2)), fd]), n=self.n_synthesis, axis=0) / self.dt
            td = td[self.crop_start:self.crop_start + self.n]
            fd = self.dt * np.fft.rfft(np.asarray(self.win)[:, None] * td, axis=0)
            full = np.zeros((self.n // 2 + 1, 2), complex)
            full[np.asarray(self.band_idx)] = fd[np.asarray(self.band_idx)] * np.asarray(self.whiten)
            out.append((np.fft.irfft(full, n=self.n, axis=0) * self.n / (2 * np.sqrt(self.M))).T)
        return np.asarray(out)


def pipeline(signal_padding: int = 1) -> ObservationPipeline:
    """The process-wide ObservationPipeline for ``signal_padding`` (built once: jit compilation is slow)."""
    key = int(signal_padding)
    if key not in _PIPELINES:
        _PIPELINES[key] = ObservationPipeline(signal_padding=key)
    return _PIPELINES[key]


def whiten_ldc_window(window: dict) -> np.ndarray:
    """An LDC TD window (data.load_merger_window) -> the whitened observation (2, n) float32, through the same
    preprocessing as every simulation (process_window + to_whitened_td)."""
    sbdata, to_td = import_stack()
    grid = sbdata.make_grid()
    y = to_td(process_window(window, grid), grid)
    return np.asarray(y).reshape(2, -1).astype(np.float32)


# ---------------------------------------------------------------------------------------------- falcon nodes
class _Node:
    """Shared set-up of the simulator nodes: the pipeline and fixed-shape batching."""

    def __init__(self, n_half: int = N_HALF, chunk: int = 256, signal_padding: int = 1):
        """chunk: rows per jitted call. Every call is padded to exactly ``chunk`` rows, so the kernels compile once
        (falcon asks for odd batch sizes when the buffer is nearly full)."""
        self._bp = pipeline(signal_padding)
        assert self._bp.n == n_half, (self._bp.n, n_half)
        self.n_half = n_half
        self._chunk = int(chunk)

    def _padded(self, fn, theta: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(theta), self._chunk):
            blk = theta[i:i + self._chunk]
            m = len(blk)
            if m < self._chunk:                             # pad with a valid row, discard its output
                blk = np.concatenate([blk, np.repeat(blk[-1:], self._chunk - m, axis=0)])
            out.append(np.asarray(fn(blk))[:m].astype(np.float32))
        return np.concatenate(out)


class CleanSignal(_Node):
    """Clean whitened signal s (rows, 2, 8640) of one source; z (rows, 11) in the SSB frame."""

    frame = "ssb"

    def ssb(self, z) -> np.ndarray:
        return np.atleast_2d(np.asarray(z, dtype=np.float64))

    def simulate_batch(self, batch_size: int, z) -> np.ndarray:
        return self._padded(self._bp.clean, C.z_to_theta11(self.ssb(z)))


class CleanSignalLframe(CleanSignal):
    """CleanSignal whose z columns 5-8 are LISA-frame coordinates."""

    frame = "lframe"

    def ssb(self, z) -> np.ndarray:
        return C.lframe_to_ssb_z(z)


class CleanSignalChain(CleanSignal):
    """Sum of the clean signals of N sources given as per-node blocks z1, z2, ... (coordinates.py); column 5 of every
    block is that source's absolute t_c.

    tc_range: the t_c prior range of every node (run.py reads it for the joint prior box); tc_param: "absolute" (the
    only parameterisation; config.py checks it comes with the priors.OrderedTc constraint)."""

    def __init__(self, tc_range=C.TC_RANGE, tc_param: str = "absolute", **kwargs):
        super().__init__(**kwargs)
        self.tc_range = tuple(float(v) for v in tc_range)
        if tc_param != "absolute":
            raise ValueError(f"tc_param must be 'absolute', got {tc_param!r}")
        self.tc_param = tc_param

    def simulate_batch(self, batch_size: int, *zs) -> np.ndarray:
        joint = C.blocks_to_joint(zs)
        n, rows = len(zs), len(joint)
        blocks = np.concatenate([self.ssb(b) for b in C.split_sources(joint)])      # one padded call, n * rows
        sig = self._padded(self._bp.clean, C.z_to_theta11(blocks))
        return sig.reshape((n, rows) + sig.shape[1:]).sum(axis=0)


class CleanSignalChainLframe(CleanSignalChain):
    """CleanSignalChain whose sky/time columns are LISA-frame coordinates, converted source by source."""

    frame = "lframe"

    def ssb(self, z) -> np.ndarray:
        return C.lframe_to_ssb_z(z)


class AddNoise(_Node):
    """Noisy whitened data x = s + n (rows, 2, 8640). z gives the batch size only.

    seed: base seed of the JAX noise stream (None: from the OS). A fixed seed needs ``num_actors: 1``: falcon gives
    every actor of a node the same arguments, so several actors would replay each other's noise."""

    def __init__(self, seed: int | None = 0, **kwargs):
        super().__init__(**kwargs)
        import jax
        self._jax = jax
        if seed is None:
            seed = int.from_bytes(os.urandom(4), "little")
        self._key = jax.random.PRNGKey(int(seed))

    def _next_key(self):
        self._key, k = self._jax.random.split(self._key)
        return k

    def simulate_batch(self, batch_size: int, s, z) -> np.ndarray:
        z = np.atleast_2d(np.asarray(z, dtype=np.float64))[:, :11]
        noise = self._padded(lambda th: self._bp.noise(self._next_key(), th), C.z_to_theta11(z))
        return np.asarray(s, dtype=np.float32) + noise


FRAME_TARGETS = {                                     # config targets per frame (config.py switches them)
    "single": {"lframe": "simulator.CleanSignalLframe", "ssb": "simulator.CleanSignal"},
    "multi": {"lframe": "simulator.CleanSignalChainLframe", "ssb": "simulator.CleanSignalChain"},
}


def target_frame(target: str) -> str:
    """'lframe' or 'ssb' for a clean-signal ``_target_`` of the configs."""
    for family in FRAME_TARGETS.values():
        for frame, t in family.items():
            if t == target:
                return frame
    raise ValueError(f"unknown clean-signal target {target!r}")


# ---------------------------------------------------------------------------------------------- offline data sets
def simulate_dataset(theta, frame, x_obs, *, seed, n_components, n_basis, batch, signal_padding=1, log=print):
    """Noisy data sets of ONE source per row, projected on an SVD basis: the training data of the offline flows.

    theta (m, 11) in ``frame``; the clean signal of every row plus independent noise (AddNoise, seed 1000 + seed).
    The basis is the uncentred SVD of the first ``n_basis`` clean signals (falcon DynamicSVD convention), computed
    from their Gram matrix. Returns (projected data cx (m, k), projected observation c_obs (k,), eigenvalues lam
    (k,), per-component noise std (k,), basis V (k, D), simulation seconds). Env REFINE_SIM_CHUNK (rows per jitted
    call, default 512) and REFINE_EIGH_CPU=1 (Gram eigendecomposition on the CPU) save GPU memory.
    """
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    chunk = int(os.environ.get("REFINE_SIM_CHUNK", 512))
    sim = (CleanSignalLframe if frame == "lframe" else CleanSignal)(chunk=chunk, signal_padding=signal_padding)
    noise = AddNoise(seed=1000 + seed, chunk=chunk, signal_padding=signal_padding)
    m = len(theta)
    Sb = np.concatenate([np.asarray(sim.simulate_batch(len(theta[j:j + batch]), theta[j:j + batch]), dtype=np.float32)
                         .reshape(len(theta[j:j + batch]), -1) for j in range(0, min(m, n_basis), batch)])
    Sb = torch.as_tensor(Sb, device=dev).double()
    if os.environ.get("REFINE_EIGH_CPU", "0") == "1":
        G = (Sb @ Sb.T).cpu()
        ev, U = torch.linalg.eigh(G)
        ev, U = ev.to(Sb.device), U.to(Sb.device)
    else:
        ev, U = torch.linalg.eigh(Sb @ Sb.T)
    ev, U = ev.flip(0)[:n_components].clamp_min(0), U.flip(1)[:, :n_components]
    V = ((U.T @ Sb) / ev.sqrt()[:, None]).float()
    lam = (ev / len(Sb)).cpu().numpy()
    del Sb, U, ev
    if dev == "cuda":
        torch.cuda.empty_cache()
    cx, res, t0 = np.empty((m, n_components), np.float32), [], time.time()
    for i in range(0, m, batch):
        th = theta[i:i + batch]
        s = np.asarray(sim.simulate_batch(len(th), th), dtype=np.float32)
        x = np.asarray(noise.simulate_batch(len(th), s, th), dtype=np.float32)
        S = torch.as_tensor(s.reshape(len(th), -1), device=dev)
        X = torch.as_tensor(x.reshape(len(th), -1), device=dev)
        cx[i:i + len(th)] = (X @ V.T).cpu().numpy()
        if i < 20000:
            res.append(((X - S) @ V.T).cpu().numpy())
        if (i // batch) % 50 == 0:
            log(f"  sims {i + len(th)}/{m} ({time.time() - t0:.0f} s)")
    c_obs = (torch.as_tensor(np.asarray(x_obs).reshape(1, -1), device=dev).float() @ V.T).cpu().numpy()[0]
    noise_std = np.concatenate(res)[:20000].std(0)
    return cx, c_obs, lam, noise_std, V.cpu().numpy(), time.time() - t0
