"""The Whittle likelihood of the whitened data, with phi0 and psi of every source marginalised on an angle grid.

Data model: x = sum_k h_k + n, with n white of variance 1 per time sample in the window chain of simulator.py, so

    log L = -sc |x - sum_k h_k|^2 / 2,      sc = 2M/n  (simulator.ObservationPipeline.exponent_scale)

Per source the whitened signal is bilinear in a = (cos 2 phi0, sin 2 phi0) and b = (cos 2 psi, sin 2 psi):
h(alpha) = sum_j g_j(alpha) W_j with 4 basis waveforms W_j at (phi0, psi) in {0, pi/4}^2 and g = (a_0 b_0, a_0 b_1,
a_1 b_0, a_1 b_1). On the uniform G x G grid over [0, pi)^2 the log-likelihood of one source is the rank-6 form
F(phi0) M F(psi)^T with F = [1, c, s, c^2, cs, s^2] of twice the angle, so a fine grid costs one GEMM per point:

    L_marg = mean over the grid of exp(log L)       (logsumexp - log G^2)

G = 5760 is converged at the Radler SNR (~390; the phi0/psi peak is narrower than coarser grids resolve).

N sources: with Grams G_ij = <W_i, W_j> the cross terms -sc g_i^T G_ij g_j couple the sources' angles. The LAST
source's angles are integrated exactly on the grid for any angles of the others; the outer sources' angles are
importance-sampled on the grid (k_outer joint draws from the product of their conditionals at the other sources'
angle modes). Unbiased for the grid marginal; ``rel_se`` per point reports its relative standard error.

The Gibbs sampler needs the single-source likelihood of residual data r = x - sum_{j != k} h_j row by row:
``basis``, ``logl_rows`` (without the -sc|r|^2/2 term, which is common to the candidates of one chain),
``sample_angles`` (an exact draw from the grid conditional of (phi0, psi)) and ``signal``.

Checks (tests/): ``direct`` (simulation at given angles) == ``quadratic`` (the basis decomposition), and the
IS estimator against ``brute_force`` (all 2 N angles enumerated on a coarse grid).
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch

import coordinates as C

UI, VI = (0, 0, 1, 1), (0, 1, 0, 1)          # basis j: (phi0, psi) = (UI[j], VI[j]) * pi/4  ->  g_j = a_UI b_VI
BASIS_PHI0 = [0.0, 0.0, np.pi / 4, np.pi / 4]
BASIS_PSI = [0.0, np.pi / 4, 0.0, np.pi / 4]


def _device(device):
    if device is None or (str(device).startswith("cuda") and not torch.cuda.is_available()):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class MarginalLogL:
    """phi0/psi-marginal log-likelihood of N sources at free SSB parameters (rows, 9 N).

    x_obs: the observation (2, 8640) (any shape with 2 x 8640 entries); signal_padding: as the run's simulator.
    """

    def __init__(self, x_obs, n_sources: int = 1, *, grid: int = 5760, k_outer: int = 32, device=None,
                 chunk: int = 128, seed: int = 0, signal_padding: int = 1):
        import simulator
        self.x = np.asarray(x_obs, dtype=np.float64).reshape(-1)
        self.node = simulator.CleanSignal(chunk=chunk, signal_padding=signal_padding, n_half=len(self.x) // 2)
        self.n = int(n_sources)
        self.scale = self.node._bp.exponent_scale
        self.xx = float(self.x @ self.x)
        self.k_outer, self.dev = int(k_outer), _device(device)
        self._set_grid(int(grid))
        self.gen = torch.Generator(device=self.dev).manual_seed(int(seed))

    def _set_grid(self, grid):
        self.grid = grid
        a = torch.arange(grid, dtype=torch.float64, device=self.dev) * (np.pi / grid)
        c, s = torch.cos(2 * a), torch.sin(2 * a)
        self.F = torch.stack([torch.ones_like(c), c, s, c * c, c * s, s * s], 1)          # (G, 6)
        self.ab = torch.stack([c, s], 1)                                                  # (G, 2)

    # ---------------------------------------------------------------- waveforms
    def waveforms(self, zf, n_sources=None) -> list:
        """(rows, 9 N) free SSB parameters -> N float64 basis arrays (rows, 4, D) (N = n_sources or this N)."""
        zf = np.atleast_2d(np.asarray(zf, float))
        m, n = len(zf), int(n_sources or self.n)
        rows = np.zeros((n * m, C.N_COLS))
        for k in range(n):
            rows[k * m:(k + 1) * m, C.FREE] = zf[:, 9 * k:9 * (k + 1)]
        zb = np.repeat(rows, 4, axis=0)
        zb[:, 4] = np.tile(BASIS_PHI0, n * m)
        zb[:, 8] = np.tile(BASIS_PSI, n * m)
        w = np.asarray(self.node.simulate_batch(len(zb), zb)).reshape(len(zb), -1)[:, :len(self.x)]
        w = w.reshape(n * m, 4, -1).astype(np.float64)
        return [w[k * m:(k + 1) * m] for k in range(n)]

    # ---------------------------------------------------------------- grid algebra (no |x|^2 term)
    def _M(self, XB, GR):
        """(r, 4) data terms, (4, 4) or (r, 4, 4) Gram -> (r, 6, 6) with l(phi0, psi) = F(phi0) M F(psi)^T."""
        sc = self.scale
        GR = GR.expand(len(XB), 4, 4) if GR.dim() == 3 else GR[None].expand(len(XB), 4, 4)
        M = torch.zeros(len(XB), 6, 6, dtype=torch.float64, device=self.dev)
        for k in range(4):
            M[:, 1 + UI[k], 1 + VI[k]] += sc * XB[:, k]
            for j in range(4):
                M[:, 3 + UI[k] + UI[j], 3 + VI[k] + VI[j]] += -0.5 * sc * GR[:, k, j]
        return M

    def _grid(self, M):
        """(r, 6, 6) -> (r, G, G) log-likelihood grid (rows: phi0 index, columns: psi index)."""
        return torch.matmul(torch.matmul(self.F[None], M), self.F.T)

    def _g(self, idx):
        """Flat grid indices (r,) -> g (r, 4) at (phi0, psi)."""
        a, b = self.ab[idx // self.grid], self.ab[idx % self.grid]
        return torch.stack([a[:, UI[k]] * b[:, VI[k]] for k in range(4)], 1)

    def _argmax_g(self, data, Gii):
        return self._g(torch.argmax(self._grid(self._M(data[None], Gii))[0].reshape(-1))[None])

    def _grams(self, Ws):
        xo = torch.as_tensor(self.x, device=self.dev)
        XB = [W @ xo for W in Ws]
        GG = [[Ws[i] @ Ws[j].transpose(1, 2) for j in range(self.n)] for i in range(self.n)]
        return XB, GG

    def _one(self, XB, GG, k_outer, inner_chunk=4):
        """log L_marg (without -sc|x|^2/2) of one point with N >= 2 sources -> (log L, rel_se, sd of log terms)."""
        n, sc, G2 = self.n, self.scale, self.grid * self.grid
        lg2, L = math.log(G2), n - 1
        # angle modes source by source (alpha_i* given alpha_1*..alpha_{i-1}*), one more full sweep for n > 2
        gs = [self._argmax_g(XB[0], GG[0][0])]
        for i in range(1, n):
            gs.append(self._argmax_g(XB[i] - sum(gs[j][0] @ GG[j][i] for j in range(i)), GG[i][i]))
        if n > 2:
            for i in range(n):
                gs[i] = self._argmax_g(XB[i] - sum(gs[j][0] @ GG[j][i] for j in range(n) if j != i), GG[i][i])
        # outer proposals: alpha_i | all other modes (i < L), k_outer draws each
        gd, pat, logz = [], [], 0.0
        for i in range(L):
            P = self._grid(self._M((XB[i] - sum(gs[j][0] @ GG[j][i] for j in range(n) if j != i))[None],
                                   GG[i][i]))[0].reshape(-1)
            lz = torch.logsumexp(P, 0)
            cdf = torch.cumsum(torch.exp(P - lz), 0)
            u = torch.rand(k_outer, generator=self.gen, device=self.dev, dtype=torch.float64) * cdf[-1]
            g = self._g(torch.clamp(torch.searchsorted(cdf, u), max=G2 - 1))
            gd.append(g)
            pat.append(-sc * (g @ sum(GG[i][j] @ gs[j][0] for j in range(n) if j != i)))
            logz = logz + lz
        # target minus proposal over the outer angles (cross terms exact), plus the exact inner marginal
        d = -sum(pat)
        for i in range(L):
            for j in range(i + 1, L):
                d = d - sc * ((gd[i] @ GG[i][j]) * gd[j]).sum(1)
        inner = []
        for s in range(0, k_outer, inner_chunk):
            data = XB[L][None] - sum(gd[i][s:s + inner_chunk] @ GG[i][L] for i in range(L))
            grid = self._grid(self._M(data, GG[L][L]))
            inner.append(torch.logsumexp(grid.reshape(len(grid), -1), 1) - lg2)
        d = d + torch.cat(inner)
        est = torch.logsumexp(d, 0) - math.log(k_outer)
        w = torch.exp(d - d.max())
        rel_se = float(w.std() / w.mean() / math.sqrt(k_outer)) if k_outer > 1 else float("nan")
        return float(logz - L * lg2 + est), rel_se, float(d.std())

    def __call__(self, zf, batch=None, k_outer=None, return_diag=False, sub=8):
        """log L_marg at (rows, 9 N) free SSB parameters; return_diag adds (rel_se, sd) per row (zero for N = 1)."""
        zf = np.atleast_2d(np.asarray(zf, float))
        out, rse, sdd = np.empty(len(zf)), np.zeros(len(zf)), np.zeros(len(zf))
        if self.n == 1:                                     # exact: every point in batched GEMMs
            batch = batch or 256
            xo = torch.as_tensor(self.x, device=self.dev)
            for i in range(0, len(zf), batch):
                W = torch.as_tensor(self.waveforms(zf[i:i + batch])[0], device=self.dev)
                M = self._M(W @ xo, W @ W.transpose(1, 2))
                M[:, 0, 0] = -0.5 * self.scale * self.xx
                for a in range(0, len(W), sub):
                    ll = self._grid(M[a:a + sub])
                    out[i + a:i + a + len(ll)] = (torch.logsumexp(ll.reshape(len(ll), -1), 1)
                                                  - math.log(self.grid ** 2)).cpu().numpy()
            return (out, rse, sdd) if return_diag else out
        batch, k = batch or 64, int(k_outer or self.k_outer)
        for i in range(0, len(zf), batch):
            Ws = [torch.as_tensor(w, device=self.dev) for w in self.waveforms(zf[i:i + batch])]
            XB, GG = self._grams(Ws)
            for j in range(len(Ws[0])):
                out[i + j], rse[i + j], sdd[i + j] = self._one([x[j] for x in XB], [[g[j] for g in row] for row in GG], k)
        out -= 0.5 * self.scale * self.xx
        return (out, rse, sdd) if return_diag else out

    # ---------------------------------------------------------------- one source on residual data (Gibbs)
    def basis(self, z9):
        """(rows, 9) free SSB parameters of ONE source -> basis waveforms (rows, 4, D) on the device."""
        return torch.as_tensor(self.waveforms(z9, 1)[0], device=self.dev)

    def _block_M(self, W, R):
        return self._M(torch.einsum("mkd,md->mk", W, R), W @ W.transpose(1, 2))

    def logl_rows(self, W, R, chunk=8):
        """Single-source log L_marg of residual rows R (m, D) for bases W (m, 4, D), without -sc|R|^2/2."""
        M = self._block_M(W, R)
        out = [torch.logsumexp(self._grid(M[i:i + chunk]).reshape(len(M[i:i + chunk]), -1), 1)
               for i in range(0, len(M), chunk)]
        return torch.cat(out) - math.log(self.grid ** 2)

    def sample_angles(self, W, R):
        """Exact draw of (phi0, psi) from the grid conditional given residual rows -> g (m, 4)."""
        M, idx = self._block_M(W, R), []
        for i in range(len(M)):
            grid = self._grid(M[i:i + 1])[0]
            ia = torch.multinomial(torch.softmax(torch.logsumexp(grid, 1), 0), 1, generator=self.gen)[0]
            ib = torch.multinomial(torch.softmax(grid[ia], 0), 1, generator=self.gen)[0]
            idx.append(ia * self.grid + ib)
        return self._g(torch.stack(idx))

    @staticmethod
    def signal(W, g):
        """Whitened signal sum_j g_j W_j per row: (m, 4, D), (m, 4) -> (m, D)."""
        return torch.einsum("mk,mkd->md", g, W)

    # ---------------------------------------------------------------- checks
    def direct(self, z_ssb):
        """-sc|x - sum_k s_k|^2/2 by direct simulation at full (rows, 11 N) SSB parameters (angles included)."""
        z_ssb = np.atleast_2d(z_ssb)
        m = len(z_ssb)
        rows = np.concatenate(C.split_sources(z_ssb))
        w = np.asarray(self.node.simulate_batch(len(rows), rows)).reshape(len(rows), -1).astype(np.float64)
        r = self.x[None] - sum(w[k * m:(k + 1) * m] for k in range(self.n))
        return -0.5 * self.scale * np.sum(r * r, 1)

    def quadratic(self, z_ssb):
        """The same from the basis decomposition (checks the bilinear form and the cross terms)."""
        out, xo, fc = [], torch.as_tensor(self.x, device=self.dev), C.free_cols(self.n)
        for z in np.atleast_2d(z_ssb):
            Ws = [torch.as_tensor(w, device=self.dev)[0] for w in self.waveforms(z[fc][None])]
            h = 0
            for k in range(self.n):
                phi, psi = z[11 * k + 4], z[11 * k + 8]
                a = torch.tensor([math.cos(2 * phi), math.sin(2 * phi)], dtype=torch.float64, device=self.dev)
                b = torch.tensor([math.cos(2 * psi), math.sin(2 * psi)], dtype=torch.float64, device=self.dev)
                h = h + torch.stack([a[UI[q]] * b[VI[q]] for q in range(4)]) @ Ws[k]
            out.append(float(-0.5 * self.scale * torch.sum((xo - h) ** 2)))
        return np.array(out)

    def brute_force(self, zf_one, grid, chunk=4096):
        """Exact grid marginal over all 2 N angles at ONE point on a coarse grid (same normalisation); returns
        (value, a copy of this likelihood on that grid)."""
        sub = MarginalLogL.__new__(MarginalLogL)
        sub.__dict__.update(self.__dict__)
        sub._set_grid(grid)
        n, sc, L = self.n, self.scale, self.n - 1
        Ws = [torch.as_tensor(w, device=self.dev) for w in self.waveforms(zf_one)]
        XB, GG = self._grams(Ws)
        XB = [x[0] for x in XB]
        GG = [[g[0] for g in row] for row in GG]
        if n == 1:
            ll = sub._grid(sub._M(XB[0][None], GG[0][0]))[0].reshape(-1)
            return float(torch.logsumexp(ll, 0) - math.log(grid * grid)) - 0.5 * sc * self.xx, sub
        g_all = sub._g(torch.arange(grid * grid, device=self.dev))
        A = [sub._grid(sub._M(XB[i][None], GG[i][i]))[0].reshape(-1) for i in range(L)]
        tot, combos = [], itertools.product(range(grid * grid), repeat=L)
        while True:
            blk = list(itertools.islice(combos, chunk))
            if not blk:
                break
            ix = torch.tensor(blk, device=self.dev)
            gsel = [g_all[ix[:, i]] for i in range(L)]
            val = sum(A[i][ix[:, i]] for i in range(L))
            for i in range(L):
                for j in range(i + 1, L):
                    val = val - sc * ((gsel[i] @ GG[i][j]) * gsel[j]).sum(1)
            data = XB[L][None] - sum(gsel[i] @ GG[i][L] for i in range(L))
            gg = sub._grid(sub._M(data, GG[L][L]))
            tot.append(val + torch.logsumexp(gg.reshape(len(gg), -1), 1))
        val = float(torch.logsumexp(torch.cat(tot), 0) - n * math.log(grid * grid)) - 0.5 * sc * self.xx
        return val, sub


def outside_box(zf, bounds) -> np.ndarray:
    """Rows of (rows, 9 N) free SSB parameters outside the (11 N, 2) prior box (relative tolerance 1e-6)."""
    B = np.asarray(bounds, float)
    B = B[C.free_cols(len(B) // C.N_COLS)]
    tol = 1e-6 * (B[:, 1] - B[:, 0])
    return ((zf < B[:, 0] - tol) | (zf > B[:, 1] + tol)).any(1)
