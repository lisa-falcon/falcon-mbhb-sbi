#!/usr/bin/env python
"""Paper figures from the posterior package posteriors_all_20261216 (or a later one with the same layout).

    python paper_figures.py [--data <package dir>] [--out <dir>] [--fig 2,4,5,6,7,8,9 | all | radler_mcmc]

    --data   the unpacked package; default: the folder of this script if it holds MANIFEST.json (the copy inside the
             package), otherwise required (the copy in falcon-mbhb-sbi/src)
    --out    output folder (default: the current folder)
    --fig    figures to draw, numbered as in the paper (default all; Figs 1 and 3, the pipeline schematics, are drawn by
             report/pipeline_figures_v2.py):
               2   tokenizer_chirplets.png              chirplet tokens of injection 094 on its spectrogram (needs fuge
                                                        and torch)
               4   pp_plot.png                          P-P plots of the 100 injections: SBI, NIS, NS
               5   radler_posterior_recon_sbi_nis_ns.png  Radler corner (NS reference) + waveform reconstruction
               6   overlap_overview.png                 2 and 3 overlapping sources: waveform reconstruction (SBI band
                                                        and median, NS median) + falcon simulations vs number of sources
               7   tokenizer_windowing.png              schematic of the tokenizer's multi-scale windowing (appendix; no
                                                        data)
               8   overlap_2src_4par_corner_nis.png     2 sources, four parameters per source: SBI, NS, Gibbs
               9   overlap_3src_4par_corner_nis.png     3 sources, the same
             not in the paper (drawn only when named):
               radler_mcmc  radler_posterior_recon_sbi_nis.png  Radler corner with the MCMC reference

Style: mystyle.mplstyle (next to this script) with the paper overrides below: LaTeX text in regular
weight, full frame 1.3 pt, ticks 1.0 pt, one colour per method (reference posterior magenta, SBI sky blue, NIS and
Gibbs orange). Every figure is drawn at the size it has in the paper, so the font sizes are the printed ones.
Needs numpy, scipy, matplotlib and a LaTeX installation (latex, dvipng); figure 2 also fuge and torch.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                # noqa: E402
from matplotlib.lines import Line2D                                            # noqa: E402
from matplotlib.patches import Patch                                           # noqa: E402
from matplotlib.colors import to_rgba                                           # noqa: E402
from matplotlib.ticker import FixedLocator, MaxNLocator, MultipleLocator       # noqa: E402
from scipy import stats                                                        # noqa: E402
from scipy.ndimage import gaussian_filter                                      # noqa: E402

HERE = Path(__file__).resolve().parent
YEAR, HOUR = 365.25 * 86400.0, 3600.0
TC_ABS = 24960000.0                                       # t_c_yrs = (coalescence time - TC_ABS) / YEAR
NAMES = ["log10_Mc", "eta", "log10_DL", "cos_iota", "t_c_yrs", "lambda", "sin_beta", "a1", "a2"]
FREE = [0, 1, 2, 3, 5, 6, 7, 9, 10]                       # the 9 sample columns among the 11 of z_true (per source)

# ------------------------------------------------------------------------------------------------------------ style
# palette (2026-12-16): reference posterior (NS / MCMC) terracotta, SBI steel blue, NIS / Gibbs sage green
C_REF, C_NIS, C_SBI, C_DATA = "#D6336C", "#E69F00", "#56B4E9", "0.72"   # magenta (reference), orange (NIS/Gibbs), sky blue (SBI)
AX_COLOR = "0.45"                                         # frames and tick marks (tick numbers and text stay black)
C_TRUTH = "0.55"                                          # true values (corner) and coalescence times (waveforms)
AX_LW, TICK_W, TICK_L = 1.3, 1.0, 3.5                     # frame width, major tick width and length
TICK_FS, TICK_FS_CORNER, TICK_FS_PP = 8.0, 7.0, 10.0      # tick numbers: waveforms, corner, P-P
LAB_FS, WF_FS, WF_LEG_FS = 10.0, 9.0, 7.5                 # corner labels/legend; waveform labels; waveform legend
PP_FS = 11.0                                              # P-P panel names, axis labels, legend
REF_LW, TRUTH_MS = 1.0, 3.2                               # black truth / zero / expected lines, truth dots
PREAMBLE = r"\usepackage{amsmath}"                       # regular weight (co-author: too much bold text)
LABELS = {"log10_Mc": r"$\log_{10}\mathcal{M}_c$", "eta": r"$\eta$", "log10_DL": r"$\log_{10}D_L$",
          "cos_iota": r"$\cos\iota$", "t_c_yrs": r"$\Delta t_c\,[\mathrm{s}]$", "lambda": r"$\lambda$",
          "sin_beta": r"$\sin\beta$", "a1": r"$a_1$", "a2": r"$a_2$"}
SHORT = {"log10_Mc": r"\log_{10}\mathcal{M}_{c,%d}", "eta": r"\eta_{%d}", "log10_DL": r"\log_{10}D_{L,%d}",
         "cos_iota": r"\cos\iota_{%d}", "t_c_yrs": r"\Delta t_{c,%d}\,[\mathrm{s}]", "lambda": r"\lambda_{%d}",
         "sin_beta": r"\sin\beta_{%d}", "a1": r"a_{1,%d}", "a2": r"a_{2,%d}"}
# lines only, all thin and slightly transparent, three well-separated hues of similar lightness (terracotta, steel blue,
# sage green), so that where the posteriors coincide the lines blend instead of piling up into a dark tone
STYLE = {"ref": dict(color=C_REF, ls="-", lw=0.85), "ns": dict(color=C_REF, ls="-", lw=0.85),
         "nis": dict(color=C_NIS, ls=(0, (3.2, 1.8)), lw=0.85),
         "gibbs": dict(color=C_NIS, ls=(0, (3.2, 1.8)), lw=0.85),
         "sbi": dict(color=C_SBI, ls="-", lw=0.9)}
ZORDER = {"ref": 1, "ns": 1, "sbi": 3, "nis": 4, "gibbs": 4}
def method_handle(key, label):
    """Legend entry of a corner method."""
    st = STYLE[key]
    return Line2D([], [], **dict(st, color=CORNER_DEEP.get(st["color"], st["color"])), label=label)
GIBBS = "Gibbs (i-SIR)"
# tokenizer scales k (Figs 2 and 7): viridis (a blue ramp was tried 12-22 and rejected by the user)
K_ALL = [32, 64, 128, 256, 512, 1024, 2048]
KCOL = {k: plt.get_cmap("viridis")(0.05 + 0.85 * i / (len(K_ALL) - 1)) for i, k in enumerate(K_ALL)}
PCT = r" 90\%"


def set_style():
    plt.style.use(str(HERE / "mystyle.mplstyle"))
    plt.rcParams.update({"_internal.classic_mode": False, "figure.facecolor": "w", "savefig.bbox": "standard",
                         "font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 6, "ytick.labelsize": 6,
                         "legend.fontsize": 9, "legend.numpoints": 1, "axes.linewidth": AX_LW,
                         "lines.linewidth": 0.8, "patch.linewidth": 0.8, "xtick.major.size": TICK_L,
                         "ytick.major.size": TICK_L, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
                         "xtick.major.width": TICK_W, "ytick.major.width": TICK_W, "xtick.minor.width": 0.4,
                         "ytick.minor.width": 0.4, "xtick.minor.visible": False, "ytick.minor.visible": False,
                         "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
                         "lines.dashed_pattern": (3.5, 2.0), "text.latex.preamble": PREAMBLE,
                         "axes.formatter.useoffset": False, "axes.autolimit_mode": "data", "axes.ymargin": 0.05,
                         "axes.edgecolor": AX_COLOR, "xtick.color": AX_COLOR, "ytick.color": AX_COLOR,
                         "xtick.labelcolor": "k", "ytick.labelcolor": "k"})


# ------------------------------------------------------------------------------------------------------------- data
class Package:
    """Reads the package layout (README.md of the package)."""

    def __init__(self, root):
        self.root = Path(root)
        if not (self.root / "radler").is_dir():
            raise SystemExit(f"{self.root}: not a posterior package (no radler/ folder)")

    @staticmethod
    def _npz(path):
        return np.load(path, allow_pickle=False)

    def _truth(self, d):
        t = json.loads((d / "truth.json").read_text())
        return np.asarray(t["z_true"], float)

    def _waveforms(self, d):
        w = self._npz(d / "waveforms.npz")
        return dict(t=np.asarray(w["time_seconds"], float), x=np.asarray(w["x_obs"], float),
                    h=np.asarray(w["signal_total"], float), noise=np.asarray(w["noise"], float))

    def single(self, folder):
        """Radler ('radler') or an injection ('injections/inj094')."""
        d = self.root / folder
        out = dict(sbi=self._npz(d / "sbi_samples.npz")["samples"].astype(float), truth11=self._truth(d))
        nis = self._npz(d / "nis_samples.npz")
        out["nis"], out["nis_w"] = nis["samples"].astype(float), np.asarray(nis["weights"], float)
        if (d / "reference_ns_samples.npz").is_file():
            ns = self._npz(d / "reference_ns_samples.npz")
            out["ns"], out["ns_w"] = ns["samples"].astype(float), np.asarray(ns["weights"], float)
        if (d / "reference_mcmc_samples.npz").is_file():
            out["mcmc"] = self._npz(d / "reference_mcmc_samples.npz")["samples"].astype(float)
        out["truth"] = out["truth11"][FREE]
        out["wf"] = self._waveforms(d)
        if (d / "waveform_posterior_bands.npz").is_file():
            out["bands"] = dict(self._npz(d / "waveform_posterior_bands.npz"))
        if (d / "ns_reconstruction.npz").is_file():
            out["ns_bands"] = np.asarray(self._npz(d / "ns_reconstruction.npz")["bands"], float)
        return out

    def injections(self):
        return sorted(p.name for p in (self.root / "injections").glob("inj[0-9][0-9][0-9]"))

    def multi(self, n):
        d = self.root / {2: "two_source_ovl", 3: "three_source_ovl"}[n]
        ns = self._npz(d / "reference_ns_samples.npz")
        return dict(n=n, sbi=self._npz(d / "sbi_samples.npz")["samples"].astype(float),
                    gibbs=self._npz(d / "gibbs_samples.npz")["samples"].astype(float),
                    ns=ns["samples"].astype(float), ns_w=np.asarray(ns["weights"], float),
                    truth11=self._truth(d), wf=self._waveforms(d),
                    bands=dict(self._npz(d / "waveform_posterior_bands.npz")),
                    ns_bands=np.asarray(self._npz(d / "ns_reconstruction.npz")["bands"], float),
                    gibbs_result=json.loads((d / "gibbs_result.json").read_text()),
                    costs=json.loads((d / "costs.json").read_text()))

    def costs(self):
        with open(self.root / "costs.csv") as f:
            return list(csv.DictReader(f))

    def ns_calls(self):
        """Likelihood calls of one NS run per event (mean over its seeds), from ns_calls_per_seed.csv of
        lisa-falcon/mbhb-posteriors: {event: (n_sources, calls)}."""
        runs = {}
        with open(self.root / "ns_calls_per_seed.csv") as f:
            for r in csv.DictReader(f):
                runs.setdefault(r["event"], (int(r["n_sources"]), []))[1].append(float(r["likelihood_calls"]))
        return {k: (n, float(np.mean(v))) for k, (n, v) in runs.items()}


# ---------------------------------------------------------------------------------------------------------- helpers
def levels(H, qs=(0.9545, 0.6827)):
    """Histogram heights enclosing the given masses (1 and 2 sigma = 68.3% / 95.4% contours)."""
    s = np.sort(H.ravel())[::-1]
    cs = np.cumsum(s) / max(s.sum(), 1e-300)
    lv = sorted({s[min(np.searchsorted(cs, q), len(s) - 1)] for q in qs})
    return lv if len(lv) == len(qs) and lv[0] < lv[-1] else None


def wquantile(x, w, q):
    i = np.argsort(x)
    c = np.cumsum(w[i]) / w.sum()
    return np.interp(q, c, x[i])


CORNER_LW_SCALE, CORNER_FRAME_LW = 0.8, 0.8                 # corner lines and frames thinner than elsewhere
# optional deeper versions of the method colours for the corner lines and legend (empty = the method colours;
# 12-18 trial: {C_REF: "#C2185B", C_NIS: "#E08000", C_SBI: "#1E88D8"} with CORNER_LW_SCALE 0.7, judged too dark)
CORNER_DEEP = {}


def thin(st, k):
    """Line style st with width times k; a dash pattern is stretched by 1/k so the dashes keep their length."""
    ls = st["ls"]
    st = dict(st, color=CORNER_DEEP.get(st["color"], st["color"]))
    if isinstance(ls, tuple):
        ls = (ls[0] / k, tuple(x / k for x in ls[1]))
    elif ls == "--":
        ls = (0, (3.7 / k, 1.6 / k))
    return dict(st, lw=st["lw"] * k, ls=ls)


def corner(fig, sets, truth, cols, labels, rect, ranges=None, tick_fs=TICK_FS_CORNER, lab_fs=LAB_FS, ref_lw=REF_LW,
           truth_ms=TRUTH_MS, lw_scale=CORNER_LW_SCALE, frame_lw=CORNER_FRAME_LW):
    """Lower-triangle corner of sets [(style key, z, weights | None)] at rect = (left, bottom, size per panel).
    ranges: per column (lo, hi), default the 0.5-99.5% range of all sets and the truth, padded by 5%."""
    left, bottom, size = rect
    bottom_row, left_col = [], []
    gap, D = 0.005, len(cols)
    if ranges is None:
        ranges = []
        for j in cols:
            v = [wquantile(z[:, j], np.ones(len(z)) if w is None else w, [0.005, 0.995]) for _, z, w in sets]
            v = np.concatenate(v + [truth[[j]]])
            pad = 0.05 * (v.max() - v.min()) or 1e-6
            ranges.append((v.min() - pad, v.max() + pad))
    lo, hi = [r[0] for r in ranges], [r[1] for r in ranges]
    # x ticks per column; from the second column on none in the left 15% of the panel, whose rotated label would
    # run into the column to the left
    xticks = []
    for c in range(D):
        a = lo[c] + (0.15 * (hi[c] - lo[c]) if c > 0 else 0.0)
        xticks.append([v for v in MaxNLocator(nbins=3, prune="both").tick_values(a, hi[c]) if a <= v <= hi[c]])
    for r in range(D):
        for c in range(r + 1):
            ax = fig.add_axes([left + c * size, bottom + (D - 1 - r) * size, size - gap, size - gap])
            jr, jc = cols[r], cols[c]
            for key, z, w in sets:
                ww = np.ones(len(z)) / len(z) if w is None else w / w.sum()
                st = thin(STYLE[key], lw_scale)
                zo = ZORDER[key]
                if r == c:
                    h, ed = np.histogram(z[:, jc], np.linspace(lo[c], hi[c], 41), weights=ww, density=True)
                    ax.step(0.5 * (ed[1:] + ed[:-1]), h, where="mid", zorder=zo, **st)
                else:
                    H, xe, ye = np.histogram2d(z[:, jc], z[:, jr], 40, ((lo[c], hi[c]), (lo[r], hi[r])), weights=ww)
                    H = gaussian_filter(H, 1.0).T
                    lv = levels(H)
                    if lv:
                        ax.contour(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]), H, lv, colors=st["color"],
                                   linestyles=[st["ls"]], linewidths=st["lw"], alpha=st.get("alpha"), zorder=zo)
            ax.axvline(truth[jc], color=C_TRUTH, ls=(0, (3, 2)), lw=0.7 * ref_lw, zorder=0)
            if r != c:
                ax.axhline(truth[jr], color=C_TRUTH, ls=(0, (3, 2)), lw=0.7 * ref_lw, zorder=0)
                ax.plot(truth[jc], truth[jr], "o", color="0.25", ms=truth_ms, mew=0, zorder=5)
                ax.set_ylim(lo[r], hi[r])
            else:
                ax.set_yticks([])
                ax.set_ylim(bottom=0)
            ax.set_xlim(lo[c], hi[c])
            for sp in ax.spines.values():
                sp.set_linewidth(frame_lw)
            ax.tick_params(labelsize=tick_fs, pad=1.5, width=frame_lw * TICK_W / AX_LW)
            ax.xaxis.set_major_locator(FixedLocator(xticks[c]))
            if r != c:
                yt = MaxNLocator(nbins=4, prune="both").tick_values(lo[r], hi[r])
                if r < D - 1:                              # none in the bottom 12%: would run into the row below
                    yt = [t for t in yt if t >= lo[r] + 0.12 * (hi[r] - lo[r])]
                ax.yaxis.set_major_locator(FixedLocator([t for t in yt if lo[r] <= t <= hi[r]]))
            if r < D - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(labels[c], fontsize=lab_fs)
                for tl in ax.get_xticklabels():
                    tl.set_rotation(45)
                    tl.set_ha("right")
                    tl.set_rotation_mode("anchor")
            if c > 0 or r == 0:
                if r != c or c > 0:
                    ax.set_yticklabels([])
            else:
                ax.set_ylabel(labels[r], fontsize=lab_fs)
                left_col.append(ax)
            if r == D - 1:
                bottom_row.append(ax)
    stagger_labels(fig, bottom_row, left_col, lab_fs)


def stagger_labels(fig, bottom_row, left_col, lab_fs, gap_pt=1.5):
    """Corner axis labels in one line just outside the outermost tick numbers, every second one moved one label
    height further out (x labels down, y labels left), so that neighbouring labels never run into each other."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    step = STAGGER * lab_fs * px

    def ext(axes, axis):
        return [t.get_window_extent(rend) for a in axes for t in getattr(a, f"get_{axis}ticklabels")() if t.get_text()]

    y0 = min(b.y0 for b in ext(bottom_row, "x")) - gap_pt * px
    for i, ax in enumerate(bottom_row):
        y = ax.transAxes.inverted().transform((0, y0 - (i % 2) * step))[1]
        ax.xaxis.set_label_coords(0.5, y)
        ax.xaxis.label.set_va("top")
    x0 = min(b.x0 for b in ext(left_col, "y")) - gap_pt * px
    for i, ax in enumerate(left_col):
        x = ax.transAxes.inverted().transform((x0 - (i % 2) * step, 0))[0]
        ax.yaxis.set_label_coords(x, 0.5)
        ax.yaxis.label.set_va("bottom")


STAGGER = 1.15                                            # offset of every second corner label, in label font sizes


def stagger_room(lab_fs, fig_in):
    """Figure fraction taken by the staggered second line of corner labels."""
    return STAGGER * lab_fs / (72.0 * fig_in)


def tsec(z, n=1):
    """t_c_yrs columns -> seconds."""
    z = np.array(z, float, copy=True)
    for k in range(n):
        z[..., 9 * k + 4] *= YEAR
    return z


# ------------------------------------------------------------------------------------------------- figure 2: tokens
def fig_tokens(pkg, out, inj="inj094", name="tokenizer_chirplets.png"):
    """Spectrogram of the noisy whitened data x of one injection with its top-192 chirplet tokens, coloured by the
    scale k; production tokenizer settings (n_channels=2, k=32..2048, n_peaks=1, n_dlnf=10, dlnf_max=0.4)."""
    import torch
    from fuge.spectral import DyadicMultiChannelChirpTokenizer
    from scipy.signal import hilbert
    dt, n_tok = 10.0, 192
    H = dt / 3600.0
    tok_kw = dict(n_channels=2, k_min=32, k_max=2048, n_peaks=1, n_dlnf=10, dlnf_max=0.4, f_min=1e-3, f_max=0.3)
    w = Package._npz(pkg.root / "injections" / inj / "waveforms.npz")
    s, x = w["signal_total"].astype(np.float32), w["x_obs"].astype(np.float32)
    t_peak = np.abs(s).sum(0).argmax() * H
    top = DyadicMultiChannelChirpTokenizer(**tok_kw)(torch.tensor(x)[None]).data[0].double()[:n_tok]
    k_top = (2 * (top[:, 2] - top[:, 1])).round().long().numpy()

    def spectrogram(y, k=512, hop=16, pad=8):
        win = 0.5 * (1 - np.cos(2 * np.pi * np.arange(k) / k))
        idx = np.arange(0, y.shape[1] - k + 1, hop)
        P = 0
        for c in range(y.shape[0]):
            P = P + np.abs(np.fft.rfft(np.stack([y[c, i:i + k] * win for i in idx]), pad * k, axis=1)) ** 2
        return (idx + k / 2) * H, np.fft.rfftfreq(pad * k, dt), P.T

    tt, ff, P = spectrogram(np.pad(x, ((0, 0), (256, 256))))       # padded so that the background spans the axis
    tt = tt - 256 * H
    lP = np.log10(P[1:] + P.max() * 1e-8)
    f_edge = 0.0136                                                 # upper edge of the whitening band
    lP[ff[1:] > f_edge] = np.nan
    fig = plt.figure(figsize=(3.5, 2.9))
    ax = fig.add_subplot(111)
    ax.pcolormesh(tt, ff[1:], lP, cmap="Greys", shading="auto", vmin=np.nanmax(lP) - 4.0, vmax=np.nanmax(lP) + 1.5,
                  rasterized=True)
    ph = np.unwrap(np.angle(hilbert(s[0].astype(float))))
    f_inst = np.convolve(np.gradient(ph), np.ones(31) / 31, "same") / (2 * np.pi * dt)
    nn = np.arange(s.shape[1])
    m = (nn > 600) & (nn < t_peak / H)
    ax.plot(nn[m] * H, f_inst[m], color="crimson", lw=0.8, ls="--", zorder=4)
    lo, hi = np.log(top[:, 0].min().item()), np.log(top[:, 0].max().item())
    for i in range(n_tok):
        ts, te, fs, fe = top[i, 1:5].numpy()
        if fs <= 0 or fe <= 0:
            continue
        lw = 0.4 + 1.4 * np.clip((np.log(top[i, 0].item()) - lo) / (hi - lo), 0, 1)
        ax.plot([ts * H, te * H], [fs / dt, fe / dt], color=KCOL[k_top[i]], lw=lw, solid_capstyle="butt", zorder=3)
    ax.axhline(f_edge, color="0.5", lw=0.6, ls=":")
    ax.axvline(t_peak, color="k", lw=0.7, ls="-.", zorder=1)
    ax.set(yscale="log", ylim=(2e-4, 2.5e-2), xlim=(0.0, t_peak + 0.6))
    ax.set_xlabel("time [h]", fontsize=WF_FS)
    ax.set_ylabel("frequency [Hz]", fontsize=WF_FS)
    ax.tick_params(which="both", top=False, right=False, direction="out", labelsize=TICK_FS)
    ax.tick_params(which="minor", width=0.6, length=2.0)
    hk = [Line2D([], [], color=KCOL[k], lw=2.0, label=f"$k={k}$") for k in K_ALL]
    hx = [Line2D([], [], color="crimson", lw=0.9, ls="--", label="inst. frequency"),
          Line2D([], [], color="k", lw=0.8, ls="-.", label="merger")]
    ax.legend(handles=hk + hx, ncol=3, fontsize=6.0, loc="lower right", frameon=True, framealpha=0.9,
              handlelength=1.3, columnspacing=0.7, labelspacing=0.25, borderpad=0.35, handletextpad=0.5)
    fig.tight_layout(pad=0.2)
    fig.savefig(out / name, dpi=300)
    plt.close(fig)
    return out / name


# ------------------------------------------------------------------------------------- figure 7: tokenizer windowing
def fig_windowing(pkg, out, name="tokenizer_windowing.png"):
    """Schematic of the multi-scale windowing of the chirp tokenizer (appendix): half-overlapping Hann windows, token =
    central half of a window, token boundaries nesting across k (k = 32 ... 256 drawn). No data. Drawn at 14 in and
    printed at the text width (~7 in), hence the font sizes x FS; regular weight, full frame, k colours as in Fig. 2 (viridis)."""
    from matplotlib.patches import Rectangle
    DT = 10.0                                      # s per sample
    FS = 1.35                                      # font scale (figure printed at about half size)
    WIN_C, WIN_EC = "#e1eef7", "#3a77a0"
    HOP_C, NEST_C = "#c96a1b", "crimson"

    def hann(n01):
        return 0.5 * (1 - np.cos(2 * np.pi * n01))

    rc = {"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9, "axes.titlesize": 10.5,
          "axes.titleweight": "normal", "axes.edgecolor": AX_COLOR, "axes.linewidth": 2.0, "xtick.color": AX_COLOR,
          "xtick.labelcolor": "k", "xtick.major.width": 1.6, "xtick.major.size": 6.0}
    with plt.style.context("default"), plt.rc_context(rc):
        fig = plt.figure(figsize=(14, 8.9))
        ax = fig.add_subplot(111)
        KS = [32, 64, 128, 256]
        XMAX = 3300.0
        ROW = 4.4                                      # height of one scale block
        LANE_HI, LANE_H = 0.72, 0.55                   # upper lane offset and box height
        sec = lambda n: n * DT
        n_tot = ROW * len(KS)
        for bnd in np.arange(160, XMAX, 160):          # every token boundary of every scale is a multiple of 160 s
            ax.plot([bnd, bnd], [-0.2, n_tot - 0.9], color="0.9", lw=0.6, zorder=0)
        u = np.linspace(0, 1, 600)
        chirp = (0.75 + 0.25 * u) * np.sin(2 * np.pi * (4.0 * u + 2.0 * u ** 2))   # 4 -> 8 cycles per window, schematic
        for r, k in enumerate(KS):
            y0 = ROW * (len(KS) - 1 - r)
            for w in range(80):
                a = sec(k // 4 + w * k // 2)
                if a >= XMAX:
                    break
                b = a + k * DT
                ts, te = sec((w + 1) * k // 2), sec((w + 2) * k // 2)
                yl = y0 + (LANE_HI if w % 2 == 0 else 0.0)  # two lanes: neighbouring windows overlap by half
                ax.add_patch(Rectangle((a, yl), b - a, LANE_H, fc=WIN_C, ec=KCOL[k] if w == 0 else WIN_EC,
                                       lw=1.8 if w == 0 else 0.9, zorder=2 if w else 3.5))
                ax.add_patch(Rectangle((ts, yl), te - ts, LANE_H, fc=KCOL[k], ec="w", lw=0.6, zorder=3 if w else 3.6))
                if w == 0 and k >= 64:
                    ax.text((ts + te) / 2, yl + LANE_H / 2, f"token 1: [{ts:.0f}, {te:.0f}] s" if k >= 128 else
                            f"[{ts:.0f}, {te:.0f}] s", color="w", fontsize=7.5 * FS, ha="center", va="center", zorder=4)
            # the first window of this scale: data segment, Hann taper, tapered segment, token span
            a, b = sec(k // 4), sec(k // 4 + k)
            ts, te = sec(k // 2), sec(k)
            yc, A = y0 + 2.6, 0.6
            x = a + (b - a) * u
            ax.add_patch(Rectangle((ts, y0 + LANE_HI + LANE_H), te - ts, yc + A + 0.12 - (y0 + LANE_HI + LANE_H),
                                   fc=KCOL[k], alpha=0.13, lw=0, zorder=1))
            ax.plot(x, yc + A * chirp, color="0.6", lw=0.7, zorder=4)
            ax.plot(x, yc + A * hann(u), color=KCOL[k], lw=0.9, ls="--", zorder=4)
            ax.plot(x, yc - A * hann(u), color=KCOL[k], lw=0.9, ls="--", zorder=4)
            ax.plot(x, yc + A * chirp * hann(u), color=KCOL[k], lw=1.2, zorder=5)
            ya = yc + A + 0.48                         # above the "token span" label
            if k == 32:                                # FFT window only here; the other rows give the window length on the left
                ax.annotate("", (a, ya), (b, ya), arrowprops=dict(arrowstyle="<->", color="0.1", lw=0.9, shrinkA=0,
                                                                  shrinkB=0))
                ax.text((a + b) / 2, ya + 0.08, f"FFT window ({k * DT:.0f} s)", ha="center", va="bottom",
                        fontsize=7.5 * FS, color="k", zorder=6, bbox=dict(fc="w", ec="none", pad=0.4, alpha=0.9))
            ax.text((ts + te) / 2, yc + A + 0.06, "token" if k == 32 else "token span", ha="center", va="bottom",
                    fontsize=7 * FS, color=KCOL[k], zorder=6)
            ax.text(-25, y0 + 1.25, f"k = {k}", ha="right", va="center", fontsize=10 * FS, color=KCOL[k])
            ax.text(-25, y0 + 0.75, f"window {k * DT:.0f} s\nhop {k // 2 * DT:.0f} s", ha="right", va="top",
                    fontsize=7.5 * FS, color="k")
        # --- k = 32: overlap, offset
        y0 = ROW * (len(KS) - 1)
        ax.add_patch(Rectangle((240, y0 - 0.08), 160, LANE_HI + LANE_H + 0.16, fc="none", ec=HOP_C, lw=1.8, zorder=7))
        ax.annotate("windows 1 and 2 overlap by half", (400, y0 + LANE_HI + LANE_H + 0.08), xytext=(560, y0 + 1.75),
                    fontsize=7.5 * FS, color=HOP_C, va="center", zorder=6,
                    bbox=dict(fc="w", ec="none", pad=0.4, alpha=0.9), arrowprops=dict(arrowstyle="->", color=HOP_C, lw=0.8))
        ax.add_patch(Rectangle((0, y0), 80, LANE_HI + LANE_H, fc="none", ec="0.55", hatch="////", lw=0))
        ax.text(40, y0 - 0.1, "offset\nk/4", ha="center", va="top", fontsize=7 * FS, color="k")
        # key for the window drawing (top right, above the k = 32 lanes)
        ax.legend(handles=[Line2D([], [], color="0.6", lw=0.9, label="data in the window (illustrative chirp)"),
                           Line2D([], [], color="0.3", lw=0.9, ls="--", label="Hann taper"),
                           Line2D([], [], color="0.3", lw=1.2, label="tapered data (time domain; input to de-chirp + FFT)"),
                           matplotlib.patches.Patch(fc="0.5", alpha=0.25, label="token span: central half")],
                  loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=8 * FS, frameon=True, framealpha=1.0,
                  edgecolor="none", handlelength=2.4)
        # hop arrow on k = 64
        y64 = ROW * (len(KS) - 2)
        ax.annotate("", (sec(64 // 4), y64 + 1.5), (sec(64 // 4 + 32), y64 + 1.5),
                    arrowprops=dict(arrowstyle="<->", color=HOP_C, lw=1.3))
        ax.text(sec(64 // 4 + 16), y64 + 1.58, "hop = k/2", ha="center", va="bottom", fontsize=7.5 * FS, color=HOP_C,
                zorder=6, bbox=dict(fc="w", ec="none", pad=0.2, alpha=0.9))
        # nesting lines: first token of scale k is [k/2, k]·Δt
        for xv in (320, 640, 1280, 2560):
            ax.plot([xv, xv], [-0.2, n_tot - 0.9], color=NEST_C, lw=0.9, ls="--", zorder=1.5, alpha=0.8)
        ax.text(XMAX * 0.5, -0.75, r"$\vdots$   k = 512, 1024, 2048 follow the same rule (7 scales, k = 32 … 2048)",
                ha="center", va="top", fontsize=9 * FS, color="k")
        ax.set(xlim=(0, XMAX), ylim=(-1.4, n_tot + 0.1), yticks=[])
        ax.set_xticks([0, 80, 160, 320, 640, 960, 1280, 1600, 1920, 2240, 2560, 2880, 3200],
                      ["0", "", "160", "320", "640", "960", "1280", "1600", "1920", "2240", "2560", "2880", "3200"])
        ax.tick_params(axis="x", labelsize=8 * FS)     # 80 = offset, labelled in the plot
        ax.set_xlabel("time from segment start [s]   (Δt = 10 s per sample)", fontsize=9 * FS)
        ax.set_title("Dyadic chirp tokenizer: multi-scale windowing and token spans", loc="center", fontsize=13 * FS,
                     pad=26)
        fig.savefig(out / name, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return out / name


# -------------------------------------------------------------------------------------------------- figure 4: P-P
PP_BAND_GREYS = ("0.91", "0.83", "0.75")                    # 3, 2, 1 sigma bands of the P-P plot


def fig_pp(pkg, out, name="pp_plot.png"):
    """P-P plots of the injections: posterior percentile of the true value (SBI equal weights, NIS and NS weighted),
    on grey bands of the binomial scatter expected for N calibrated injections (1, 2, 3 sigma = 68 / 95 / 99.7%)."""
    evs = []
    for inj in pkg.injections():
        e = pkg.single(f"injections/{inj}")
        if "ns" not in e:
            raise SystemExit(f"{inj}: no reference_ns_samples.npz")
        ev = {}
        for m, z, w in (("sbi", e["sbi"], None), ("nis", e["nis"], e["nis_w"]), ("ns", e["ns"], e["ns_w"])):
            w = np.full(len(z), 1.0 / len(z)) if w is None else w / w.sum()
            ev[m] = {nm: float(np.sum(w * (z[:, j] < e["truth"][j]))) for j, nm in enumerate(NAMES)}
        evs.append(ev)
    col = {"sbi": C_SBI, "nis": C_NIS, "ns": C_REF}
    xg = np.linspace(0, 1, 401)
    fig, axes = plt.subplots(3, 3, figsize=(7.0, 7.0), sharex=True, sharey=True)
    for ax, nm in zip(axes.flat, NAMES):
        n = len(evs)
        sd = np.sqrt(xg * (1 - xg) / n)                      # binomial scatter of the fraction (normal approx.)
        for k, g in zip((3, 2, 1), PP_BAND_GREYS):          # widest first, darker inside
            lo, hi = np.clip(xg - k * sd, 0, 1), np.clip(xg + k * sd, 0, 1)
            ax.fill_between(xg, lo, hi, color=g, lw=0, zorder=0)
        ax.plot([0, 1], [0, 1], color="0.35", ls=(0, (3, 2)), lw=0.7, zorder=1)
        for m in ("sbi", "nis", "ns"):
            pit = np.sort([ev[m][nm] for ev in evs])
            n = len(pit)
            ax.step([0, *pit, 1], [0, *(np.arange(1, n + 1) / n), 1], where="post", color=col[m], lw=1.0, zorder=2)
        ax.text(0.05, 0.93, LABELS[nm].replace(r"\,[\mathrm{s}]", ""), transform=ax.transAxes, ha="left", va="top",
                fontsize=PP_FS)
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.tick_params(labelsize=TICK_FS_PP)
    fig.supxlabel("posterior percentile of the injected value", fontsize=PP_FS, y=0.022)
    fig.supylabel("cumulative fraction of injections", fontsize=PP_FS, x=0.04)
    fig.legend(handles=[Line2D([], [], color=col[m], lw=1.2, label=lab)
                        for m, lab in (("sbi", "SBI"), ("nis", "NIS"), ("ns", "NS"))]
               + [Patch(color=g, label=lab) for g, lab in zip(PP_BAND_GREYS[::-1], (r"$1\sigma$", r"$2\sigma$", r"$3\sigma$"))],
               loc="upper center", ncol=6, frameon=False, fontsize=PP_FS, bbox_to_anchor=(0.5, 0.995),
               handlelength=1.6, columnspacing=1.2)
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.075, top=0.95, wspace=0.12, hspace=0.12)
    fig.savefig(out / name, dpi=300)
    plt.close(fig)
    print(f"P-P: {len(evs)} injections")
    return out / name


# ----------------------------------------------------------------------- figure 5 (and radler_mcmc): Radler
RADLER_ORDER = [2, 3, 0, 1, 4, 5, 6, 7, 8]                 # D_L, cos i, Mc, eta, t_c, lambda, sin b, a1, a2


def fig_radler(pkg, out, ref, name, nis_label):
    """9-D corner of the reference (ref = 'ns' or 'mcmc'), NIS and SBI posteriors (1/2 sigma = 68/95% contours) with the posterior
    waveform reconstruction in the upper right (NS band only with the NS reference)."""
    e = pkg.single("radler")
    sets = [("ref", tsec(e[ref]), e.get("ns_w") if ref == "ns" else None), ("nis", tsec(e["nis"]), e["nis_w"]),
            ("sbi", tsec(e["sbi"]), None)]
    truth = tsec(e["truth"][None])[0]
    D = len(RADLER_ORDER)
    ranges = []
    for j in RADLER_ORDER:                     # unweighted 0.5-99.5% of every set, as in the first paper version
        v = np.concatenate([np.percentile(z[:, j], [0.5, 99.5]) for _, z, _ in sets] + [truth[[j]]])
        pad = 0.05 * (v.max() - v.min())
        ranges.append((v.min() - pad, v.max() + pad))
    fig = plt.figure(figsize=(7.0, 7.0))
    left, bottom = 0.097 + stagger_room(LAB_FS, 7.0), 0.088 + stagger_room(LAB_FS, 7.0)
    size = (0.99 - left) / D
    corner(fig, sets, truth, RADLER_ORDER, [LABELS[NAMES[j]] for j in RADLER_ORDER], (left, bottom, size), ranges)
    fig.legend(handles=[method_handle("ref", "NS" if ref == "ns" else "MCMC"), method_handle("nis", nis_label),
                        method_handle("sbi", "SBI")],
               loc="upper left", bbox_to_anchor=(left + 6.15 * size, bottom + (D - 4.35) * size), frameon=False,
               fontsize=LAB_FS, handlelength=2.2)
    w = e["nis_w"]
    ess = w.sum() ** 2 / (w ** 2).sum() / len(w) * 100                    # Kish ESS of the importance weights
    fig.text(left + 6.15 * size + 0.008, bottom + (D - 5.5) * size, nis_label + r" ESS $= %.2f\%%$" % ess,
             fontsize=LAB_FS, ha="left", va="top")
    t_h = (e["wf"]["t"] - TC_ABS - e["truth"][4] * YEAR) / HOUR
    windows = (((-40 / 60, 15 / 60), 60.0, r"$t-t_c\,[\mathrm{min}]$", r"$t_c - 40$ to $t_c + 15\,\mathrm{min}$"),)
    med, bands = sbi_band(e["bands"])
    wave_panels(fig, e["wf"], med, bands, t_h, windows, [0.0], left + 4.75 * size, 0.99,
                bottom + D * size - 0.005, 0.142, WF_FS, TICK_FS, WF_LEG_FS, None, ylab_x=-0.14,
                ns_q=e.get("ns_bands") if ref == "ns" else None,
                nis_q=np.asarray(e["bands"]["nis_h_q"], float), nis_label=nis_label,
                leg_xmin=left + 4.05 * size)
    fig.savefig(out / name, dpi=300)
    plt.close(fig)
    return out / name


C_BAND = "0.88"                                           # light grey range of the SBI posterior waveforms
# waveform lines: SBI median steel blue, NS median terracotta dashes on it, the injected signal a dark dotted hairline
WF_DATA = dict(color="0.82", lw=0.3, zorder=1)
WF_SBI = dict(color=C_SBI, lw=1.1, zorder=3)
WF_NS = dict(color=C_REF, lw=0.7, ls=(0, (2.5, 2.5)), zorder=4)
WF_NIS = dict(color=C_NIS, lw=0.7, ls=(2.5, (2.5, 2.5)), zorder=4)   # dashes fall in the gaps of the NS dashes
WF_INJ = dict(color="0.4", lw=0.6, zorder=2.5)   # under the medians: shows only where they disagree


SIG_GREYS = ("0.91", "0.83", "0.75")                       # 3, 2, 1 sigma (as the P-P bands)
SIG_LABELS = (r"SBI $3\sigma$", r"SBI $2\sigma$", r"SBI $1\sigma$")


def sbi_band(bands):
    """SBI posterior waveforms: (median (2, T), [(lo, hi, grey, label)] widest first). Pointwise 3/2/1 sigma
    percentiles of all reconstructed draws ('sbi_h_sig', 7 x (2, T)) if present, else the 5-95% quantiles."""
    q = np.asarray(bands["sbi_h_q"], float)
    if "sbi_h_sig" in bands:
        g = np.asarray(bands["sbi_h_sig"], float)
        return g[3], [(g[k], g[6 - k], SIG_GREYS[k], SIG_LABELS[k]) for k in range(3)]
    return q[1], [(q[0], q[2], C_BAND, "SBI" + PCT)]


def wave_legend_order(h, l, ncol=None):
    """Legend of the waveform panels: the lines (data, medians, injected) in rows of ncol (default: one row), then a
    row with the sigma bands (1, 2, 3). Matplotlib fills legend columns first, so the rows are interleaved (blanks pad
    short rows)."""
    lines = [(a, b) for a, b in zip(h, l) if "sigma" not in b and "\\%" not in b]
    bands = [(a, b) for a, b in zip(h, l) if (a, b) not in lines][::-1]
    ncol = ncol or len(lines)
    rows = [lines[k:k + ncol] for k in range(0, len(lines), ncol)] + [bands]
    blank = (Line2D([], [], alpha=0), " ")
    rows = [r + [blank] * (ncol - len(r)) for r in rows]
    hl = [rows[r][c] for c in range(ncol) for r in range(len(rows))]
    return [a for a, _ in hl], [b for _, b in hl], ncol


def band(ax, t, bands, sel):
    """Nested grey bands of the SBI posterior waveforms (widest first, darker inside)."""
    for lo, hi, grey, label in bands:
        ax.fill_between(t, lo[sel], hi[sel], color=grey, lw=0, label=label, zorder=2)


def wave_panels(fig, wf, med, bands, t_h, windows, tcs, x0, x1, y_top, ph, fs, tick_fs, leg_fs, xlabel, ylab_x=-0.40,
                leg_ncol=2, ns_q=None, nis_q=None, nis_label="NIS median", leg_xmin=None):
    """Upper-right panels of the posterior figures: per channel (rows A, E) and window (columns) the whitened data,
    the 1/2/3 sigma bands of the SBI posterior waveforms (grey, see sbi_band), their median, the NS median (ns_q given)
    and the injected signal.
    windows: [((t0, t1) in t_h units, factor to the plotted unit, axis label, title)]. Returns the legend's lower edge."""
    hs, vs = 0.06, 0.012
    pw = (x1 - x0 - hs * (len(windows) - 1)) / len(windows)
    wave_axes = []
    for c, ch in enumerate(("A", "E")):
        ytop_c = y_top - c * (ph + vs)
        for m, (rng, u, xlab, title) in enumerate(windows):
            sel = (t_h >= rng[0]) & (t_h <= rng[1])
            tt = t_h[sel] * u
            ax = fig.add_axes([x0 + m * (pw + hs), ytop_c - ph, pw, ph])
            wave_axes.append(ax)
            ax.plot(tt, wf["x"][c][sel], label="data", **WF_DATA)
            band(ax, tt, [(lo[c], hi[c], g, lab) for lo, hi, g, lab in bands], sel)
            ax.plot(tt, med[c][sel], label="SBI", **WF_SBI)
            if ns_q is not None:
                ax.plot(tt, ns_q[1, c][sel], label="NS", **WF_NS)
            if nis_q is not None:
                ax.plot(tt, nis_q[1, c][sel], label=nis_label, **WF_NIS)
            ax.plot(tt, wf["h"][c][sel], label="injected", **WF_INJ)
            for tc in tcs:
                ax.axvline(tc * u, color=C_TRUTH, ls=(0, (3, 2)), lw=0.7, zorder=0)
            ax.set_xlim(rng[0] * u, rng[1] * u)
            ax.tick_params(labelsize=tick_fs, pad=1.5)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True, prune="both"))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4 if len(windows) > 1 else 6, steps=[1, 2, 2.5, 5, 10]))
            if m == 0:
                ax.set_ylabel(f"whitened ${ch}$", fontsize=fs, labelpad=1)
                ax.yaxis.set_label_coords(ylab_x, 0.5)
            if c == 1:
                ax.set_xlabel(xlab, fontsize=fs, labelpad=1)
            else:
                plt.setp(ax.get_xticklabels(), visible=False)
                ax.set_title(title, fontsize=fs, pad=3, linespacing=1.1)
            if c == 1 and m == 0:
                h, l, leg_ncol = wave_legend_order(*ax.get_legend_handles_labels())
                y_leg = ytop_c - ph - 0.06
    # two rows (lines; 1/2/3 sigma bands), shrunk only as far as needed to clear the other (corner) panels
    others = [a.get_window_extent() for a in fig.axes if a not in wave_axes]
    for k in range(12):
        f = leg_fs * (1 - 0.04 * k)
        leg = fig.legend(h, l, loc="upper right", bbox_to_anchor=(x1, y_leg), ncol=leg_ncol, frameon=False,
                         fontsize=f, handlelength=1.3 - 0.03 * k, columnspacing=0.6 - 0.03 * k, handletextpad=0.4,
                         labelspacing=0.3, borderaxespad=0)
        fig.canvas.draw()
        lb = leg.get_window_extent().padded(0.5)
        if not any(lb.overlaps(b) for b in others):
            break
        leg.remove()
    print(f"  waveform legend font {f:.2f} (requested {leg_fs})")
    return leg.get_window_extent().transformed(fig.transFigure.inverted()).y0


# -------------------------------------------------------------------------------- figures 6, 8, 9: overlapping sources
XLAB_ABS = r"$t - 24\,960\,000\,\mathrm{s}\ [\mathrm{min}]$"
ZOOM = (40 / 60, 15 / 60)                                  # waveform window: first t_c - 40 min to last t_c + 15 min [h]


def multi_errors(e):
    """{method: (3, 2, T) 5/50/95% quantiles of h - h_inj} for SBI, NS and Gibbs."""
    return {"sbi": np.asarray(e["bands"]["sbi_err_q"], float), "ns": e["ns_bands"] - e["wf"]["h"][None],
            "gibbs": np.asarray(e["bands"]["gibbs_err_q"], float)}


def mcmc_ess_text(e, wrap=True):
    """Per-source MCMC ESS = 1 / (largest integrated autocorrelation time of the source's parameters)."""
    g = e["gibbs_result"]
    txt = "MCMC ESS:"
    for k in range(e["n"]):
        tau = [v for p, v in g.get("tau", {}).items() if p.endswith(f"_{k + 1}")]
        ok = bool(tau) and all(v is not None and np.isfinite(v) and v > 0 for v in tau)
        txt += "\n" + (r"source %d: $%.1f\%%$" % (k + 1, 100.0 / max(tau)) if ok else "source %d: n/a" % (k + 1))
    return txt


MULTI_PARAMS = ["log10_Mc", "cos_iota", "lambda", "sin_beta"]


def fig_multi_corner(pkg, out, n, name):
    """Four parameters per source (log10 Mc, cos iota, lambda, sin beta): SBI, NS and Gibbs, with the waveform
    reconstruction (first t_c - 3 h to last t_c + 20 min) and the per-source MCMC ESS. Drawn at 0.85 of the page width (its size in the paper)."""
    e = pkg.multi(n)
    sets = [("sbi", e["sbi"], None), ("ns", e["ns"], e["ns_w"]), ("gibbs", e["gibbs"], None)]
    truth = e["truth11"].reshape(n, 11)[:, FREE].ravel()
    cols = [9 * k + NAMES.index(p) for k in range(n) for p in MULTI_PARAMS]
    labels = ["$" + SHORT[p] % (k + 1) + "$" for k in range(n) for p in MULTI_PARAMS]
    D = len(cols)
    side = 0.85 * 7.0
    tick_fs, lab_fs = (6.0, 8.0) if n == 2 else (5.0, 6.5)
    fig = plt.figure(figsize=(side, side))
    left, bottom = (0.105, 0.095) if n == 2 else (0.09, 0.08)
    left, bottom = left + stagger_room(lab_fs, side), bottom + stagger_room(lab_fs, side)
    size = (0.99 - left) / D
    corner(fig, sets, truth, cols, labels, (left, bottom, size), tick_fs=tick_fs, lab_fs=lab_fs,
           ref_lw=REF_LW * (0.8 if n == 2 else 0.6), truth_ms=TRUTH_MS * (0.9 if n == 2 else 0.7))
    x_wave = left + (0.58 if n == 2 else 0.6) * D * size
    ph = 0.115
    fs, wtick, leg_fs = (7.5, 6.5, 6.5) if n == 2 else (7.0, 6.0, 6.0)
    t_h = (e["wf"]["t"] - TC_ABS) / HOUR
    tcs = [e["truth11"][11 * k + 5] * YEAR / HOUR for k in range(n)]
    windows = (((min(tcs) - ZOOM[0], max(tcs) + ZOOM[1]), 60.0, XLAB_ABS,
                "first $t_c - 40$ to last $t_c + 15\\,\\mathrm{min}$"),)
    med, bands = sbi_band(e["bands"])
    y_leg = wave_panels(fig, e["wf"], med, bands, t_h, windows, tcs, x_wave, 0.99,
                        bottom + D * size - 0.01, ph, fs, wtick, leg_fs, None, ylab_x=-0.15, leg_ncol=3,
                        ns_q=e["ns_bands"], nis_q=np.asarray(e["bands"]["gibbs_h_q"], float), nis_label="Gibbs",
                        leg_xmin=left + (4.05 if n == 2 else 5.05) * size)
    x_leg = left + (5.05 if n == 2 else D - 3.6) * size       # right of the diagonal panels at that height
    leg = fig.legend(handles=[method_handle(k, lab) for k, lab in (("sbi", "SBI"), ("ns", "NS"), ("gibbs", "SBI + " + GIBBS))],
                     loc="upper left", bbox_to_anchor=(x_leg, y_leg - 0.012), frameon=False,
                     fontsize=lab_fs if n == 2 else lab_fs + 1, handlelength=2.4, labelspacing=0.3)
    fig.canvas.draw()
    bb = leg.get_window_extent().transformed(fig.transFigure.inverted())
    fig.text(x_leg + 0.006, bb.y0 - 0.004, "%d overlapping sources\n" % n + mcmc_ess_text(e, wrap=n > 2),
             fontsize=lab_fs - 0.5 if n == 2 else lab_fs, va="top", ha="left", linespacing=1.3)
    fig.savefig(out / name, dpi=300)
    plt.close(fig)
    return out / name


def overview_column(fig, e, x0, w, y_top, ph, title):
    """Figure 6 (a)/(b): whitened A and E from 3 h before the first to 20 min after the last coalescence: data, the
    1/2/3 sigma bands of the SBI posterior waveforms (grey, see sbi_band), the SBI and NS posterior medians and the injected
    signal."""
    wf, n = e["wf"], e["n"]
    t_h = (wf["t"] - TC_ABS) / HOUR
    tcs = [e["truth11"][11 * k + 5] * YEAR / HOUR for k in range(n)]
    lo, hi = min(tcs) - ZOOM[0], max(tcs) + ZOOM[1]
    sel = (t_h >= lo) & (t_h <= hi)
    t = t_h[sel] * 60.0                                    # minutes
    med, bands = sbi_band(e["bands"])
    ns = e["ns_bands"]
    vs, y = 0.03, y_top
    for c, ch in enumerate(("A", "E")):
        ax = fig.add_axes([x0, y - ph, w, ph])
        ax.plot(t, wf["x"][c][sel], label="data", **WF_DATA)
        band(ax, t, [(lo[c], hi[c], g, lab) for lo, hi, g, lab in bands], sel)
        ax.plot(t, med[c][sel], label="SBI", **WF_SBI)
        ax.plot(t, ns[1, c][sel], label="NS", **WF_NS)
        ax.plot(t, np.asarray(e["bands"]["gibbs_h_q"], float)[1, c][sel], label="Gibbs", **WF_NIS)
        ax.plot(t, wf["h"][c][sel], label="injected", **WF_INJ)
        for tc in tcs:
            ax.axvline(tc * 60.0, color=C_TRUTH, ls=(0, (3, 2)), lw=0.6, zorder=0)
        ax.set_xlim(lo * 60.0, hi * 60.0)
        m = 1.05 * max(float(np.abs(wf["x"][c][sel]).max()),
                       float(np.abs(np.stack([bands[0][0][c], bands[0][1][c]])[:, sel]).max()))
        ax.set_ylim(-m, m)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True, prune="both"))
        ax.tick_params(labelsize=TICK_FS * 0.9, pad=1.5)
        ax.set_ylabel(f"whitened ${ch}$", fontsize=7.5, labelpad=1)
        ax.yaxis.set_label_coords(-0.205, 0.5)
        if c == 0:
            ax.set_title(title, fontsize=WF_FS, pad=3)
            plt.setp(ax.get_xticklabels(), visible=False)
        else:
            ax.set_xlabel(XLAB_ABS, fontsize=WF_FS * 0.9, labelpad=1)
        y = y - ph - vs
        handles = ax.get_legend_handles_labels()
    return handles, y + vs


def cost_panel(fig, rect, pkg, multis):
    """Figure 6 (c): cost against the number of sources, in forward-model (waveform) evaluations: SBI training
    simulations (sky blue), SBI + NIS (one source: + 2 M refinement simulations + NIS likelihood calls) or SBI + Gibbs
    (N sources: + block-flow simulations + Gibbs likelihood calls) (orange), and the likelihood calls of one NS run
    (magenta, mean over its seeds). One source: Radler (star) and the 100 injections (jittered points; no box plot, co-author request);
    2 and 3 sources: the overlapping runs; dashed lines join the Radler point (star) to them."""
    rows = pkg.costs()
    rad = np.array([r["event"] == "radler" for r in rows])
    f = lambda k: np.array([float(r[k]) for r in rows])
    sbi1 = f("falcon_simulations")
    fin1 = sbi1 + f("refine_simulations") + f("nis_likelihood_calls")
    ns = pkg.ns_calls()
    ns_inj = np.array([c for k, (n, c) in ns.items() if n == 1 and k != "radler"])
    sbi_m = [float(e["costs"]["falcon"]["simulations"]) for e in multis]
    fin_m = [s_ + float(e["costs"]["gibbs"]["simulations"]) + float(e["costs"]["gibbs"]["likelihood_evaluations"])
             for s_, e in zip(sbi_m, multis)]
    ns_m = [[c for k, (n, c) in ns.items() if n == m][0] for m in (2, 3)]
    series = ((C_SBI, sbi1[~rad], sbi1[rad][0], sbi_m, "-", "SBI"),
              (C_NIS, fin1[~rad], fin1[rad][0], fin_m, "-", "SBI + NIS / Gibbs"),
              (C_REF, ns_inj, ns["radler"][1], ns_m, "-", "NS"))
    ax = fig.add_axes(rect)
    rng = np.random.default_rng(1)
    for col, one, rad_, multi, _, _ in series:
        ax.scatter(1 + rng.uniform(-0.09, 0.09, len(one)), one, s=4, marker="o", color=col, alpha=0.8, lw=0, zorder=3)
        ax.scatter([1], [rad_], marker="*", s=40, color="k", lw=0, zorder=5)
        ax.plot([1, 2, 3], [rad_] + multi, color=col, ls="--", lw=0.8, zorder=2)     # from Radler (co-author)
        ax.scatter([2, 3], multi, s=24, marker="o", facecolor=col, edgecolor="k", lw=0.5, zorder=4)
    ax.set_yscale("log")
    ax.set_ylim(6e4, 2e9)
    ax.set_xlim(0.5, 3.5)
    ax.set_xticks([1, 2, 3], ["1", "2", "3"])
    ax.minorticks_off()
    ax.tick_params(labelsize=TICK_FS * 0.9, pad=1.5)
    ax.set_xlabel("number of sources", fontsize=WF_FS * 0.9, labelpad=1)
    ax.set_ylabel("waveform evaluations", fontsize=WF_FS * 0.9, labelpad=1)
    ax.set_title("(c) cost", fontsize=WF_FS, pad=3)
    ax.legend(handles=[Line2D([], [], color=col, marker="o", ms=3.5, mec="k", mew=0.4, ls="--", lw=0.8, label=lab)
                       for col, *_, lab in series[::-1]]
              + [Line2D([], [], color="k", marker="*", ms=5.5, ls="none", label="Radler")],
              loc="upper left", fontsize=WF_LEG_FS * 0.85, frameon=False, handletextpad=0.4, borderaxespad=0.3,
              labelspacing=0.25, handlelength=1.8)


def fig_overview(pkg, out, name="overlap_overview.png"):
    e2, e3 = pkg.multi(2), pkg.multi(3)
    fig = plt.figure(figsize=(7.0, 2.9))
    w, y_top, ph = 0.255, 0.90, 0.315
    xa, xb = 0.085, 0.43
    (h, l), y_low = overview_column(fig, e2, xa, w, y_top, ph, "(a) 2 overlapping sources")
    overview_column(fig, e3, xb, w, y_top, ph, "(b) 3 overlapping sources")
    h, l, ncol = wave_legend_order(h, l)                      # two rows: lines, then 1/2/3 sigma bands
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5 * (xa + xb + w), y_low - 0.11), ncol=ncol, frameon=False,
               fontsize=WF_LEG_FS * 0.9, handlelength=1.5, columnspacing=1.0, handletextpad=0.4, borderaxespad=0)
    cost_panel(fig, [0.81, 0.175, 0.18, 0.725], pkg, (e2, e3))
    fig.savefig(out / name, dpi=300)
    plt.close(fig)
    return out / name


# ------------------------------------------------------------------------------------------------------------- main
FIGS = {2: ("tokenizer_chirplets.png", lambda p, o: fig_tokens(p, o)),
        4: ("pp_plot.png", lambda p, o: fig_pp(p, o)),
        5: ("radler_posterior_recon_sbi_nis_ns.png",
            lambda p, o: fig_radler(p, o, "ns", "radler_posterior_recon_sbi_nis_ns.png", "SBI + NIS")),
        6: ("overlap_overview.png", lambda p, o: fig_overview(p, o)),
        7: ("tokenizer_windowing.png", lambda p, o: fig_windowing(p, o)),
        8: ("overlap_2src_4par_corner_nis.png", lambda p, o: fig_multi_corner(p, o, 2, "overlap_2src_4par_corner_nis.png")),
        9: ("overlap_3src_4par_corner_nis.png",
            lambda p, o: fig_multi_corner(p, o, 3, "overlap_3src_4par_corner_nis.png"))}
# figures not in the paper: drawn only when named in --fig
EXTRA = {"radler_mcmc": ("radler_posterior_recon_sbi_nis.png",
                         lambda p, o: fig_radler(p, o, "mcmc", "radler_posterior_recon_sbi_nis.png", "SBI + NIS"))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None, help="unpacked posterior package")
    ap.add_argument("--out", default=".", help="output folder")
    ap.add_argument("--fig", default="all", help="comma-separated paper figure numbers (2,4,5,6,7,8,9), all, or "
                                                 "radler_mcmc")
    a = ap.parse_args(argv)
    data = a.data or (HERE if (HERE / "MANIFEST.json").is_file() else None)
    if data is None:
        ap.error("--data <package dir> is required")
    table = {**{str(k): v for k, v in FIGS.items()}, **EXTRA}
    figs = [str(k) for k in sorted(FIGS)] if a.fig == "all" else [f.strip() for f in a.fig.split(",")]
    bad = [f for f in figs if f not in table]
    if bad:
        ap.error(f"unknown figure(s) {bad}; choose from {sorted(FIGS)} or {sorted(EXTRA)}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    set_style()
    pkg = Package(data)
    for f in figs:
        print(f"figure {f}: wrote", table[f][1](pkg, out))


if __name__ == "__main__":
    sys.exit(main())
