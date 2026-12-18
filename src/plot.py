"""Figures.

    python src/plot.py falcon  --run-dir RUNDIR [--truth z_true.npy]          # falcon corners, any number of sources
    python src/plot.py compare --run-dir RUNDIR [--gibbs-dir DIR | --refine-dir DIR] [--recon recon.npz] [--ns samples]
                               [--out PNG]
    python src/plot.py report  --runs OUTPUT_BASE [--out report.pdf]          # all injection runs in one PDF

* ``falcon``: corner plots of falcon's posterior draws (SSB, phi0/psi dropped, t_c in hours) per source and, for N
  sources, a cross-source corner (log10 Mc, log10 DL, t_c of every source); summary.txt. -> <run dir>/plots/
* ``compare`` (multi-source, final figure): one corner of all 9 N parameters with SBI (falcon, sky blue) and Gibbs
  (orange dashed) and optionally nested sampling (NS, magenta), with the per-source MCMC ESS; in the upper right the
  posterior waveform reconstruction of the total signal (data, injected, SBI median; h - h_inj with each method's 90%
  band against the noise 1 sigma), left the whole day, right from 3 h before the first merger to 20 min after the
  last. Quantiles from reconstruction.py. -> <run dir>/compare_<N>src.png
  One source (Radler, an injection; final figure of the paper's Radler layout): SBI (sky blue) and the final NIS
  posterior of refine.py ("SBI + NIS", orange dashed, weighted) with the NIS ESS; the waveform panels show 3 h before
  to 20 min after the true t_c [h] and 40 min before to 15 min after [min]. An injection (meta.json next to the
  observation) shows the whole day and 3 h before to 20 min after t_c instead, and gets a title with its index and
  optimal SNR (total, A, E). -> <run dir>/compare_1src.png
* ``report`` (injection campaign): the latest finished run of every injection in OUTPUT_BASE -> one PDF: a summary page
  (NIS ESS against SNR, ESS classes), the table of index, SNR, ESS, k-hat and selected flow, then the
  compare_1src.png of every injection. -> OUTPUT_BASE/report.pdf, report.csv
* ``single_source_corner`` (called by refine.py): quick diagnostic corner of the final NIS over falcon's draws.

NS samples (--ns, optional, comma-separated files are concatenated): .npz with one array per parameter (log10_Mc_1,
eta_1, ...) or a 'samples' array (+ optional 'weights'), .npy, or .csv/.txt with 9 N (+ weight) or 11 N columns, SSB,
per source log10_Mc, eta, log10_DL, cos_iota, t_c_yrs, lambda, sin_beta, a1, a2.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                # noqa: E402
from matplotlib.lines import Line2D                                            # noqa: E402
from matplotlib.ticker import MaxNLocator                                      # noqa: E402

import coordinates as C                                                         # noqa: E402
import report as R                                                              # noqa: E402

HERE = Path(__file__).resolve().parent
YEAR, HOUR = C.SECONDS_PER_YEAR, 3600.0
C_SBI, C_POST, C_NS, C_DATA = "#56B4E9", "#E69F00", "#D6336C", "0.72"
STYLE = {"sbi": dict(color=C_SBI, ls="-", lw=0.9), "gibbs": dict(color=C_POST, ls="--", lw=0.7),
         "nis": dict(color=C_POST, ls="--", lw=0.7), "ns": dict(color=C_NS, ls="-", lw=0.9)}
METHOD = {"sbi": ("SBI", C_SBI, 0.55), "gibbs": ("Gibbs (i-SIR)", C_POST, 0.45), "nis": ("SBI + NIS", C_POST, 0.45),
          "ns": ("NS", C_NS, 0.35)}
ORDER = [2, 3, 0, 1, 5, 6, 7, 9, 10]          # per-source corner order: D_L, cos i, Mc, eta, t_c, lambda, sin b, a1, a2
SHORT = {0: r"\log_{10}\mathcal{M}_{c", 1: r"\eta_{", 2: r"\log_{10}D_{L", 3: r"\cos\iota_{", 5: r"\Delta t_{c",
         6: r"\lambda_{", 7: r"\sin\beta_{", 9: r"a_{1", 10: r"a_{2"}
TEXH = {**C.TEX, 5: r"$t_c$ [h]"}


def paper_style():
    plt.style.use(str(HERE / "mystyle.mplstyle"))
    plt.rcParams.update({"_internal.classic_mode": False, "figure.facecolor": "w", "savefig.bbox": "standard",
                         "font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 6, "ytick.labelsize": 6,
                         "legend.fontsize": 9, "axes.linewidth": 0.7, "lines.linewidth": 0.8,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.visible": False,
                         "ytick.minor.visible": False, "lines.dashed_pattern": (3.5, 2.0),
                         "text.latex.preamble": r"\usepackage{amsmath}", "axes.formatter.useoffset": False})
    if plt.rcParams.get("text.usetex") and not shutil.which("latex"):
        plt.rcParams["text.usetex"] = False


def _levels(H, qs=(0.9, 0.5)):
    """Histogram heights enclosing the given masses (50% / 90% contours)."""
    s = np.sort(H.ravel())[::-1]
    cs = np.cumsum(s) / max(s.sum(), 1e-300)
    lv = sorted({s[min(np.searchsorted(cs, q), len(s) - 1)] for q in qs})
    return lv if len(lv) == len(qs) and lv[0] < lv[-1] else None


def corner_grid(fig, sets, truth, cols, labels, rect, style=STYLE, smooth=1.0):
    """Lower-triangle corner of sets [(key, z, weights|None)] in the box rect = (left, bottom, size per panel)."""
    from scipy.ndimage import gaussian_filter
    left, bottom, size = rect
    gap, D = 0.005, len(cols)
    lo, hi = [], []
    for j in cols:
        v = [R.wquantile(z[:, j], np.ones(len(z)) if w is None else w, [0.005, 0.995]) for _, z, w in sets]
        v = np.concatenate(v + ([] if truth is None else [truth[[j]]]))
        pad = 0.05 * (v.max() - v.min()) or 1e-6
        lo.append(v.min() - pad)
        hi.append(v.max() + pad)
    for r in range(D):
        for c in range(r + 1):
            ax = fig.add_axes([left + c * size, bottom + (D - 1 - r) * size, size - gap, size - gap])
            jr, jc = cols[r], cols[c]
            for key, z, w in sets:
                ww = np.ones(len(z)) / len(z) if w is None else w / w.sum()
                st = style[key]
                if r == c:
                    h, ed = np.histogram(z[:, jc], np.linspace(lo[c], hi[c], 41), weights=ww, density=True)
                    ax.step(0.5 * (ed[1:] + ed[:-1]), h, where="mid", **st)
                else:
                    H, xe, ye = np.histogram2d(z[:, jc], z[:, jr], 40, ((lo[c], hi[c]), (lo[r], hi[r])), weights=ww)
                    H = gaussian_filter(H, smooth).T
                    lv = _levels(H)
                    if lv:
                        ax.contour(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]), H, lv, colors=st["color"],
                                   linestyles=st["ls"], linewidths=st["lw"])
            if truth is not None:
                ax.axvline(truth[jc], color="k", ls="--", lw=0.6)
            if r != c:
                if truth is not None:
                    ax.axhline(truth[jr], color="k", ls="--", lw=0.6)
                    ax.plot(truth[jc], truth[jr], "o", color="k", ms=2.6, mew=0)
                ax.set_ylim(lo[r], hi[r])
            else:
                ax.set_yticks([])
                ax.set_ylim(bottom=0)
            ax.set_xlim(lo[c], hi[c])
            ax.tick_params(labelsize=5.5, pad=1.5)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3, prune="both"))
            if r != c:
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            if r < D - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(labels[c], fontsize=8.5 if D <= 9 else 7)
                for tl in ax.get_xticklabels():
                    tl.set_rotation(45)
                    tl.set_ha("right")
                    tl.set_rotation_mode("anchor")
            if c > 0 or r == 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(labels[r], fontsize=8.5 if D <= 9 else 7)


# ---------------------------------------------------------------------------------------------- single source
def single_source_corner(z_nis, w, z_sbi, truth, path, title, details=""):
    """Final NIS posterior (weighted) over falcon's draws; z: (rows, 11) SSB, truth (11,) or None."""
    style = {"nis": dict(color="#2f6da4", ls="-", lw=1.0), "sbi": dict(color="#888888", ls="--", lw=0.9)}
    zn, zs = R.display(z_nis), R.display(z_sbi)
    t = None if truth is None else R.display(np.asarray(truth, float).reshape(1, -1))[0]
    fig = plt.figure(figsize=(9, 9))
    corner_grid(fig, [("sbi", zs, None), ("nis", zn, np.asarray(w, float))], t, ORDER, [TEXH[c] for c in ORDER],
                (0.08, 0.07, 0.9 / 9), style)
    handles = [Line2D([], [], **style["nis"], label="NIS posterior"), Line2D([], [], **style["sbi"], label="falcon SBI")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.97, 0.95), frameon=False, fontsize=10)
    fig.text(0.55, 0.83, f"{title}\n{details}", fontsize=8.5, va="top", ha="left")
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- falcon corners
def falcon_corners(run_dir, truth=None, out=None):
    import corner
    from run import Run
    run = Run(run_dir)
    out = Path(out or run.dir / "plots")
    out.mkdir(parents=True, exist_ok=True)
    z = run.falcon_draws()
    n = run.n_sources
    t = None if truth is None else np.load(truth).reshape(11 * n).astype(float)
    zd, td = R.display(z), (None if t is None else R.display(t[None])[0])
    panels = {f"corner_source{k + 1}": ([11 * k + c for c in C.FREE], [TEXH[c] for c in C.FREE]) for k in range(n)}
    if n > 1:
        panels["corner_cross"] = ([11 * k + c for k in range(n) for c in (0, 2, 5)],
                                  [f"{TEXH[c]} ({k + 1})" for k in range(n) for c in (0, 2, 5)])
    for name, (cols, labels) in panels.items():
        fig = corner.corner(zd[:, cols], labels=labels, color="C0", bins=40, smooth=1.0, levels=(0.5, 0.9),
                            plot_datapoints=False, fill_contours=True, truths=None if td is None else td[cols],
                            truth_color="magenta", label_kwargs={"fontsize": 11})
        fig.suptitle(f"{run.dir.name}: {name.replace('corner_', '')} ({len(z)} falcon draws)", fontsize=12)
        fig.savefig(out / f"{name}.png", dpi=100)
        plt.close(fig)
    lines = [f"run: {run.dir}", f"falcon draws: {len(z)}, sources: {n}, frame: {run.frame} (converted to SSB)", ""]
    lines += R.summary_table({"SBI": (z, None)}, t, n)
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return out


# ---------------------------------------------------------------------------------------------- comparison figure
NS_NAMES = ["log10_Mc", "eta", "log10_DL", "cos_iota", "t_c_yrs", "lambda", "sin_beta", "a1", "a2"]


def load_ns(paths, n):
    """(z (rows, 11 N) SSB with phi0 = psi = 0, normalised weights or None) from NS sample files."""
    zs, ws = [], []
    for path in str(paths).split(","):
        p, w = Path(path), None
        if p.suffix == ".npz":
            d = np.load(p, allow_pickle=False)
            names = [f"{a}_{k + 1}" for k in range(n) for a in NS_NAMES] if n > 1 else NS_NAMES
            if all(m in d.files for m in names):
                x = np.stack([np.asarray(d[m], float) for m in names], 1)
            else:
                x = np.asarray(d["samples" if "samples" in d.files else d.files[0]], float)
            w = np.asarray(d["weights"], float) if "weights" in d.files else None
        elif p.suffix == ".npy":
            x = np.load(p, allow_pickle=False).astype(float)
        else:
            x = np.genfromtxt(p, delimiter="," if p.suffix == ".csv" else None)
            if np.isnan(x[0]).all():
                x = x[1:]
        if x.shape[1] == 9 * n + 1 and w is None:
            w, x = x[:, -1], x[:, :-1]
        if x.shape[1] == 11 * n:
            z = x.copy()
        elif x.shape[1] == 9 * n:
            z = np.zeros((len(x), 11 * n))
            z[:, C.free_cols(n)] = x
        else:
            raise SystemExit(f"{p}: {x.shape[1]} columns, expected {9 * n} (+ weight) or {11 * n}")
        zs.append(z)
        ws.append(np.ones(len(z)) / len(z) if w is None else w / w.sum())
    w = np.concatenate(ws)
    return np.concatenate(zs), (None if np.allclose(w, w[0]) else w)


def time_axis():
    """Timestamps [s] of the fixed observation window (8640 samples, 10 s)."""
    import simulator
    sbdata, _ = simulator.import_stack()
    from mbhb_sbi.tokens import _window_t_start
    grid = sbdata.make_grid()
    return float(_window_t_start(grid)) + np.arange(grid.n_td) * grid.dt


XLAB_ABS = r"$t - 24\,960\,000\,\mathrm{s}\ [\mathrm{h}]$"


def recon_panels(fig, x_obs, h_inj, err, t_h, tcs_h, x0, x1, y_top, ph, pr, noise_std, sbi_med=None, fs=9,
                 windows=None):
    """Per channel: data, injected signal, SBI median (top); h - h_inj with each method's 90% band (bottom).
    err: {method: (3, 2, T) 5/50/95% quantiles of h - h_inj}. windows: two ((lo, hi) [h, on the t_h axis], unit
    factor of the shown axis, x label, title); default the whole day and first t_c - 3 h to last t_c + 20 min.
    Returns the lower edge of the shared legend."""
    pw, hs, gap, vs = (x1 - x0 - 0.04) / 2, 0.04, 0.003, 0.035
    if windows is None:
        windows = (((t_h.min(), t_h.max()), 1.0, XLAB_ABS, "one-day segment"),
                   ((min(tcs_h) - 3.0, max(tcs_h) + 1 / 3), 1.0, XLAB_ABS,
                    r"first $t_c - 3\,\mathrm{h}$ to last $t_c + 20\,\mathrm{min}$"))
    for c, ch in enumerate(("A", "E")):
        ytop_c = y_top - c * (ph + pr + gap + vs)
        for m, (rng, u, xlab, title) in enumerate(windows):
            sel = (t_h >= rng[0]) & (t_h <= rng[1])
            tt = t_h * u
            ax = fig.add_axes([x0 + m * (pw + hs), ytop_c - ph, pw, ph])
            axr = fig.add_axes([x0 + m * (pw + hs), ytop_c - ph - gap - pr, pw, pr], sharex=ax)
            ax.plot(tt[sel], x_obs[c][sel], color=C_DATA, lw=0.3, label="data")
            if sbi_med is not None:
                ax.plot(tt[sel], sbi_med[c][sel], color=C_SBI, lw=0.8, label="SBI median")
            ax.plot(tt[sel], h_inj[c][sel], color="k", ls=(0, (2.0, 1.5)), lw=0.45, label="injected")
            sd = float(noise_std[c])
            axr.axhspan(-sd, sd, color="0.88", lw=0, label=r"noise $1\sigma$")
            top = 2.2 * sd
            for key, q in err.items():
                name, col, al = METHOD[key]
                axr.fill_between(tt[sel], q[0, c][sel], q[2, c][sel], color=col, alpha=al, lw=0,
                                 label=name + (r" 90\%" if plt.rcParams["text.usetex"] else " 90%"))
                axr.plot(tt[sel], q[1, c][sel], color=col, lw=0.4)
                top = max(top, 1.1 * float(np.abs(q[[0, 2], c][:, sel]).max()))
            axr.axhline(0.0, color="k", ls="--", lw=0.4)
            for a in (ax, axr):
                for tc in tcs_h:
                    a.axvline(tc * u, color="k", ls="--", lw=0.4)
                a.set_xlim(rng[0] * u, rng[1] * u)
                a.tick_params(labelsize=fs * 0.72, pad=1.5)
            ax.locator_params(axis="y", nbins=4)
            axr.set_ylim(-top, top)
            axr.locator_params(axis="y", nbins=3)
            plt.setp(ax.get_xticklabels(), visible=False)
            if m == 0:
                ax.set_ylabel(f"whitened ${ch}$", fontsize=fs, labelpad=1)
                axr.set_ylabel(r"$h-h_\mathrm{inj}$", fontsize=fs - 1.5, labelpad=1)
            if c == 1:
                axr.set_xlabel(xlab, fontsize=fs, labelpad=1)
            if c == 0:
                ax.set_title(title, fontsize=fs, pad=3)
            if c == 1 and m == 0:
                h1, l1 = ax.get_legend_handles_labels()
                h2, l2 = axr.get_legend_handles_labels()
                y_leg = ytop_c - ph - gap - pr - 0.028
    leg = fig.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5 * (x0 + x1), y_leg),
                     ncol=3 if len(l1 + l2) <= 6 else 4, frameon=False, fontsize=fs, handlelength=1.8,
                     columnspacing=1.2, labelspacing=0.3)
    fig.canvas.draw()
    return leg.get_window_extent().transformed(fig.transFigure.inverted()).y0


def _label(c, k=None):
    """TeX label of column c of source k (no source index for k None, single-source figures)."""
    lab = SHORT[c] + ("}" if k is None else ",%d}" % k if c in (0, 2, 5, 9, 10) else "%d}" % k)
    return "$" + lab + (r"\,[\mathrm{s}]" if c == 5 else "") + "$"


def compare_figure(run_dir, gibbs_dir=None, recon=None, ns=None, ns_recon=None, out=None, refine_dir=None,
                   params=None):
    """params: per-source parameter names (coordinates.LABELS) for the corner, default all nine (ORDER)."""
    import json
    from run import Run
    paper_style()
    run = Run(run_dir)
    scen = run.scenario()
    if scen is None:
        raise SystemExit(f"{run.dir}: no components.npz next to the observation (truth and signals for the figure)")
    sig, noise, truth = scen
    n = run.n_sources
    sets = [("sbi", run.falcon_draws(), None)]
    if ns:
        sets.append(("ns",) + load_ns(ns, n))
    gdir = Path(gibbs_dir or run.dir / "gibbs")
    gres, nis_ess = None, None
    if n == 1:                                                  # one source: the final NIS posterior of refine.py
        f = Path(refine_dir or run.dir / "refine") / "nis_weights.npz"
        if f.is_file():
            d = np.load(f, allow_pickle=False)
            w = R.normalized(d["logw"])
            nis_ess = 100.0 / np.sum(w ** 2) / len(w) if w.sum() > 0 else 0.0
            sets.append(("nis", C.full_rows(np.asarray(d["samples"], float)), w))
        else:
            print(f"no NIS posterior at {f} (run src/refine.py); SBI only")
    elif (gdir / "draws.npz").is_file():
        if (gdir / "result.json").is_file():
            gres = json.loads((gdir / "result.json").read_text())
        else:
            print(f"no {gdir / 'result.json'}: MCMC ESS left out of the figure")
        sets.append(("gibbs", np.asarray(np.load(gdir / "draws.npz")["z_ssb"], float), None))
    shown = []
    for key, zz, ww in sets:                                    # Delta t_c in seconds from each true t_c
        zz = zz.copy()
        for k in range(n):
            zz[:, 11 * k + 5] = (zz[:, 11 * k + 5] - truth[11 * k + 5]) * YEAR
        shown.append((key, zz, ww))
    tt = truth.copy()
    tt[[11 * k + 5 for k in range(n)]] = 0.0
    order = ORDER if not params else [C.LABELS.index(p) for p in params]
    cols = [11 * k + c for k in range(n) for c in order]
    D = len(cols)
    side = 12.0 if n <= 2 else 16.0
    fig = plt.figure(figsize=(side, side))
    left, bottom, size = 0.05, 0.045, 0.94 / D
    corner_grid(fig, shown, tt, cols, [_label(c, k + 1 if n > 1 else None) for k in range(n) for c in order],
                (left, bottom, size))
    # waveform reconstruction (upper right)
    x_obs, h_inj = sig.sum(0) + noise, sig.sum(0)
    t_h = (time_axis() - C.TC_ABS) / HOUR
    tcs_h = [truth[11 * k + 5] * YEAR / HOUR for k in range(n)]
    windows = None
    meta = injection_meta(run) if n == 1 else None
    if n == 1:                                                  # around the true t_c
        t_h, tcs_h = t_h - tcs_h[0], [0.0]
        three_h = ((-3.0, 1 / 3), 1.0, r"$t - t_c\ [\mathrm{h}]$", r"$-3\,\mathrm{h}$ to $+20\,\mathrm{min}$")
        if meta:                                                # injections: the whole day, -3 h to +20 min
            windows = (((t_h.min(), t_h.max()), 1.0, r"$t - t_c\ [\mathrm{h}]$", "one-day segment"), three_h)
        else:                                                   # Radler: the paper's windows
            windows = (three_h, ((-40 / 60, 15 / 60), 60.0, r"$t - t_c\ [\mathrm{min}]$",
                                 r"$-40$ to $+15\,\mathrm{min}$"))
    rpath = Path(recon or run.dir / "recon.npz")
    err, sbi_med = {}, None
    if rpath.is_file():
        r = np.load(rpath, allow_pickle=False)
        for key, _, _ in sets:
            if key != "ns" and f"{key}_err_q" in r.files:
                err[key] = np.asarray(r[f"{key}_err_q"], float)
        if "sbi_h_q" in r.files:
            sbi_med = np.asarray(r["sbi_h_q"], float)[1]
    else:
        print(f"no waveform reconstruction at {rpath} (run src/reconstruction.py); bands left out")
    if ns_recon:
        err["ns"] = np.asarray(np.load(ns_recon, allow_pickle=False)["bands"], float) - h_inj[None]
    err = {k: err[k] for k in ("sbi", "ns", "gibbs", "nis") if k in err}
    x_wave, y_top = left + (0.6 if n > 1 else 0.53) * D * size, bottom + D * size - 0.005
    ph, pr = (0.075, 0.055) if n <= 2 else (0.07, 0.052)
    fs = 9.0 * side / 12.0
    y_leg = recon_panels(fig, x_obs, h_inj, err, t_h, tcs_h, x_wave, 0.99, y_top, ph, pr, noise.std(axis=-1),
                         sbi_med, fs, windows)
    handles = [Line2D([], [], **STYLE[k], label=METHOD[k][0]) for k, _, _ in sets]
    x_leg = x_wave + 0.25 * (0.99 - x_wave)
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(x_leg, y_leg - 0.015), frameon=False,
                     fontsize=12 * side / 12.0, handlelength=2.4)
    fig.canvas.draw()
    bb = leg.get_window_extent().transformed(fig.transFigure.inverted())
    txt = "%d overlapping sources" % n if n > 1 else ""
    if nis_ess is not None:
        txt = r"SBI + NIS ESS $= %.2f\%%$" % nis_ess
    if meta:                                                    # injections: title in the empty upper corner triangle
        import simulator
        sc = simulator.pipeline(run.signal_padding).exponent_scale
        snr_ch = [np.sqrt(sc * np.sum(sig[0][c] ** 2)) for c in range(2)]
        fig.text(left + 1.3 * size, bottom + D * size - 0.01,
                 "Injection %03d\n" % meta["index"] + r"SNR $= %.0f$ \quad (A: $%.0f$, E: $%.0f$)"
                 % (meta["snr"], snr_ch[0], snr_ch[1]), fontsize=18, va="top", ha="left", linespacing=1.6)
    if gres:                                    # per-source MCMC ESS = min Vehtari ESS of its parameters = 1 / max tau
        txt += "\n" + "MCMC ESS (of %s samples):" % f"{gres['n_post_samples']:,}"
        for k in range(n):                                      # tau is null (NaN) for a parameter that never moved
            tau_k = [v for p_, v in gres.get("tau", {}).items() if p_.endswith(f"_{k + 1}")]
            ok = bool(tau_k) and all(v is not None and np.isfinite(v) and v > 0 for v in tau_k)
            txt += "\n" + (r"source %d: $%.1f\%%$" % (k + 1, 100.0 / max(tau_k)) if ok
                           else "source %d: n/a" % (k + 1))
    fig.text(x_leg + 0.006, bb.y0 - 0.006, txt, fontsize=12 * side / 12.0, va="top", ha="left", linespacing=1.5)
    dest = Path(out or run.dir / f"compare_{n}src.png")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    print(f"wrote {dest}")
    return dest


def injection_meta(run):
    """meta.json of an injection run (index, snr, ...), from the folder of its observation; None otherwise."""
    import json
    path = run.observed_path.parent / "meta.json"
    return json.loads(path.read_text()) if path.is_file() else None


def injection_runs(runs_dir) -> list:
    """The latest finished run (compare_1src.png and refine/summary.json) of every injection under runs_dir, sorted
    by index: dicts with index, snr, ess_pct, ess, khat, max_weight, selected, run, figure."""
    import json
    from run import Run
    latest = {}
    for d in sorted(p for p in Path(runs_dir).iterdir() if p.is_dir()):   # names start with yymmdd-HHMMSS
        fig, summ = d / "compare_1src.png", d / "refine" / "summary.json"
        if not (fig.is_file() and summ.is_file()):
            continue
        try:
            meta = injection_meta(Run(d))
        except (FileNotFoundError, KeyError):
            continue
        if not meta:
            continue
        s = json.loads(summ.read_text())
        dg = s["diagnostics"]
        latest[int(meta["index"])] = dict(index=int(meta["index"]), snr=float(meta["snr"]),
                                          ess_pct=100.0 * float(dg["efficiency"]), ess=float(dg["ess"]),
                                          khat=dg.get("khat"), max_weight=float(dg["max_weight"]),
                                          selected=s["final_selection"]["selected"], run=d.name, figure=str(fig))
    return [latest[i] for i in sorted(latest)]


def injection_report(runs_dir, out=None) -> Path:
    """report.pdf (+ report.csv) of all injection runs under runs_dir; written atomically (array tasks may call it
    at the same time)."""
    import csv
    import os
    from matplotlib.backends.backend_pdf import PdfPages
    rows = injection_runs(runs_dir)
    if not rows:
        raise SystemExit(f"{runs_dir}: no finished injection runs (compare_1src.png + refine/summary.json)")
    dest = Path(out or Path(runs_dir) / "report.pdf")
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    paper_style()
    plt.rcParams["text.usetex"] = False                         # plain text: run names, %, <, >= in the tables
    snr = np.array([r["snr"] for r in rows])
    ess = np.array([r["ess_pct"] for r in rows])
    with PdfPages(tmp) as pdf:
        # summary page: ESS against SNR, ESS classes
        fig = plt.figure(figsize=(11.0, 8.5))
        fig.text(0.06, 0.94, "Injections: SBI + NIS", fontsize=16, va="top")
        classes = [("< 1 %", ess < 1), ("1 - 5 %", (ess >= 1) & (ess < 5)), ("5 - 20 %", (ess >= 5) & (ess < 20)),
                   (">= 20 %", ess >= 20)]
        fig.text(0.06, 0.88, "%d injections   NIS ESS (of 5000 draws): median %.2f %%, mean %.2f %%\n%s"
                 % (len(rows), np.median(ess), ess.mean(),
                    "   ".join("%s: %d" % (lab, m.sum()) for lab, m in classes)), fontsize=11, va="top",
                 linespacing=1.6)
        ax = fig.add_axes([0.09, 0.1, 0.85, 0.66])
        ax.scatter(snr, ess, s=22, marker="o", color=C_POST, edgecolor="k", linewidth=0.4, zorder=3)
        for r in rows:
            ax.annotate("%03d" % r["index"], (r["snr"], r["ess_pct"]), xytext=(3, 3), textcoords="offset points",
                        fontsize=8, color="0.3")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("optimal SNR", fontsize=12)
        ax.set_ylabel("SBI + NIS ESS [%]", fontsize=12)
        ax.tick_params(labelsize=10)
        ax.grid(alpha=0.3, which="both", lw=0.4)
        pdf.savefig(fig)
        plt.close(fig)
        # table pages
        per = 45
        head = "%-5s %9s %9s %9s %7s %9s   %s" % ("inj", "SNR", "ESS %", "ESS", "k-hat", "flow", "run")
        for start in range(0, len(rows), per):
            fig = plt.figure(figsize=(11.0, 8.5))
            lines = [head] + ["%-5s %9.1f %9.2f %9.1f %7s %9s   %s" % (
                "%03d" % r["index"], r["snr"], r["ess_pct"], r["ess"],
                "-" if r["khat"] is None else "%.2f" % r["khat"], r["selected"], r["run"])
                for r in rows[start:start + per]]
            fig.text(0.04, 0.96, "\n".join(lines), family="monospace", fontsize=9, va="top", linespacing=1.35)
            pdf.savefig(fig)
            plt.close(fig)
        # one page per injection: its final figure
        for r in rows:
            img = plt.imread(r["figure"])
            h, w = img.shape[:2]
            fig = plt.figure(figsize=(w / 150.0, h / 150.0), dpi=150)
            fig.figimage(img, 0, 0)
            pdf.savefig(fig, dpi=150)
            plt.close(fig)
    os.replace(tmp, dest)
    csv_tmp = dest.with_name(f".{dest.stem}.{os.getpid()}.csv.tmp")
    with open(csv_tmp, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "figure"], extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    os.replace(csv_tmp, dest.with_suffix(".csv"))
    print(f"wrote {dest} ({len(rows)} injections) and {dest.with_suffix('.csv')}")
    return dest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    f = sub.add_parser("falcon", help="corner plots of falcon's posterior draws")
    f.add_argument("--run-dir", required=True)
    f.add_argument("--truth", default=None)
    f.add_argument("--out", default=None, help="default <run dir>/plots")
    c = sub.add_parser("compare", help="final figure: SBI vs Gibbs (N sources) or SBI + NIS (one source), with the "
                                       "waveform reconstruction")
    c.add_argument("--run-dir", required=True)
    c.add_argument("--gibbs-dir", default=None, help="N sources: default <run dir>/gibbs")
    c.add_argument("--refine-dir", default=None, help="one source: default <run dir>/refine (nis_weights.npz)")
    c.add_argument("--recon", default=None, help="default <run dir>/recon.npz")
    c.add_argument("--ns", default=None, help="nested-sampling samples (optional)")
    c.add_argument("--ns-recon", default=None, help="NS waveform quantiles .npz ('bands', 5/50/95%%)")
    c.add_argument("--out", default=None, help="default <run dir>/compare_<N>src.png")
    c.add_argument("--params", default=None, help="comma-separated per-source parameters for the corner, e.g. "
                                                  "log10_Mc,cos_iota,lambda,sin_beta (default all nine)")
    r = sub.add_parser("report", help="one PDF of all injection runs: ESS against SNR, table, every final figure")
    r.add_argument("--runs", required=True, help="the folder of the injection runs (OUTPUT_BASE)")
    r.add_argument("--out", default=None, help="default <runs>/report.pdf")
    a = ap.parse_args(argv)
    if a.what == "falcon":
        falcon_corners(a.run_dir, a.truth, a.out)
    elif a.what == "report":
        injection_report(a.runs, a.out)
    else:
        compare_figure(a.run_dir, a.gibbs_dir, a.recon, a.ns, a.ns_recon, a.out, a.refine_dir,
                       a.params.split(",") if a.params else None)


if __name__ == "__main__":
    main()
