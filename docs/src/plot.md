# `plot.py`

All figures of the pipelines. It has two command-line modes and one function that is called from Python:

- `falcon`: corner plots of falcon's posterior draws, run as stage 2 of the multi-source pipelines; it works for
  any number of sources.
- `compare`: the final figure of every pipeline (stage 5 of the multi-source ones, stage 4 of the single-source
  ones). For N sources it shows a 9 N-parameter corner of SBI (falcon) against Gibbs, optionally against nested
  sampling (NS), with the per-source MCMC ESS. For one source (Radler, an injection) it shows SBI against the final
  NIS posterior ("SBI + NIS") with the NIS ESS, in the layout of the paper's Radler figure. The posterior waveform
  reconstruction from [`reconstruction.py`](reconstruction.md) sits in the upper right.
- `report`: the injection campaign in one PDF (stage 5 of the injection pipeline): the latest finished run of
  every injection under `--runs`, ESS against SNR, a table, and every `compare_1src.png`.
- `single_source_corner`: a quick NIS-vs-SBI diagnostic corner, called by [`refine.py`](refine.md).

The module imports [`coordinates.py`](coordinates.md) and [`report.py`](report.md) at the top. It imports
[`run.py`](run.md) (`Run`), [`simulator.py`](simulator.md) (`import_stack`, for the time axis) and the `corner`
package lazily. It forces the non-interactive `Agg` backend at import time. The paper style lives in
`src/mystyle.mplstyle` (described at the end).

## Usage

```bash
python src/plot.py falcon  --run-dir RUNDIR [--truth z_true.npy] [--out DIR]
python src/plot.py compare --run-dir RUNDIR [--gibbs-dir DIR | --refine-dir DIR] [--recon recon.npz] [--ns FILES]
                           [--ns-recon FILE] [--out PNG]
python src/plot.py report  --runs OUTPUT_BASE [--out PDF]
```

`report`: `--runs` is the folder of the injection runs (required); `--out` defaults to `<runs>/report.pdf`, and
`report.csv` is written next to it. A run counts when it has `compare_1src.png`, `refine/summary.json` and a
`meta.json` next to its observation; of several runs of one injection the latest (by folder name) is used. Both files
are written atomically, since array tasks may build the report at the same time.

`falcon`:

| flag | default | meaning |
|---|---|---|
| `--run-dir` | required | any finished falcon run |
| `--truth` | `None` | `.npy` with the 11 N true SSB parameters |
| `--out` | `None` -> `<run dir>/plots` | output folder |

`compare`:

| flag | default | meaning |
|---|---|---|
| `--run-dir` | required | a run whose observation has a `components.npz` |
| `--gibbs-dir` | `None` -> `<run dir>/gibbs` | N sources: folder with `draws.npz` and `result.json` |
| `--refine-dir` | `None` -> `<run dir>/refine` | one source: folder with refine.py's `nis_weights.npz` |
| `--recon` | `None` -> `<run dir>/recon.npz` | waveform quantiles of `reconstruction.py` |
| `--ns` | `None` | nested-sampling samples, comma-separated files (formats below) |
| `--ns-recon` | `None` | `.npz` with key `bands` (3, 2, T): the 5/50/95 % quantiles of the NS total signal h |
| `--out` | `None` -> `<run dir>/compare_<N>src.png` | output file (parent folders are created) |

How `scripts/pipeline.sh` calls it:

```bash
# N sources
"$PY" -B src/plot.py falcon --run-dir "$RUNDIR" ${TRUTH:+--truth "$TRUTH"}          # stage 2; failure = warning
"$PY" -B src/plot.py compare --run-dir "$RUNDIR" --gibbs-dir "$GDIR" --recon "$RECON" --out "$FIG" ${COMPARE_ARGS:-}
#   stage 5; failure is fatal. FIG=$RUNDIR/compare_<N>src.png, SMOKE=1: compare_<N>src_smoke.png with gibbs_smoke/
#   and recon_smoke.npz. COMPARE_ARGS e.g. "--ns ns.npz --ns-recon ns_recon.npz"
# one source
"$PY" -B src/plot.py compare --run-dir "$RUNDIR" --refine-dir "$RDIR" --recon "$RECON" --out "$FIG" ${COMPARE_ARGS:-}
#   stage 4; failure = warning (the refinement results are complete). FIG=$RUNDIR/compare_1src.png,
#   SMOKE=1: compare_1src_smoke.png with refine_smoke/ and recon_smoke.npz
"$PY" -B src/plot.py report --runs "$OUTPUT_BASE"
#   injections only, stage 5; failure = warning
```

`refine.py` also calls `single_source_corner` directly (its diagnostic `corner_nis_vs_sbi.png`).

## Inputs and outputs

### `falcon`

**Reads:**

- `Run.falcon_draws()`: SSB, (rows, 11 N); for N sources each row is one independent draw per node;
- `--truth`, reshaped to 11 N values.

**Writes** to `<run dir>/plots/`:

- `corner_source<k>.png` for k = 1..N: the 9 free parameters of source k (t_c in hours from `TC_ABS`);
- `corner_cross.png` (N > 1 only): log10 Mc, log10 DL and t_c of every source, labelled `(k)`, to show
  cross-source correlations;
- `summary.txt` (also printed):

  ```
  run: <run dir>
  falcon draws: <rows>, sources: N, frame: <training frame> (converted to SSB)

  ---- source 1   SBI: median [5%, 95%] | truth, q(truth) in SBI
  log10_Mc   <median> [<5%>, <95%>] | <truth>, <quantile of the truth>
  ...
  ```

  This is one block per source from `report.summary_table`. t_c is in hours. The truth columns appear only with
  `--truth`. q(truth) is the fraction of falcon draws below the true value.

The corners use the `corner` package: 40 bins, smoothing 1.0, filled 50 %/90 % contours, no data points, colour
`C0`, truths in magenta, dpi 100. The title is `<run>: source<k> (<rows> falcon draws)`.

### `compare`

**Reads:**

- `run.scenario()` = `components.npz` next to the observation: `s` (N, 2, T) clean signals, `noise` (2, T) and
  `z_true` (11 N). Without it the script stops (`SystemExit`). **The truth comes from here, not from `--truth`.**
- falcon's draws (SSB);
- N sources: `<gibbs dir>/draws.npz` (`z_ssb`) and `<gibbs dir>/result.json` (`n_post_samples`, `tau`), if
  `draws.npz` exists;
- one source: `<refine dir>/nis_weights.npz` (`samples`, `logw`), if it exists (otherwise SBI only, with a message);
- `--recon` (`recon.npz`): `sbi_err_q`, `gibbs_err_q` or `nis_err_q` (3, 2, T) and `sbi_h_q` (its median is drawn).
  If the file is missing, a message is printed and the bands are left out;
- `--ns` and `--ns-recon` (optional).

**Writes** `compare_<N>src.png`, 12 x 12 in (N <= 2) or 16 x 16 in (N >= 3), dpi 150 (`compare_1src.png` for one
source).

The figure contains:

- **Lower-left corner** of all 9 N parameters, in the order per source D_L, cos iota, Mc, eta, Delta t_c, lambda,
  sin beta, a1, a2 (`ORDER`):
  - t_c is shown as Delta t_c = (t_c - t_c,true) in seconds, so the truth is at 0;
  - SBI is sky blue, solid; Gibbs or SBI + NIS (weighted) orange, dashed; NS magenta-red, solid;
  - one source: the labels carry no source index ($\log_{10}D_L$, ...);
  - 50 % and 90 % contours, 1-d histograms on the diagonal, and the truth as black dashed lines.
- **Upper right**, for channels A and E and two time ranges (the whole day; from 3 h before the first true merger to
  20 min after the last):
  - top panel: the data (grey), the SBI median of h (sky blue, if `sbi_h_q` exists) and the injected signal (black
    dashed);
  - bottom panel: h - h_inj with each method's median and 5-95 % band, against the grey ±1 sigma band of the noise
    (`noise.std(axis=-1)` of `components.npz`);
  - vertical dashed lines at the true merger times. The time axis is t - 24 960 000 s (= `TC_ABS`) in hours.
  - one source: the two time ranges are those of the paper's Radler figure, from 3 h before to 20 min after the
    true t_c (axis t - t_c in hours) and from 40 min before to 15 min after it (axis t - t_c in minutes). An
    injection (a `meta.json` next to the observation) shows the whole day and 3 h before to 20 min after t_c instead
    (both in hours), and gets a title in the empty upper triangle of the corner: its index and optimal SNR, total
    and per channel (A, E; from `components.npz` and `exponent_scale`).
- **Legend and text**:
  - the method legend;
  - "N overlapping sources" (N > 1), or for one source "SBI + NIS ESS = x %", the Kish ESS of the NIS weights
    over the number of NIS draws;
  - if Gibbs results exist: "MCMC ESS (of <n_post_samples> samples):" and per source k the value 100 / tau_k %,
    where tau_k is the largest autocorrelation time among source k's 9 parameters in `result.json`. If any of
    them is `null` (NaN, a constant chain) or not positive, the line reads "source k: n/a". This is the
    per-source counterpart of the joint MCMC ESS in `gibbs/summary.txt`, which uses the max over all 9 N parameters.

Nothing is cached; every call redraws the figure.

### NS sample files (`--ns`, `load_ns`)

Comma-separated paths. Each file is read as follows:

- **`.npz`**:
  - if it has one array per parameter, named `<name>_<k>` for N > 1 or `<name>` for N = 1, with names from
    `NS_NAMES` = `log10_Mc, eta, log10_DL, cos_iota, t_c_yrs, lambda, sin_beta, a1, a2`, those arrays are stacked;
  - otherwise the array `samples` (or the first array) is used;
  - an optional `weights` array is read.
- **`.npy`**: one array.
- **`.csv`** (comma-separated) or any other suffix (whitespace-separated): read with `np.genfromtxt`. A first row
  that is all NaN (a header) is dropped.

The column layout must be:

- 9 N columns in the free-parameter order of every source, SSB, t_c in Julian years from `TC_ABS`; or
- 9 N + 1 columns, where the last column is the weight (only if no `weights` array was given); or
- 11 N columns, the full z layout.

Anything else stops the script. 9 N-column input is placed in the free columns, with phi0 = psi = 0.

## How it works

### Corner grid (`corner_grid`)

This is used by `compare` and `single_source_corner`. `falcon` uses the `corner` package instead.

1. **Ranges.** Per displayed column, from the weighted 0.5 % and 99.5 % quantiles of every set together with the
   truth, padded by 5 % of the span (or 1e-6 if the span is zero).
2. **Panels.** Lower triangle with D x D panels of side `size` (figure fraction) from (left, bottom), and a gap of
   0.005.
   - Diagonal: a weighted, density-normalised 40-bin step histogram per set.
   - Off-diagonal: a weighted 40 x 40 histogram, smoothed with `scipy.ndimage.gaussian_filter(sigma=smooth=1.0)`,
     with contours at the heights that enclose 50 % and 90 % of the mass (`_levels`). If those heights coincide (a
     degenerate histogram), no contour is drawn for that set.
3. **Truth.** Black dashed vertical lines (and horizontal lines plus a dot off the diagonal).
4. **Labels.** x labels only on the bottom row (tick labels rotated by 45 degrees), y labels only in the first
   column; 3 x ticks and 4 y ticks.

Weights: `None` means equal weights; given weights are normalised per set.

### Comparison figure (`compare_figure`)

1. Apply `paper_style()`.
2. Load the scenario and build the sets, in the order `sbi` (falcon), `ns` (if `--ns`), `gibbs` (if `draws.npz`
   exists). This order fixes the drawing and legend order.
3. Convert column 5 of every source to seconds from the true t_c and set the truth's t_c to 0.
4. Draw the corner with `left, bottom = 0.05, 0.045` and `size = 0.94 / D`.
5. Rebuild the data as `sig.sum(0) + noise` and h_inj as `sig.sum(0)`. The time axis is `time_axis()`; the true
   merger times are in hours.
6. Load the bands: `err[key] = recon[key + "_err_q"]` for `sbi` and `gibbs`. With `--ns-recon`,
   `err["ns"] = bands - h_inj`. They are ordered sbi, ns, gibbs.
7. Place `recon_panels` from x = left + 0.6 D size to 0.99, with the top at the top of the corner.
8. Add the method legend below the waveform legend, then the text block with the ESS.

## API reference

### `paper_style()`

`plt.style.use(src/mystyle.mplstyle)`, then overrides:

- `_internal.classic_mode=False`, white figure facecolor, `savefig.bbox="standard"`;
- font sizes 8 (labels 9, ticks 6, legend 9);
- axes and line widths 0.7 / 0.8, major tick size 2.5, minor ticks off;
- `lines.dashed_pattern=(3.5, 2.0)`, LaTeX preamble `\usepackage{amsmath}`, `axes.formatter.useoffset=False`.

It switches `text.usetex` off if no `latex` executable is on `PATH`. It changes global rcParams for the rest of the
process. Only `compare_figure` calls it.

### `_levels(H, qs=(0.9, 0.5)) -> list | None`

Histogram heights that enclose the given probability masses, sorted ascending. Returns `None` if they are not
distinct.

### `corner_grid(fig, sets, truth, cols, labels, rect, style=STYLE, smooth=1.0)`

- `sets`: list of `(key, z (rows, 11 N), weights or None)`; `key` selects the line style in `style`.
- `truth`: (11 N,) or `None`.
- `cols`: the z columns to show.
- `labels`: one per column.
- `rect = (left, bottom, size per panel)` in figure fractions.

It adds axes to `fig` and returns nothing.

### `single_source_corner(z_nis, w, z_sbi, truth, path, title, details="")`

- `z_nis` and `z_sbi`: (rows, 11) SSB; `w`: the NIS weights; `truth`: (11,) or `None`.
- t_c is converted to hours (`report.display`).
- 9 x 9 in figure: SBI is grey dashed, unweighted (`#888888`); NIS is solid blue (`#2f6da4`), weighted. The columns
  are in `ORDER` with `TEXH` labels. The legend sits upper right, `title` and `details` as text.
- Saved to `path` at dpi 150.
- It does not apply `paper_style`.

### `falcon_corners(run_dir, truth=None, out=None) -> Path`

The `falcon` mode. It returns the output folder.

### `load_ns(paths, n) -> (z (rows, 11 N), weights or None)`

Reads NS samples (see above). Each file's weights are normalised to sum 1 and the files are concatenated. The
function returns `None` for the weights if all concatenated weights are equal.

### `time_axis() -> ndarray`

Absolute timestamps in seconds of the 8640 samples of the fixed observation window:
`mbhb_sbi.tokens._window_t_start(grid) + arange(grid.n_td) * grid.dt`, with `grid = mbhb_sbi.data.make_grid()`.
It imports the mbhb_ns/JAX stack through `simulator.import_stack()`, which keeps the correct import order.

### `recon_panels(fig, x_obs, h_inj, err, t_h, tcs_h, x0, x1, y_top, ph, pr, noise_std, sbi_med=None, fs=9, windows=None) -> float`

Draws the waveform panels (see above):

- `x_obs` and `h_inj`: (2, T);
- `err`: `{method: (3, 2, T)}` quantiles of h - h_inj;
- `t_h`: time axis in hours; `tcs_h`: true merger times in hours;
- `x0`, `x1`, `y_top`: the placement; `ph`, `pr`: the heights of the signal and error panels;
- `noise_std`: (2,);
- `sbi_med`: (2, T) or `None`;
- `windows`: two `((lo, hi), unit, xlabel, title)`, `(lo, hi)` in hours on the `t_h` axis and `unit` the factor of
  the shown axis (60 for minutes); `None` = the multi-source ranges (the whole day; first t_c - 3 h to last
  t_c + 20 min) with the `XLAB_ABS` axis label.

It adds the shared waveform legend and returns its lower edge (figure fraction).

### `_label(c, k=None) -> str`

The LaTeX label of column `c` of source `k` in the comparison corner, for example `$\log_{10}\mathcal{M}_{c,1}$`,
`$\eta_{2}$` and `$\Delta t_{c,1}\,[\mathrm{s}]$`; without a source index for `k=None` (`$\log_{10}\mathcal{M}_{c}$`).

### `compare_figure(run_dir, gibbs_dir=None, recon=None, ns=None, ns_recon=None, out=None, refine_dir=None) -> Path`

The `compare` mode. It returns the path written.

### `main(argv=None)`

The CLI with the two subcommands.

## Constants, seeds and environment variables

| name | value / meaning |
|---|---|
| `HERE` | `src/` (location of `mystyle.mplstyle`) |
| `YEAR`, `HOUR` | `coordinates.SECONDS_PER_YEAR`, 3600.0 |
| `C_SBI`, `C_POST`, `C_NS`, `C_DATA` | `#56B4E9` (sky blue), `#E69F00` (orange), `#D6336C` (magenta-red), `0.72` (grey) |
| `STYLE` | contour/line styles: sbi solid 0.9, gibbs and nis dashed 0.7, ns solid 0.9 |
| `METHOD` | `key -> (label, colour, band alpha)`: SBI 0.55, `Gibbs (i-SIR)` 0.45, `SBI + NIS` 0.45, NS 0.35 |
| `ORDER` | `[2, 3, 0, 1, 5, 6, 7, 9, 10]`: per-source corner order D_L, cos i, Mc, eta, t_c, lambda, sin b, a1, a2 |
| `SHORT` | LaTeX stems for `_label` |
| `TEXH` | `coordinates.TEX` with column 5 relabelled `$t_c$ [h]` |
| `NS_NAMES` | the 9 NS parameter names (above) |

There are no random numbers and no environment variables. The figure needs a LaTeX installation for `text.usetex`.
`paper_style` only checks for a `latex` executable; without one it falls back to mathtext.

## `mystyle.mplstyle`

A matplotlib style file whose header calls it a "ja matplotlib plotting style as of v1.5". Only `paper_style()` loads
it, so it applies to the comparison figure only. Its notable settings are:

- **Text:** serif fonts (DejaVu Serif first), `text.usetex: True`, `mathtext.fontset: cm`, base `font.size: 16`,
  axis labels 20, tick labels 20, legend 22, frameless legends.
- **Ticks and axes:** ticks on all four sides pointing inward, minor ticks visible, major/minor sizes 7/5;
  `axes.linewidth: 1.75`, `axes.xmargin/ymargin: 0`, `axes.autolimit_mode: round_numbers`, scientific notation
  beyond 1e±7.
- **Lines:** width 2.5, dashed pattern 3, 5; `image.cmap: plasma`.
- **Figure and saving:** `figure.figsize: 6, 6`, `figure.dpi: 80`, `figure.facecolor: 0.75`, `savefig.dpi: 100`,
  `savefig.bbox: tight`, `savefig.format: pdf`.
- **Other:** `_internal.classic_mode: True`, and an empty `text.latex.preamble` (the amsmath line is commented out).

`paper_style()` overrides the sizes, line widths, minor ticks, dashed pattern, figure facecolor, `savefig.bbox`,
classic mode, preamble and offset formatting (see its API entry). The large font sizes, tight bbox and grey figure
background of the file therefore do not reach the final figure. `savefig.format` does not matter, because the code
always saves with an explicit `.png` name. To change the look of the comparison figure, edit `paper_style()` first.
Its overrides win over the file.

## Pitfalls

- **`compare` needs `components.npz`.** It takes the truth and h_inj from that file, not from `--truth`.
  `python src/data.py` writes it for every data set; for Radler only when `LDC1-1_MBHB_v2_FD_noiseless.hdf5` is
  present (see [`data.py`](data.md)).
- **Single-source smoke figures look broken.** With `--smoke`, refine.py's NIS has a few hundred draws and usually
  an ESS of about 1, so "SBI + NIS" is a spike. This is expected; only the full run is meaningful.
- **Gibbs without `result.json`.** If `<gibbs dir>/draws.npz` exists but `result.json` does not, the Gibbs draws
  are still plotted; the MCMC ESS text is left out, with a message.
- **"n/a" in the ESS text** means an undefined autocorrelation time for that source (`null` in `result.json`).
  Usually the chains did not move after burn-in; look at `acceptance` and `stuck_updates` in `result.json`.
- **`--ns-recon` adds bands without `--ns`.** It then labels them `NS 90%`, but there is no NS entry in the method
  legend or the corner.
- **Files are weighted equally in `load_ns`.** Each file's weights are normalised to 1 before concatenation, so
  every file gets equal total weight regardless of its number of rows. This is not a plain concatenation of samples.
- **The waveform panels need the JAX stack.** `time_axis()` imports `mbhb_sbi`, mbhb_ns and JAX, even when
  everything else is plain numpy.
- **Global rcParams.** `paper_style()` changes the global rcParams. A later figure in the same process (for example
  from a notebook) inherits the paper style.
- **Missing bands are not an error.** A missing `recon.npz` only prints a message; the figure is still written,
  without bands and without the SBI median. Check the log if the right-hand panels look empty.
