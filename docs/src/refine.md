# `refine.py`

Stage 2 of the single-source pipelines (Radler and the injections). It takes a finished falcon run and turns its
amortised posterior into an importance-weighted posterior that is exact with respect to the phi0/psi-marginal
Whittle likelihood. It does this twice. The first time it uses a fresh flow trained offline on 2 M simulations from a
proposal around the falcon posterior ("refined flow"). The second time it uses falcon's own conditional flow as the
proposal. It keeps the result with the larger effective sample size. It imports [`run.py`](run.md) (`Run`, `DEV`),
[`flows.py`](flows.md) (proposal, sampling with log q, training), [`likelihood.py`](likelihood.md) (`MarginalLogL`,
`outside_box`), [`report.py`](report.md) (diagnostics, JSON, tables), [`coordinates.py`](coordinates.md), and lazily
[`simulator.py`](simulator.md) (`simulate_dataset`) and [`plot.py`](plot.md) (`single_source_corner`). Multi-source
runs use [`gibbs.py`](gibbs.md) instead; `gibbs.py` reuses this module's `recipe()`.

## Usage

```bash
python src/refine.py --run-dir RUNDIR [--truth z_true.npy] [--out DIR] [--smoke]
```

| flag | default | meaning |
|---|---|---|
| `--run-dir` | required | a finished falcon run (`config.yml` or `config_frozen.yml`, `graph/z/`, `samples/posterior/*.npz`) |
| `--truth` | `None` | `.npy` with the 11 true SSB parameters; used for the quantile column of the table and the corner plot |
| `--out` | `None` -> `<run dir>/refine` | output folder |
| `--smoke` | off | tiny sizes, plumbing test only. Requires `--out` (argparse error otherwise), so smoke results never land in `<run dir>/refine` |

`scripts/pipeline.sh` calls it when the config has one estimator node (`NSRC = 1`):

```bash
"$PY" -B src/refine.py --run-dir "$RUNDIR" ${TRUTH:+--truth "$TRUTH"} $RARGS
#   SMOKE=1: RARGS="--smoke --out $RUNDIR/refine_smoke"
```

`TRUTH` defaults to the `z_true.npy` or `z_true_1d.npy` next to the observation named in `config_frozen.yml`. If
refine fails, the script exits with an error. The falcon run itself is complete, so `EXISTING_RUN=<run>` reruns only
this stage. The single-source pipeline ends after this stage.

The function `refine(run_dir, out=None, truth=None, smoke=False)` does the same from Python. It raises `SystemExit`
when the run has more than one source.

## Inputs and outputs

**Read:**

- the run directory through `Run`: the config, the prior (falcon `Product` in the 9-dimensional latent u), the SSB
  prior box `run.bounds` (11, 2), the observation `run.x_obs` (2, 8640), falcon's posterior draws
  (`run.falcon_draws()`, SSB, (rows, 11)), and the trained conditional flow with the embedded observation
  (`run.flows()[0]`);
- `--truth`, reshaped to a flat vector of 11 SSB values.

**Written**, to `<run dir>/refine/` (or `--out`):

```
refined/
  proposal.json        proposal settings and statistics
  flow.pt              the refined flow (flows.save_flow)
  draws.npz            NIS arrays of the refined flow (below)
  result.json          NIS diagnostics, training info, timings
falcon_flow/
  draws.npz            NIS arrays of the falcon flow
  result.json          NIS diagnostics
nis_weights_refine.npz the refined-flow NIS in the release format (below)
nis_weights_falcon.npz the falcon-flow NIS in the same format
nis_weights.npz        the selected one (larger ESS)
summary.txt            the text summary (also printed)
summary.json           selection, diagnostics, corner path, table lines
corner_nis_vs_sbi.png  NIS posterior (weighted) over falcon's draws
```

**`refined/draws.npz` and `falcon_flow/draws.npz`** (`n = n_eval = 5000` rows):

| key | shape | content |
|---|---|---|
| `u` | (n, 9) | draws in the flow's prior latent (L-frame latent for the refined flow; `run.frame` latent for the falcon flow) |
| `theta_train_frame` | (n, 11) | `prior.forward(u)`: z in that latent's frame |
| `samples` | (n, 9) | the 9 free parameters in the SSB frame (columns `coordinates.FREE`) |
| `logq` | (n,) | log q from the forward RK4 trajectory (exact divergence) |
| `logq_reverse` | (n,) | log q by backward integration from `u` (check) |
| `logl` | (n,) | log of the phi0/psi-marginal likelihood (`MarginalLogL`, includes the `-sc |x|^2 / 2` term) |
| `logprior` | (n,) | log N(u; 0, I), with the normalisation constant |
| `logw` | (n,) | log importance weight; `-inf` outside the SSB prior box |

**`nis_weights*.npz`**: `logw`, `logl`, `logprior`, `logq`, `logq_reverse`, `samples` as above, plus
`metadata_json`, a 0-d string array with a JSON object. It contains `run_dir`, `recipe`, `exponent_scale`
(sc = 2M/n), `marginalized = ["phi0", "psi"]`, `target`, and all fields of the corresponding `result.json`.
`nis_weights_refine.npz` / `nis_weights_falcon.npz` add `method`. `nis_weights.npz` adds `final_selection` but no
`method`. Read it with:

```python
f = np.load("nis_weights.npz"); meta = json.loads(str(f["metadata_json"]))
w = np.exp(f["logw"] - f["logw"].max()); w /= w.sum()      # weights of f["samples"] (SSB, 9 free columns)
```

**`result.json`** (both folders): `eval_seconds`, `seed`, `diagnostics` (from `report.weight_diagnostics`: `ess`,
`efficiency` = ESS/n, `max_weight`, `n`, `n_finite`, `khat`, `ess_psis`, or `psis_error` if arviz fails),
`n_outside_ssb_prior`, `median_deficit_vs_best_draw` (median of max(log L) - log L, in nats), and `logq_check`
(`abs_diff_fwd_rev_median`, `abs_diff_fwd_rev_max`, `ess_pct_with_reverse_logq`). The refined folder adds
`proposal`, `sim_seconds`, `train` (`steps`, `epochs`, `train_seconds`, `n_train`, `n_val`, `final_val`,
`cuda_graph`), `history` (rows `(step, seconds, train loss, EMA validation loss)` every 5000 steps) and
`total_seconds`. The falcon folder adds `proposal` = the string `"falcon conditional flow (EMA, best round), no
refinement"`.

**`refined/proposal.json`**: for qcflat, `type`, `which`, `tau`, `flatten`, `umax` (from `flows.QCFLAT`), and
`acceptance`, `logc`, `drawn`, `passes` from `flows.flatten_draws`; for the GMM, `type = "gmm"`, `k`, `inflate`,
`flatten`. Both also have `seconds`.

**`refined/flow.pt`** (`flows.save_flow`): `flow` (state dict), `summary` (state dict of `flows.Summary`), `lam`
(64 SVD eigenvalues), `noise_std` (64), `V` (64, 17280) basis, `recipe`, `c_obs` (64, the projected observation).
`flows.load_flow` restores flow and summary from it.

**`summary.json`**: `run` (run directory name), `final_selection` (`selected`, `ess_refine`, `ess_falcon`, `rule`),
`diagnostics` of the selected NIS, `corner` (path), `table` (the table lines of `summary.txt`).

### What is reused on rerun

- `refined/` is reused as a whole when both `refined/result.json` and `refined/draws.npz` exist. Then proposal,
  simulation, training and evaluation are skipped and the arrays are loaded.
- `falcon_flow/` is reused the same way.
- `proposal.json` and `flow.pt` on their own are **not** reused. A job that dies after training but before the
  NIS evaluation is saved redoes the proposal, the 2 M simulations and the training.
- `nis_weights*.npz`, `summary.*` and the corner plot are always rewritten (cheap).

A timed-out job can therefore be resubmitted, but only completed steps (refined NIS, falcon NIS) are skipped.

### Reading `summary.txt`

```
<run>: final NIS = refine flow, ESS 1234.5/5000 (24.69%), max weight 0.0031, k-hat 0.41
(refined flow ESS 1234.5, falcon flow ESS 210.3)

---- source 1   NIS: median [5%, 95%] | SBI: median [5%, 95%] | truth, q(truth) in NIS
log10_Mc   <median> [<5%>, <95%>] | <median> [<5%>, <95%>] | <truth>, <q>
...
t_c [h]    ...
```

(The numbers above are placeholders.)

- Line 1: which flow was selected, its ESS out of `n_eval`, the efficiency, the largest normalised weight and the
  PSIS k-hat. k-hat above 0.7 flags an unreliable weight tail. `k-hat None` means that arviz failed.
- Line 2: the ESS of both candidates.
- The table: one row per free parameter, with the weighted NIS and the unweighted falcon (SBI) median and 90 %
  interval. t_c is in hours from `TC_ABS`, everything else in the units of `z`. With `--truth`, the last column is the
  true value and its quantile under the NIS posterior (the weighted fraction of samples below it). Over the 100
  injections these quantiles should be uniform.

## How it works

`refine()` builds the configuration with `recipe(smoke)`. It sets up `ctx`: the run prior, the SSB box, `x_obs`, and
`logl = MarginalLogL(x_obs, 1, grid=5760, device=DEV, signal_padding=run.signal_padding)`. It reads falcon's draws in
SSB (`rows`, 9 free columns), then runs the following steps.

### 1. Proposal (`refined_nis`)

- **L-frame runs** (`run.frame == "lframe"`, the default): `flows.qcflat_proposal(run.flows()[:1], 2_000_000,
  seed + 31, Q)` with the recipe's settings, by default `flows.QCFLAT` = `which="c", tau=2.0, flatten=0.3, umax=10.0`. This is the falcon
  conditional flow at the observation with base noise N(0, tau^2 I). Draws with max |u| > 10 are dropped. The draws
  are then thinned by rejection with acceptance min(1, c / q~), where q~ is the widened flow's density (Hutchinson
  estimate, 1 probe, 32 RK4 steps) and log c is the 30 % quantile of log q~ in a pilot batch. The result covers the
  posterior and is roughly flat across its bulk.
- **SSB runs**: the falcon flow lives in the SSB latent, which is not the L-frame latent the simulations use. The
  code converts falcon's SSB draws to full rows (`coordinates.full_rows`: phi0 = pi, psi = pi/2 placeholders), maps
  them to the L-frame with `ssb_to_lframe_z`, and then to the latent with `prior.inverse(..., mode="standard_normal")`.
  It then calls `gmm_proposal(u_src, 2_000_000, k=12, inflate=2.0, flat=0.3, seed)`: a 12-component full-covariance
  GMM with covariances times 4 (standard deviations times 2), rejection-flattened above its 30 % density quantile.

The proposal draws u (2 M, 9) are in the L-frame latent of the run's prior.

### 2. Simulations

- `theta = prior.forward(u)` gives L-frame z.
- `simulator.simulate_dataset(theta, "lframe", x_obs, seed=seed, n_components=64, n_basis=16384, batch=4096, ...)`
  simulates the clean signal (`CleanSignalLframe`) and adds independent noise (`AddNoise`, seed `1000 + seed`).
- The SVD basis is the uncentred SVD of the first 16384 clean signals, from their Gram matrix.
- It returns the projected noisy data `cx` (2 M, 64), the projected observation `c_obs` (64), eigenvalues `lam`,
  the per-component noise std (from the first 20000 rows) and the basis `V` (64, 17280).

### 3. Training

- `flows.Summary(lam, noise_std)` is the fixed Wiener gain sqrt(lam) / (lam + sigma^2) applied to the SVD
  coefficients.
- `flows.train_flow` trains a fresh falcon `WhitenedFlow(9, 64, hidden=512, layers=6, time_dim=32)` on (u, cx):
  - late-time flow-matching loss (`fm_loss_late`, k = 8, mix = 0.5);
  - fused AdamW, lr 3e-4, betas (0.9, 0.9), batch 1024, gradient clip 1.0, EMA 0.999;
  - cosine learning rate to zero over max(step / 800000, time / 45 min);
  - the first min(max(2000, n/50), n/5) rows (40000 for 2 M) are held out for validation;
  - the training step runs as a CUDA graph unless `REFINE_FAST_GRAPH=0`.
- The EMA flow is returned and saved to `refined/flow.pt`.

### 4. NIS with the refined flow (`evaluate`)

The conditioning is `s_obs = Summary(c_obs)`. `evaluate(flow, s_obs, ctx, E, seed + 7)` then:

1. draws `n_eval = 5000` u with forward RK4 (64 steps) and exact divergence (`flows.sample_logq`):

   log q(u) = log N(w0; 0, I) - int_0^1 div v dt + log|dw/du|;

2. recomputes log q by backward integration from u (`flows.logq_reverse`) as a check;
3. maps u to z with `prior.forward`, converts to SSB with `coordinates.to_ssb(z, latent_frame)`, and evaluates
   log L(x | theta), the likelihood averaged over a 5760 x 5760 grid of (phi0, psi) in [0, pi)^2;
4. computes the importance weights

   log w_i = log L(x | theta_i) + log N(u_i; 0, I) - log q(u_i | x),   log w_i = -inf if theta_i is outside the SSB box.

   The SSB box check (`likelihood.outside_box`, relative tolerance 1e-6) is needed because the L-frame latent box
   maps slightly past the SSB box;
5. computes `report.weight_diagnostics(logw)`:
   - ESS = (sum w)^2 / sum w^2, efficiency = ESS / n;
   - max normalised weight;
   - PSIS k-hat (arviz `psislw`).

   It also computes the ESS obtained with `logq_reverse` instead of `logq`, and the median log-likelihood deficit
   with respect to the best draw.

### 5. NIS with the falcon flow (`falcon_nis`)

The same `evaluate` runs with `run.flows()[0]` (falcon's conditional flow and its embedded observation), seed
`SEED + 1000`, and `latent_frame = run.frame`.

### 6. Selection

The falcon flow is selected if its ESS is strictly larger, otherwise the refined flow (ties go to the refined flow).
Both have the same target and the same number of draws. Low-SNR events, whose posterior is close to the prior, can do
better with the falcon flow.

### 7. Outputs

The three `nis_weights*.npz` files are written, then `single_source_summary` writes the summary files and calls
`plot.single_source_corner`.

## API reference

### `recipe(smoke=False) -> dict`

Deep copy of `RECIPE`. With `smoke`, it applies the `SMOKE` sizes and sets `cfg["smoke"] = True`. `gibbs.block_recipe`
starts from this.

### `gmm_logpdf(u, w, mu, L) -> ndarray`

Log density of a Gaussian mixture with weights `w` (k), means `mu` (k, d) and Cholesky factors `L` (k, d, d), at
rows `u` (m, d). Uses logsumexp over components.

### `gmm_proposal(u_src, n, k, inflate, flat, seed) -> (u (n, d), info)`

- Fits `sklearn.mixture.GaussianMixture(k, covariance_type="full", random_state=seed, reg_covar=1e-6)` to `u_src`.
- Scales the covariances by `inflate**2`.
- Draws batches of 2n and accepts each draw with probability min(1, c / p). log c is the `flat` quantile of the log
  density of the first batch.
- Returns the first n accepted draws and `dict(type="gmm", k, inflate, flatten)`.

Used only for SSB-frame runs.

### `evaluate(flow, s_obs, ctx, E, seed, latent_frame="lframe") -> (arrays, res)`

NIS evaluation of any conditional flow over the run's 9-dimensional prior latent:

- `s_obs` (1, C) is the conditioning.
- `ctx` holds `prior`, `bounds` and `logl` (a `MarginalLogL`).
- `E` is the `evaluation` recipe (`n_eval`, `ode_steps`).
- `latent_frame` is the frame of the z that `prior.forward` returns for this flow.

It returns the `draws.npz` arrays and the `result.json` dict (see above) and logs one line with the ESS, the
efficiency, the max weight, k-hat, the median deficit and the time.

### `refined_nis(run, ctx, cfg, root, rows_ssb) -> (arrays, res)`

Steps 1-4. It returns the cached result if `root/refined` is complete (`_done`). Otherwise it writes
`proposal.json`, `flow.pt`, `draws.npz` and `result.json` there. `rows_ssb` (falcon draws, SSB, 9 columns) is used
only for the GMM proposal.

### `falcon_nis(run, ctx, cfg, root) -> (arrays, res)`

Step 5, cached in `root/falcon_flow`.

### `refine(run_dir, out=None, truth=None, smoke=False) -> dict`

The whole stage. It returns the selection dict `{selected, ess_refine, ess_falcon, rule}`.

### `single_source_summary(run, root, arrays, res, rows, sel, truth=None)`

Writes `summary.txt` (and prints it), `corner_nis_vs_sbi.png` and `summary.json`. The NIS samples are expanded to 11
columns with `coordinates.full_rows`; phi0 and psi are placeholders and are not plotted.

### Private helpers

- `_done(d)`: whether `d/result.json` and `d/draws.npz` both exist.
- `_save(d, arrays, res)`: writes `draws.npz` (`np.savez`) and `result.json` (`report.write_json`, atomic, non-finite
  -> null).
- `_weights_file(path, arrays, meta)`: writes a `nis_weights*.npz`.

### `main(argv=None)`

The CLI.

## Constants, seeds and environment variables

`RECIPE` (the default recipe; smoke values in brackets):

| group | values |
|---|---|
| `proposal` | `type="qcflat"`, `which="c"`, `tau=2.0`, `flatten=0.3`, `umax=10.0` (copied from `flows.QCFLAT`), `gmm_k=12` [4], `gmm_inflate=2.0`, `gmm_flat_quantile=0.3` |
| `simulation` | `n_sims=2_000_000` [12288], `batch=4096`, `svd_basis_sims=16384` [4096], `n_components=64` |
| `network` | `hidden=512`, `layers=6`, `time_dim=32` |
| `training` | `lr=3e-4`, `betas=[0.9, 0.9]`, `batch=1024`, `grad_clip=1.0`, `ema=0.999`, `steps=800_000` [300], `max_minutes=45` [2] |
| `evaluation` | `n_eval=5000` [300], `ode_steps=64`, `angle_grid=5760` |

Seeds: `SEED = 7919`. The round seed is `seed = SEED + 1 = 7920`.

| use | seed |
|---|---|
| qcflat proposal (`qcflat_proposal`; node 1, rejection RNG; pass j of `sample_flow` adds 1000 j) | 7920 + 31 = 7951 |
| GMM proposal (SSB runs; `random_state` and rejection RNG) | 7920 |
| simulation noise (`AddNoise` inside `simulate_dataset`) | 1000 + 7920 = 8920 |
| flow training (`torch.manual_seed`) | 7920 |
| refined-flow NIS draws | 7920 + 7 = 7927 |
| falcon-flow NIS draws | 7919 + 1000 = 8919 |

Environment variables (read in other modules, but they act on this stage):

- `REFINE_SIM_CHUNK` (default 512): rows per jitted simulator call (`simulator.simulate_dataset`).
- `REFINE_EIGH_CPU=1`: the Gram eigendecomposition of the SVD basis runs on the CPU.
- `REFINE_FAST_GRAPH=0`: disables the CUDA-graph training step (`flows.train_flow`).
- `LOCAL_12GB=1` in `pipeline.sh` sets `REFINE_SIM_CHUNK=64` and `REFINE_EIGH_CPU=1`.
- Before stage 2, `pipeline.sh` exports `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `NVIDIA_TF32_OVERRIDE=0` and
  `OMP_NUM_THREADS=8`.

`DEV` (from `run.py`) is `cuda` when available, otherwise `cpu`. The CPU path works but is far too slow for the full
recipe.

## Pitfalls

- **qcflat settings.** `refined_nis` passes the recipe's `which/tau/flatten/umax` (`RECIPE["proposal"]`, which
  defaults to `flows.QCFLAT`) to `flows.qcflat_proposal`, so changing them in the recipe takes effect.
  `RECIPE["proposal"]["type"]` stays `"qcflat"` in the stored recipe even for SSB runs; `proposal.json` has the type
  that was actually used.
- **The seed comment does not cover the GMM.** The `SEED` comment says "proposal +31", but the GMM proposal uses
  `seed` (7920) itself.
- **Reruns are coarse-grained.** The reuse granularity is the whole `refined/` folder. Deleting `refined/draws.npz`
  or `result.json` retrains from scratch. To re-evaluate with a different `n_eval` without retraining, you would have
  to load `flow.pt` yourself (`flows.load_flow`) and call `evaluate`.
- **The cache does not know the recipe.** A changed recipe is not detected: the cached `refined/` and `falcon_flow/`
  results are reused as they are. Delete them (or use `--out`) after changing sizes.
- **`--smoke` needs `--out`.** It refuses to run without it.
- **The output is weighted.** The final posterior is a weighted sample: always use `logw`. `samples` alone are
  proposal draws. Rows with `logw = -inf` (outside the SSB box) carry zero weight.
- **The weights are only as good as log q.** `logq_check` compares forward and reverse log q. A large
  `abs_diff_fwd_rev_*`, or an ESS with reverse log q that is very different from the ESS, points to an inaccurate
  ODE integration (`ode_steps`).
- **phi0 and psi are marginalised.** They are absent from `samples`. In the summary and corner they are filled with
  placeholders and not shown.
- **Multi-source runs are refused.** A run with N > 1 sources raises `SystemExit` (use `gibbs.py`).
