# `refine.py`

Stage 2 of the single-source pipeline (Radler and the injections). It turns a finished falcon run into an
importance-weighted posterior that is exact with respect to the phi0/psi-marginal Whittle likelihood of
[`likelihood.py`](likelihood.md) (neural importance sampling, NIS). It does this with two proposals and keeps the
better one:

- a **refined flow**: a fresh flow trained offline on 2 M simulations drawn around falcon's posterior;
- **falcon's own conditional flow** at the observation.

Multi-source runs use [`gibbs.py`](gibbs.md) instead, which reuses this module's recipe.

## How it is used

```bash
python src/refine.py --run-dir RUNDIR [--truth z_true.npy] [--out DIR] [--smoke]
```

- `--run-dir`: a finished falcon run.
- `--truth`: `.npy` with the 11 true SSB parameters (for the quantile column and the corner plot).
- `--out`: output folder (default `<run dir>/refine`).
- `--smoke`: tiny sizes, a plumbing test only; it requires `--out`.

[`scripts/pipeline.sh`](../scripts.md) runs it for one-source configs, with `TRUTH` defaulting to the `z_true` next
to the observation. [`reconstruction.py`](reconstruction.md) and `plot.py compare` then read its output. From
Python: `refine.refine(run_dir, out=None, truth=None, smoke=False)`.

## How it works

1. **Proposal.** 2 M draws in the run prior's L-frame latent u. For runs trained in the L frame (the default) this
   is the qcflat proposal of [`flows.py`](flows.md): falcon's conditional flow at the observation, widened
   (`tau = 2`) and flattened above its 30 % density quantile. For runs trained in the SSB frame it is a
   12-component Gaussian mixture fitted to falcon's draws (mapped to the L-frame latent), with standard deviations
   × 2, flattened the same way.
2. **Simulations.** At every draw, a clean signal plus independent noise (`simulator.simulate_dataset`), projected
   on a 64-component SVD basis of clean signals.
3. **Training.** A fresh 512 × 6 flow on (u, Wiener-scaled SVD coefficients), 800k steps or 45 min, whichever
   comes first (`flows.train_flow`).
4. **NIS with the refined flow.** 5000 draws at the observed data, with log q from the forward RK4 trajectory
   (64 steps, exact divergence). Each draw is mapped to SSB parameters and weighted by

       log w = log L_marg(x | theta) + log N(u; 0, I) - log q(u | x),

   with `log w = -inf` outside the SSB prior box. `log L_marg` uses a 5760 × 5760 (phi0, psi) grid. log q is also
   recomputed by backward integration as a check.
5. **NIS with the falcon flow.** The same evaluation with falcon's conditional flow as the proposal.
6. **Selection.** The result with the larger ESS becomes the final posterior (ties go to the refined flow). For
   low-SNR events, whose posterior is close to the prior, the falcon flow can win.

Finished parts are reused: if `refined/` or `falcon_flow/` already holds `draws.npz` and `result.json`, that step is
skipped, so a timed-out job can be resubmitted. The cache does not check the recipe; delete the folders (or use
`--out`) after changing it.

## Outputs

In `<run dir>/refine/` (or `--out`):

```
refined/proposal.json     proposal type, settings and acceptance
refined/flow.pt           the refined flow (flows.load_flow reads it)
refined/draws.npz         NIS arrays of the refined flow
refined/result.json       its diagnostics, training info and timings
falcon_flow/draws.npz     NIS arrays of the falcon flow
falcon_flow/result.json   its diagnostics
nis_weights_refine.npz    the refined-flow NIS
nis_weights_falcon.npz    the falcon-flow NIS
nis_weights.npz           the selected NIS: the final posterior
summary.txt               selection, ESS and a parameter table (also printed)
summary.json              the same in JSON
corner_nis_vs_sbi.png     weighted NIS posterior over falcon's draws
```

`nis_weights*.npz` hold `samples` (n, 9: the free SSB parameters, columns `coordinates.FREE`), `logw`, `logl`,
`logprior`, `logq`, `logq_reverse`, and `metadata_json` (recipe, target, diagnostics, selection). Read the final
posterior with:

```python
f = np.load("nis_weights.npz"); meta = json.loads(str(f["metadata_json"]))
w = np.exp(f["logw"] - f["logw"].max()); w /= w.sum()          # weights of f["samples"]
```

`result.json` reports `report.weight_diagnostics` (ESS, efficiency, max weight, PSIS k-hat), the number of draws
outside the prior box, and `logq_check` (forward vs reverse log q and the ESS with the reverse values).

In `summary.txt`, line 1 gives the selected flow, its ESS out of 5000, the largest weight and k-hat (above 0.7: an
unreliable weight tail). The table lists the weighted NIS and the unweighted falcon (SBI) median and 90 % interval
per parameter, t_c in hours. With `--truth` the last column is the true value and its quantile under the NIS
posterior; over many injections these quantiles should be uniform.

## Main classes and functions

- `RECIPE`, `recipe(smoke=False)`: proposal, simulation, network, training and evaluation settings (the sizes
  above); `--smoke` shrinks them.
- `refine(run_dir, out, truth, smoke)`: the whole stage; returns the selection (`selected`, `ess_refine`,
  `ess_falcon`).
- `refined_nis(...)`: steps 1-4; `falcon_nis(...)`: step 5.
- `evaluate(flow, s_obs, ctx, E, seed, latent_frame)`: NIS of any conditional flow over the run's prior latent.
- `gmm_proposal(...)`: the Gaussian-mixture proposal for SSB-frame runs.
- `single_source_summary(...)`: writes `summary.txt`, `summary.json` and the corner plot.

Seeds are fixed in the code: the proposal, simulations, training and NIS seeds all derive from `SEED = 7919`.

## Pitfalls

- **The output is weighted.** Always use `logw`; `samples` alone are proposal draws. Rows with `logw = -inf` have
  zero weight.
- **phi0 and psi are marginalised.** They are not in `samples`, and the summary and corner do not show them.
- **The weights are only as good as log q.** A large forward/reverse difference in `logq_check`, or a very
  different ESS with the reverse log q, points to an inaccurate ODE integration.
- **One source only.** A run with more than one source stops with an error; use `gibbs.py`.
- **GPU.** The CPU path works but is far too slow for the full recipe. On a 12 GB GPU set `LOCAL_12GB=1` in
  `pipeline.sh` (smaller simulator chunks, eigendecomposition on the CPU).
