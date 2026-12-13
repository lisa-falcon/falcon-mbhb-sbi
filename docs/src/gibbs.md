# `gibbs.py`

The sampling stage of the multi-source pipelines (2 and 3 sources; stage 3 in `scripts/pipeline.sh`). It samples the joint posterior of the 9 N free parameters of N overlapping
sources by Gibbs block sampling. Each block is one source, updated with an independence-SIR (i-SIR) move whose
proposal is a single-source "block flow" conditioned on the residual data. The block flows are trained here, offline,
from a qcflat proposal around the falcon run's node posteriors; nothing of falcon is retrained. This is the final
inference method for N > 1. No NIS or refinement runs for multi-source data. The module imports
[`run.py`](run.md), [`flows.py`](flows.md), [`simulator.py`](simulator.md), [`likelihood.py`](likelihood.md)
(`MarginalLogL`, `outside_box`), [`priors.py`](priors.md) (`block_product_prior`), [`report.py`](report.md),
[`coordinates.py`](coordinates.md), and `recipe` from [`refine.py`](refine.md). Its `draws.npz` and `result.json`
are read by [`reconstruction.py`](reconstruction.md) and [`plot.py`](plot.md) `compare`.

## Usage

```bash
python src/gibbs.py --run-dir RUNDIR [--out DIR] [--chains 512] [--K 8] [--sweeps 120] [--burn 20] [--refresh 10]
                    [--grid 5760] [--ode-steps 64] [--seed 20261209] [--smoke]
                    [--n-sims N] [--train-steps N] [--train-minutes M] [--reuse-flows DIR]
```

| flag | default | meaning |
|---|---|---|
| `--run-dir` | required | finished multi-source falcon run (nodes `z1..zN`) |
| `--out` | `<run dir>/gibbs` (`gibbs_smoke` with `--smoke`) | output folder |
| `--chains` | 512 | parallel chains |
| `--K` | 8 | candidates per i-SIR update (K - 1 fresh draws + the current state) |
| `--sweeps` | 120 | Gibbs sweeps (each updates every source once) |
| `--burn` | 20 | burn-in sweeps discarded from the diagnostics and draws |
| `--refresh` | 10 | first sweeps in which the current state is excluded from the candidates; capped at `--burn` |
| `--grid` | 5760 | (phi0, psi) grid size G per axis |
| `--ode-steps` | 64 | RK4 steps for sampling and log q |
| `--seed` | 20261209 | master seed |
| `--smoke` | off | `chains = min(chains, 32)`, `K = min(K, 4)`, `sweeps = min(sweeps, 4)`, `burn = 1`, smoke block recipe |
| `--n-sims` | `None` -> 1 000 000 | block-flow simulations per source |
| `--train-steps` | `None` -> 400 000 | block-flow training steps |
| `--train-minutes` | `None` -> 20 | block-flow training time cap (float) |
| `--reuse-flows` | `None` | folder with `block_<k>.pt` of an earlier run |

The integer flags are generated from `DEFAULTS`, with `type=type(default)` and `_` -> `-`. Note the capital `--K`.
`refresh` is always passed as `min(--refresh, --burn)`.

`scripts/pipeline.sh` (multi-source branch) runs:

```bash
"$PY" -B src/gibbs.py --run-dir "$RUNDIR" --out "$GDIR" $GARGS ${GIBBS_ARGS:-}
#   GDIR=$RUNDIR/gibbs; SMOKE=1: GDIR=$RUNDIR/gibbs_smoke, GARGS=--smoke
#   e.g. GIBBS_ARGS="--sweeps 300 --burn 50" or "--reuse-flows <run>/gibbs"
```

A failure is fatal for the script. After the comparison figure, the script prints `$GDIR/summary.txt`.

## Inputs and outputs

**Read:**

- `Run(run_dir)`: `n_sources` (must be >= 2), `frame`, the node prior spec of `z1` (for the Gibbs prior),
  `run.prior` (`ChainPrior`, chain latent <-> joint z), `run.bounds` ((11 N, 2) SSB box), `x_obs`, `signal_padding`,
  the node flows `run.flows()` (only if a block flow must be trained), and falcon's draws in the training frame
  (`falcon_draws(ssb=False)`, (rows, 11 N)).
- `block_<k>.pt` in `--reuse-flows` (searched first) or in the output folder.

**Written** to `<run dir>/gibbs/` (or `--out`):

```
block_1.pt .. block_N.pt   block flows (only those trained in this call)
draws.npz                  chain states (np.savez_compressed)
result.json                settings, diagnostics, timings
summary.txt                the text summary (also printed)
```

**`block_<k>.pt`** (`flows.save_flow`): `flow`, `summary` (state dicts), `lam` (64), `noise_std` (64), `V` (64, 17280),
`recipe` (the block recipe), `source` (k, 1-based). Unlike `refine.py`'s `flow.pt`, there is no `c_obs`, because the
conditioning is the residual and changes at every update.

**`draws.npz`** (P = sweeps - burn post-burn-in sweeps, C = chains):

| key | shape | content |
|---|---|---|
| `samples` | (P C, 9 N) | post-burn-in states, SSB, free columns of every source (`coordinates.free_cols(N)`), sweep-major (all chains of sweep `burn`, then the next sweep, ...) |
| `z_ssb` | (P C, 11 N) | the same in the 11 N layout; the phi0 and psi columns are **0** |
| `parameter_names` | (9 N,) | `log10_Mc_1, eta_1, log10_DL_1, cos_iota_1, t_c_yrs_1, lambda_1, sin_beta_1, a1_1, a2_1, ..._2, ...` |
| `chain` | (sweeps, C, 9 N) | all states including burn-in, SSB, free columns |
| `acceptance` | (N, sweeps) | i-SIR acceptance per source and sweep |
| `burn_in` | () | `burn` |

t_c is in Julian years from `TC_ABS` (column 5 of z), as everywhere in z.

**`result.json`**:

- settings: `run_dir`, `n_sources`, `frame`, `chains`, `K`, `sweeps`, `burn_in`, `refresh`, `angle_grid`,
  `ode_steps`, `seed`, `smoke`, `recipe` (the block recipe);
- `proposal`: `{"reused": true}` when all block flows were loaded, otherwise the qcflat info per node
  (`node1..nodeN`: `acceptance`, `logc`, `drawn`, `passes`);
- `block_flows`: per source, `{"reused": path}` or `{sim_seconds, seconds, train: {steps, epochs, train_seconds,
  n_train, n_val, final_val, cuda_graph}}`;
- `acceptance`: `{"source<k>": mean acceptance over the post-burn-in sweeps}` (over all sweeps if sweeps <= burn);
- `block_is_ess`: per source, `{source, ess_pct_median, runs: [{ess_pct, khat}, ...]}`;
- `tau`, `rhat`: per parameter name, the integrated autocorrelation time (in sweeps) and the split R-hat;
- `max_tau`, `max_rhat`, `n_post_samples` (P C), `joint_mcmc_ess`, `joint_mcmc_ess_pct`, `seconds`;
- `stuck_updates`: `{"source<k>": number of updates in which no candidate, the current state included, had a finite
  weight}`. The chain then keeps its current state (see Selection). This should be 0.

Non-finite numbers are written as `null` (`report.write_json`).

### What is reused on rerun

- Block flows only. For every source k, `block_<k>.pt` is loaded from `--reuse-flows` if present, otherwise from the
  output folder. Only missing sources are simulated and trained.
- If any source is missing, the joint qcflat proposal is drawn again (for all nodes), and only the missing sources'
  datasets and flows are made.
- The Gibbs chains, the block IS ESS and the diagnostics are always recomputed. `draws.npz`, `result.json` and
  `summary.txt` are overwritten.
- Flows loaded from `--reuse-flows` are not copied into the output folder.

### Reading `summary.txt`

```
Gibbs block sampling (one flow per source): <run>
2 sources, 512 chains x 120 sweeps (burn-in 20), K = 8 candidates per i-SIR update
block IS ESS (median over states): source 1 a%, source 2 b%
i-SIR acceptance: source1 0.xx, source2 0.yy
autocorrelation time: max T sweeps (<parameter>_<k>); split R-hat max R
joint MCMC ESS: E of 51200 post-burn-in samples (p%)
total M min
```

- **Block IS ESS:** the importance-sampling efficiency of each block flow for its conditional, given the final
  residual of a few chains (median over 4 chains). It measures how good the proposal is. It is not the final
  efficiency.
- **i-SIR acceptance:** the fraction of post-burn-in updates in which a fresh candidate replaced the current state.
  It is high when the block flow matches the conditional well.
- **Autocorrelation time:** the largest tau over all 9 N parameters, in sweeps, and which parameter has it. A split
  R-hat close to 1 indicates that the halves of the chains agree; values clearly above 1 mean the chains have not
  mixed.
- **Joint MCMC ESS:** `n_post_samples / max tau`. This is the final efficiency figure of the multi-source pipeline.
  The comparison figure ([`plot.py`](plot.md)) shows per-source values `100 / max_k tau` instead, which are at least
  as large.

## How it works

### Target and prior

The prior is `priors.block_product_prior(z1's simulator spec, N)`: N independent copies of source 1's single-source
prior, with its min-of-N t_c density replaced by a plain uniform, and phi0/psi of every source marginalised. The
latent U (9 N) is standard normal, so the prior density in the latent is N(U; 0, I). The ordering t_c1 <= ... <= t_cN
is imposed as a constraint (zero weight otherwise). This is the run's ordered-simplex prior up to a constant. The
likelihood is that of `likelihood.py`, with the (phi0, psi) of every source as auxiliary variables, uniform on the
grid.

`theta_of(U)` maps latent rows to the training-frame z with `prior.forward`, converts to SSB (`to_ssb(., run.frame)`)
and returns a mask: outside the SSB box (`outside_box`), or t_c not non-decreasing **in the training frame**.

### 1. Block flows (`block_flows`)

For every missing source k:

1. **Proposal.** Once for all missing sources: `flows.qcflat_proposal(run.flows(), n_sims, seed + 31)` draws the
   qcflat proposal of every node flow (node k seeded `seed + 31 + 1009 (k-1)`), joined into the chain latent.
   The draws are mapped chain latent -> joint z (`run.prior.forward`) -> Gibbs latent (`prior.inverse`), giving u
   (n_sims, 9 N) and theta = `prior.forward(u)` (n_sims, 11 N) in the training frame.
2. **Simulations.** One-source simulations of source k only:
   `simulator.simulate_dataset(theta[:, 11k:11k+11], run.frame, x_obs, seed=seed + 100 k, n_components=64,
   n_basis=16384, batch=4096, ...)`. Each dataset is d = s(theta_k) + noise, with noise seed `1000 + seed + 100 k`.
   The projection is on a 64-component SVD basis of source k's clean signals.
3. **Training.** `flows.train_flow` of a fresh 512 x 6 `WhitenedFlow` on (u_k = u[:, 9k:9k+9], Summary(cx)), with
   torch seed `seed + 100 k` and the training settings of the refine recipe, except 400k steps / 20 min. The flow is
   saved as `block_<k+1>.pt`.

The block flow q_k(u_k | d) is the single-source posterior given one signal plus noise, amortised over d. Given the
other sources, the conditional of source k is exactly such a posterior for the data r_k = x - sum_{j != k} h_j.

### 2. Initial states

- `MarginalLogL(x_obs, 1, grid, k_outer=1, seed=seed, ...)` (`BL`) provides the single-source pieces `basis`,
  `logl_rows`, `sample_angles` and `signal`, and the device generator `BL.gen` used for all discrete draws.
- All of falcon's training-frame draws are mapped to the Gibbs latent U, and those outside the SSB box or the t_c
  order (the same mask as `theta_of`), or with a non-finite latent, are left out, with a log line giving the count.
  If none is left, the stage stops with `SystemExit`. `chains` rows of the remaining draws are then picked with
  `np.random.default_rng(seed)` (with replacement only if fewer remain than chains). When no draw is left out, the
  pick is the same as picking from all draws.
- The angles are initialised source by source: source k's (phi0, psi) is drawn from its grid conditional given the
  residual x - sum_{j<k} h_j. The later sources are still zero at that point.

### 3. Sweeps

For `it` in 0..sweeps-1 and every source k in order:

1. **Residual.** R = x - sum_{j != k} H_j (chains, D), with D = 17280, and the conditioning
   S = Summary(R V_k^T) (`cond`).
2. **Candidates.**
   - K - 1 fresh draws per chain from q_k(. | R) (`flows.sample_logq`, seed `seed + 7919 (it N + k + 1)`; the
     forward log q is discarded).
   - Candidate 0 is the current u_k.
   - log q_k of all K candidates is computed by **reverse** integration (`flows.logq_reverse`), so the current and
     fresh candidates are treated identically.
3. **Weights.** For each candidate j, the full latent is the current U with block k replaced, giving theta_j and the
   mask. In chunks of 32 chains:

       log w_j = log L(R | theta_k^(j)) - |u_k^(j)|^2 / 2 - log q_k(u_k^(j) | R),   log w_j = -inf if masked,

   where log L(R | theta) = logsumexp over the G x G grid of l(phi0, psi) - log G^2. Here
   l = sc <h(alpha), R> - sc |h(alpha)|^2 / 2 (`logl_rows`). The term -sc |R|^2 / 2 and the Gaussian
   normalisation are common to all candidates of a chain and are omitted.
4. **Refresh.** If `it < refresh` and at least one fresh candidate has finite weight, the current state's weight is
   set to -inf. This makes the move pure SIR among the fresh draws during early burn-in and pulls chains started in
   the tails into the bulk. It does not leave the target invariant, which is why `refresh <= burn` is enforced.
5. **Selection.** NaN and +inf weights are set to -inf (the candidate is dropped). If a chain then has no finite
   weight at all, the current state's weight is set to 0, so the chain keeps its state; this is counted in
   `stuck_updates` and logged. Index j is drawn with probability w_j / sum_i w_i
   (`torch.multinomial(softmax(log w))`). This is the i-SIR kernel. It leaves p(theta_k | R) invariant for any proposal that does not depend on the current
   theta_k. The flow only sets the efficiency.
6. **Angles.** Given the chosen theta_k, (phi0_k, psi_k) is drawn exactly from its grid conditional
   (`sample_angles`: phi0 index from the psi-marginal, then psi given phi0), and H_k = sum_j g_j(alpha) W_j is
   updated. Steps 5 and 6 together form a collapsed block update of (theta_k, alpha_k).
7. **Acceptance.** `acc[k, it]` is the fraction of chains with selected index != 0. During the refresh sweeps it is
   about 1 by construction.

After each sweep the SSB free columns of all chains are appended to the history, and one log line reports the
acceptance per source and the time per sweep.

### 4. Block IS ESS

For every source k and the first `n_states` chains (4; 2 in smoke):

- `n_is` draws (2000; 200 in smoke) from q_k(. | R_c) at that chain's final residual, with forward log q (seed
  `seed + 31 (k+1) + c`);
- weights log w = log L(R_c | theta) - |u|^2/2 - log q, -inf if masked;
- the result is `ess_pct = 100 ESS / n_is` and `khat`.

ESS here is the IS ESS (sum w)^2 / sum w^2.

### 5. Chain diagnostics

On the post-burn-in chain `post` = history[burn:] (P, C, 9 N), for every parameter p:

- **tau_p** = `report.autocorr_time(post[:, :, p])`. The ACF is computed per chain by FFT (after subtracting each
  chain's mean) and averaged over chains. Then tau = 1 + 2 sum (rho_k + rho_(k+1)) over successive pairs
  (k = 1, 3, 5, ...), stopping at the first non-positive pair (Geyer's initial positive sequence). The unit is sweeps.
- **R-hat_p** = `report.split_rhat`: each chain is split into two halves and
  R-hat = sqrt(((n-1)/n W + B/n) / W), with W the mean within-half variance and B = n var(half means).
- **Joint MCMC ESS** = P C / max_p tau_p, the max over the parameters with finite tau. tau is NaN for a parameter
  whose post-burn-in chains are constant (the ACF at lag 0 is 0). If tau is NaN for every parameter, `max_tau` and
  `joint_mcmc_ess` are NaN (`null` in `result.json`) and the summary says the autocorrelation time is undefined.
  The same holds for `max_rhat`; with one post-burn-in sweep the split R-hat is always undefined.

## API reference

### `block_recipe(smoke=False, n_sims=None, steps=None, minutes=None) -> dict`

Starts from `refine.recipe(smoke)`. If not smoke, it sets `n_sims = BLOCK_SIMS`, `steps = BLOCK_STEPS` and
`max_minutes = BLOCK_MINUTES`. Truthy `n_sims`, `steps` and `minutes` then override (also in smoke mode).

### `block_flows(run, prior, cfg, seed, out, reuse=None) -> (blocks, pinfo)`

Loads or trains the N block flows (see "How it works"). It returns a list of N dicts `{flow, summ, V (float64 on
DEV), info}` and the proposal info. Side effect: it writes `block_<k>.pt` for every trained source.

### `cond(block, R_) -> Tensor`

Residuals (m, D) float64 -> the block flow's conditioning `summ((R_ @ V.T).float())` (m, 64), under `no_grad`.

### `gibbs(run_dir, out=None, *, chains, K, sweeps, burn, refresh, grid, ode_steps, seed, smoke=False, n_sims=None, train_steps=None, train_minutes=None, reuse_flows=None) -> Path`

The whole stage. It returns the output folder. It raises `SystemExit` for single-source runs, unless
0 <= `burn` < `sweeps`, `chains` >= 1 and `K` >= 2, for a missing `reuse_flows` folder, and when no falcon draw is a
valid initial state. All keyword arguments
except the last five are required (the CLI fills them from `DEFAULTS`).

Inner function `theta_of(U)`: latent (m, 9 N) -> (SSB z (m, 11 N), mask (m,)).

### `_block(flow, summ, V, info) -> dict`

Moves a flow and its summary to `DEV` in eval mode, and V to a float64 tensor.

### `main(argv=None)`

The CLI, with the smoke caps.

## Constants, seeds and environment variables

- `DEFAULTS = dict(chains=512, K=8, sweeps=120, burn=20, refresh=10, grid=5760, ode_steps=64, seed=20261209)`.
- `BLOCK_SIMS, BLOCK_STEPS, BLOCK_MINUTES = 1_000_000, 400_000, 20`.
- Other block recipe values come from `refine.RECIPE`: batch 4096, SVD basis from 16384 sims, 64 components,
  network 512 x 6 (time_dim 32), lr 3e-4, betas (0.9, 0.9), batch 1024, clip 1.0, EMA 0.999.
- Smoke: refine's smoke sizes (12288 sims, basis 4096, 300 steps, 2 min), with chains <= 32, K <= 4, sweeps <= 4,
  burn = refresh = 1, and block IS ESS with 200 draws at 2 states.

Seeds (s = `--seed`, default 20261209):

| use | seed |
|---|---|
| qcflat proposal, node k (1-based); pass j of `sample_flow` adds 1000 j | s + 31 + 1009 (k-1) |
| block k simulations: `simulate_dataset(seed=s + 100 (k-1))`, noise seed | 1000 + s + 100 (k-1) |
| block k flow training | s + 100 (k-1) |
| choice of initial falcon draws (`np.random.default_rng`) | s |
| `BL.gen` (multinomial selection, angle draws) | s |
| fresh candidates of sweep `it`, source index k0 (0-based) | s + 7919 (it N + k0 + 1) |
| block IS ESS draws, source index k0, state c | s + 31 (k0 + 1) + c |

Environment variables that act on this stage: `REFINE_SIM_CHUNK`, `REFINE_EIGH_CPU` (`simulator.simulate_dataset`),
`REFINE_FAST_GRAPH` (`flows.train_flow`); see [`refine.md`](refine.md). `LOCAL_12GB=1` sets the first two.

## Pitfalls

- **`--burn` limits `--refresh`.** `refresh` is silently capped at `burn`, so `--burn 5` also shortens the refresh
  phase to 5 sweeps.
- **`sweeps` must exceed `burn`.** Otherwise the post-burn-in chain is empty; the stage stops at the start with
  `SystemExit`.
- **The block IS ESS uses the first min(`n_states`, chains) chains** (4; 2 in smoke).
- **The order check is in the training frame.** It is checked on the training-frame t_c (L-frame by default),
  consistent with how the configs order sources. The box check is on SSB values.
- **Initial states are filtered.** falcon draws outside the SSB box or the t_c order are not used as initial states.
  If many are left out (see the log line), falcon's posterior leaks out of the prior box, which is worth a look.
  Results of earlier runs whose chains started outside are not reproduced bit for bit.
- **Stuck updates.** A non-zero `stuck_updates` means that some update had no finite weight, not even the current
  state's. The chain then stays where it is. Before this guard such an update crashed in `torch.multinomial`.
- **phi0 and psi are not saved.** `z_ssb` holds zeros in the phi0 and psi columns. The angles are auxiliary and are
  not stored. `reconstruction.py` redraws them from their grid conditional.
- **The `samples` ordering is sweep-major.** Consecutive rows of `samples` come from different chains of the same
  sweep. To get chains, use `chain` (sweeps, chains, 9 N) or reshape `samples` to (P, C, 9 N).
- **`--reuse-flows` does not copy.** A folder that does not exist stops the stage (it is not silently ignored). The flows are loaded from the other folder and not copied, so a later rerun
  without `--reuse-flows` retrains them. The reused flows are also not checked against the current recipe or data
  set. Their SVD basis `V` and summary come from the checkpoint, so they are self-consistent, but they were trained
  on a proposal around another run's falcon posterior.
- **Changing the block recipe does not retrain.** Existing `block_<k>.pt` files in the output folder are loaded.
  Delete them to retrain.
- **Cost.** Every update computes exact-divergence log q for chains x K rows with RK4 (9 autograd passes per
  stage). This, and the 5760^2 grid per candidate, dominate the time per sweep.
