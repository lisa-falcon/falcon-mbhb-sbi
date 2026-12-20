# `priors.py`

The priors of the project beyond falcon's own `Product`:

- `OrderedTc`, the top-level `constraint:` of the multi-source configs, which labels the sources by merger order;
- `ChainPrior`, the joint prior of an N-source run (built by [`run.py`](run.md) as `Run.prior`);
- `block_product_prior`, the prior the Gibbs sampler (`gibbs.py`) moves in;
- `from_spec`, `bounds_of`: a prior and its box from a config entry.

A prior maps a standard-normal latent `u` (the space of the falcon flows) to the 11-column `z` of
[`coordinates.py`](coordinates.md). The prior density in that latent is N(u; 0, I), and every importance weight in
the project uses it.

## How it is used

Every node of the configs has the plain single-source prior (a falcon `Product`; column 5 = this source's t_c,
uniform on ±6 h), and the multi-source configs add the constraint:

```yaml
constraint:
  _target_: priors.OrderedTc
  nodes: [z1, z2, z3]
  column: 5
```

falcon finds `OrderedTc` through `paths.imports: [./src]`. In Python:

```python
import torch, yaml
import priors as P

cfg = yaml.safe_load(open("config_3src.yml"))
graph = cfg["graph"]
node_priors = [P.from_spec(graph[n]["simulator"])[0] for n in ("z1", "z2", "z3")]

cp = P.ChainPrior(node_priors, tc_param="absolute")        # joint prior of the 3 nodes
u = torch.randn(1000, cp.param_dim, dtype=torch.float64)    # param_dim = 27
z = cp.forward(u)                                           # (1000, 33) float64; t_c not yet ordered

con = P.OrderedTc(**{k: v for k, v in cfg["constraint"].items() if k != "_target_"})
keep = con({n: z[:, 11 * k:11 * (k + 1)].numpy() for k, n in enumerate(con.nodes)})   # (1000,) bool

gibbs_prior = P.block_product_prior(graph["z1"]["simulator"], 3)   # falcon Product, param_dim 27
box = P.bounds_of(graph["z1"]["simulator"])                         # (11, 2) [lo, hi]
```

## How it works

**Ordered-simplex prior.** An N-source run has one estimator node per source, and falcon needs each node's prior to
be independent of the others. The sources must still be labelled, or the posterior would have N! label-switched
copies. So:

- every node prior is the single-source prior, with t_ck uniform on [lo, hi] = [-6 h, +6 h];
- `OrderedTc` keeps only draws with t_c1 <= ... <= t_cN. falcon applies it to the prior, proposal and posterior
  draws, before anything is simulated.

The training prior of the merger times is therefore uniform on the ordered simplex,
`p(t_c1, ..., t_cN) = N! / (hi - lo)^N` on `lo <= t_c1 <= ... <= t_cN <= hi`. Each node keeps its own absolute t_ck,
so each node flow learns the marginal posterior of its own source. The joint posterior with all cross-source
correlations comes from the Gibbs stage. The order is checked in the training frame (L-frame by default).

**`ChainPrior`.** The joint latent is the concatenation of the node latents, `u = [u_1 | ... | u_N]` (9 columns
each). `forward` maps each block with its node prior and joins the 11-column blocks; `inverse` does the reverse.
It does not enforce the order: callers mask unordered rows with `coordinates.tc_ordered` (`Run.falcon_draws`).

**`block_product_prior`.** N copies of source 1's single-source prior side by side, with phi0 and psi of every source
marginalised. `gibbs.py` gives zero weight to states out of t_c order, so it samples the same ordered-simplex prior.

## Main classes and functions

- `OrderedTc(nodes, column=5)`: callable on `{node: (n, 11) values}`, returns the `(n,)` mask of ordered rows.
- `ChainPrior(priors, tc_range=TC_RANGE, tc_param)`: `param_dim` (9 N), `forward(u)`, `inverse(z)` (both in
  `mode="standard_normal"` by default). Pass `tc_param="absolute"` (the configs' `graph.s.simulator.tc_param`).
- `block_product_prior(node_spec, n_sources)`: the Gibbs prior, a falcon `Product` with `param_dim` 9 N.
- `from_spec(spec)`: `(prior, kwargs)` from a `graph.<node>.simulator` entry (`_target_` + arguments).
- `bounds_of(spec)`: the `(columns, 2)` box `[p1, p2]` of every `priors` entry.

## Pitfalls

- **`forward` is random in phi0 and psi.** Columns 4 and 8 are marginalised, so falcon's `Product.forward` fills
  them with fresh prior draws on every call; only the 9 free columns are a function of `u`.
- **Keep weights in the latent.** N(u; 0, I) is the prior density of `u`, not of `z`.
- **The node priors must agree.** `block_product_prior` copies source 1's spec for every source, and the t_c range
  of every node must equal `graph.s.simulator.tc_range`. Nothing checks this.
- **Pass the mode explicitly to node priors.** falcon's `Product` defaults to `mode="hypercube"`; this project uses
  `"standard_normal"` everywhere.
- **`bounds_of` expects two numbers per entry** (`[uniform, lo, hi]`); a `fixed` entry breaks it.
