# `priors.py`

The priors of the estimator nodes and the joint views of them. A prior maps a standard-normal latent `u` (the space
the falcon flows live in) to the 11-column parameter vector `z` of [`coordinates.py`](coordinates.md). The density
of the prior in that latent is N(u; 0, I), and every importance weight in the project uses that density. The module
holds three things:

- `MinUniformProduct`, a falcon `Product` in which selected columns follow the minimum of m i.i.d. uniforms. It is
  the `_target_` of the node priors `z1 .. z(N-1)` in `config_2src.yml` and `config_3src.yml`.
- `ChainPrior`, which joins the node priors of an N-source run into one map between the joint latent `(9 N)` and the
  joint `(rows, 11 N)` z with absolute, ordered merger times. [`run.py`](run.md) builds it as `Run.prior`.
- `block_product_prior`, the prior the Gibbs sampler (`gibbs.py`) moves in.

From this repository it imports only `coordinates` (`chain_to_joint`, `joint_to_chain`, `N_COLS`, `TC_RANGE`). From
falcon it imports `falcon.priors.Product`. falcon itself loads `MinUniformProduct` during training through the
config's `paths.imports: [./src]`.

## Usage

The configs use it like this (`config_3src.yml`, node `z1`):

```yaml
simulator:
  _target_: priors.MinUniformProduct
  hypercube_range: [-2.0, 2.0]
  min_of: [[5, 3]]          # column 5 (t_c1) = min of 3 uniforms on [-6 h, +6 h]
  marginalize: [4, 8]       # phi0, psi
  priors: [[uniform, 5.0, 7.0], ...]   # the 11 columns
```

In Python:

```python
import torch, yaml
import priors as P

graph = yaml.safe_load(open("config_3src.yml"))["graph"]
node_priors = [P.from_spec(graph[n]["simulator"])[0] for n in ("z1", "z2", "z3")]
# -> [MinUniformProduct (min_of [5, 3]), MinUniformProduct (min_of [5, 2]), falcon Product]

cp = P.ChainPrior(node_priors)                  # tc_range defaults to coordinates.TC_RANGE
u = torch.randn(1000, cp.param_dim, dtype=torch.float64)    # param_dim = 27
z = cp.forward(u)                                # (1000, 33) float64 tensor, t_c1 <= t_c2 <= t_c3
u_back = cp.inverse(z)                           # (1000, 27); equals u in the free columns

gibbs_prior = P.block_product_prior(graph["z1"]["simulator"], 3)   # falcon Product, param_dim 27
box = P.bounds_of(graph["z1"]["simulator"])      # (11, 2) array of [lo, hi]
```

There is no command line.

## Inputs and outputs

- **Latent** `u`: `(..., d)` torch tensor (anything `torch.as_tensor` accepts for `ChainPrior`). `d = 9` per source
  (11 columns minus the marginalised phi0 and psi). `mode="standard_normal"` (the default of `ChainPrior`, and the
  mode every caller in this repo uses) treats `u` as N(0, I); `mode="hypercube"` treats it as uniform on
  `hypercube_range`.
- **Parameters** `z`: `(..., 11)` per node, `(rows, 11 N)` for `ChainPrior`. Column order and units are those of
  [`coordinates.py`](coordinates.md): log10_Mc, eta, log10_DL [Mpc], cos_iota, phi0, t_c [Julian yr from `TC_ABS`],
  lambda, sin_beta, psi, a1, a2. The frame of columns 5-8 is the frame the run was trained in (L-frame by default).
  The priors do not know about frames. They act on numbers.
- **Node layout.** In node `z1` column 5 is the absolute `t_c1`. In node `zk` (k > 1) column 5 is `v_k` in [0, 1].
  `ChainPrior` returns the joint layout with absolute `t_ck` in every column 5.
- **dtypes.** `MinUniformProduct` returns what falcon's `Product` returns (the input dtype; `simulate_batch` gives
  a float64 NumPy array). `ChainPrior.forward` always returns a float64 tensor (it goes through NumPy).
- **Files.** None. `from_spec` reads a config dict.

## How it works

### The min-of-uniforms column

For a column with prior `uniform [lo, hi]` and multiplicity m, let `y = (t - lo) / (hi - lo)`. The minimum of m
i.i.d. U(0, 1) variables has CDF `1 - (1 - y)^m` and density

    p(t) = m (1 - y)^(m-1) / (hi - lo).

`MinUniformProduct` builds this on top of falcon's `Product`:

1. `Product.forward(u, mode)` maps the latent to the uniform column `t = lo + (hi - lo) y`, with `y ~ U(0, 1)` (in
   `standard_normal` mode, `y = Phi(u)` through the normal CDF).
2. `_warp` replaces y by the inverse CDF of the minimum, `y' = 1 - (1 - y)^(1/m)`, and writes `lo + (hi - lo) y'`.
3. `inverse` first undoes the warp, `y = 1 - (1 - y')^m`, then calls `Product.inverse`.

`y` is clamped to [0, 1] before the warp. Columns with `m = 1` are left unchanged. `simulate_batch` draws from
`Product.simulate_batch` and warps the result. The other columns, including the marginalised phi0 and psi, behave
exactly as in `Product`.

### Why the joint prior is the ordered simplex

An N-source run has one estimator node per source. falcon requires the prior of each estimator node to be
independent of the others, but the sources must be ordered by merger time, or the posterior would have N!
label-switched copies. The configs reconcile the two with sequential order statistics:

    node z1:  t_c1 ~ min of N uniforms on [lo, hi]           MinUniformProduct, min_of [[5, N]]
    node zk:  v_k  ~ min of (N - k + 1) uniforms on [0, 1]   MinUniformProduct, min_of [[5, N - k + 1]]
                                                             (the last node, m = 1, is a plain Product)
    t_ck = t_c(k-1) + v_k (hi - t_c(k-1))                    coordinates.chain_to_joint

Draw N i.i.d. uniform merger times on [lo, hi] and sort them. The earliest is the minimum of N uniforms. Given
t_c(k-1), the N - k + 1 later times are i.i.d. uniform on [t_c(k-1), hi], and t_ck is their minimum. Written with
`v_k = (t_ck - t_c(k-1)) / (hi - t_c(k-1))`, that minimum is the min of N - k + 1 uniforms on [0, 1], independent
of t_c(k-1). Multiplying the conditionals,

    p(t_c1) = N (hi - t_c1)^(N-1) / (hi - lo)^N
    p(t_ck | t_c(k-1)) = (N - k + 1) (hi - t_ck)^(N-k) / (hi - t_c(k-1))^(N-k+1)

and the product telescopes to

    p(t_c1, ..., t_cN) = N! / (hi - lo)^N    on    lo <= t_c1 <= ... <= t_cN <= hi,

the uniform density on the ordered simplex. It is the distribution of N sorted i.i.d. uniform merger times, and so
the same prior as an unordered uniform prior with the labels fixed by time. Each node's own prior (in `v_k`) does
not depend on any other node.

### `ChainPrior`

The joint latent is `u = [u_1 | ... | u_N]`, the concatenation of the node latents. Since each node prior maps its
own N(0, I) latent, N(u; 0, I) is still the joint prior density in the latent.

- `forward(u)`: node prior k maps `u[..., 9(k-1):9k]` to its 11-column block; the blocks go through
  `coordinates.chain_to_joint(blocks, tc_range)`, which turns `v_k` into absolute `t_ck` (it clips `v_k` to [0, 1]).
- `inverse(z)`: `coordinates.joint_to_chain` recovers `t_c1` and the `v_k`, then each node prior inverts its block.
  The results are concatenated along the last axis.

### `block_product_prior`

The Gibbs sampler moves the sources one at a time, so it uses a product prior in which every source has the
single-source latent. `block_product_prior(spec, N)` takes the `priors` list of a node spec (source 1's, `z1`), and
builds a falcon `Product` of N copies of it. Columns 4 and 8 of every source (`4 + 11 k`, `8 + 11 k`) are
marginalised. Because a plain `Product` is built, the `min_of` entry of the spec is ignored: each t_c is uniform on
the box. `gibbs.py` assigns zero weight to states whose t_c are out of order, so the prior it samples is the
product prior restricted to `t_c1 <= ... <= t_cN`, which equals the ordered-simplex prior up to the constant N!.

## API reference

### `class MinUniformProduct(Product)`

```python
MinUniformProduct(priors=[], hypercube_range=[-2, 2], marginalize=None, min_of=())
```

A falcon `Product` whose listed columns follow the minimum of m i.i.d. uniforms.

- `priors`, `hypercube_range`, `marginalize`: as for `falcon.priors.Product`. Each `priors` entry is
  `[type, p1, p2]`, e.g. `["uniform", lo, hi]`.
- `min_of`: list of `[col, m]` pairs. Validation in `__init__` raises `ValueError` if `col` is out of range, appears
  twice, is not free (fixed or marginalised), its prior is not `'uniform'`, `m < 1`, or `hi <= lo`.
- Attribute `min_of`: list of `(col, m, lo, hi)` tuples after validation.

Methods:

- `forward(z, mode="hypercube")`: `Product.forward`, then the warp. Latent `(..., param_dim)` -> `(..., 11)`.
- `inverse(x, mode="hypercube")`: inverse warp on `torch.as_tensor(x)`, then `Product.inverse`.
- `simulate_batch(batch_size)`: prior draws, `(batch_size, 11)` float64 NumPy array.
- `_warp(x, inverse=False)`: works on a clone of `x`. Applies `y -> 1 - (1 - y)^(1/m)` (forward) or
  `y -> 1 - (1 - y)^m` (inverse) to each listed column with m > 1.

### `from_spec(spec: dict) -> (prior, kwargs)`

Instantiates a prior from a config entry `graph.<node>.simulator` (a dict with `_target_` and keyword arguments).
Returns the prior and the keyword dict without `_target_`. Targets whose module is `priors` or `ordered_prior` (the
name used by older runs) resolve to classes of this module. Any other target is imported with `importlib`, e.g.
`falcon.priors.Product`.

### `bounds_of(spec: dict) -> np.ndarray`

The `(columns, 2)` float array of `[p1, p2]` of every entry of `spec["priors"]`, i.e. `[lo, hi]` for uniform
entries. [`run.py`](run.md) uses it for `Run.bounds`.

### `class ChainPrior`

```python
ChainPrior(priors, tc_range=coordinates.TC_RANGE)
```

The joint view of a multi-source run with nodes z1..zN.

- `priors`: the node priors in source order (as `from_spec` returns them).
- `tc_range`: `(lo, hi)` of the absolute merger time, in Julian years. It must match the `t_c1` range of node z1
  and the `tc_range` of the `s` node. `Run.prior` passes `Run.tc_range`.
- Attributes: `priors` (list), `dims` (each node's `param_dim`, 9 in the configs), `tc_range` (tuple of floats).
- `param_dim` (property): `sum(dims)`, 9 N.
- `forward(u, mode="standard_normal") -> torch.Tensor`: `(rows, 9 N)` -> `(rows, 11 N)` float64, ordered absolute t_c.
- `inverse(x, mode="standard_normal") -> torch.Tensor`: `(rows, 11 N)` -> `(rows, 9 N)`. Raises `ValueError` (from
  `joint_to_chain`) if a row's t_c are not non-decreasing.

### `block_product_prior(node_spec: dict, n_sources: int) -> Product`

The Gibbs prior: N copies of `node_spec["priors"]` side by side (11 N columns), phi0 and psi of every source
marginalised, `hypercube_range` from the spec (default `[-2.0, 2.0]`). Raises `ValueError` if the spec does not have
`coordinates.N_COLS = 11` columns. `param_dim` is 9 N.

## Constants, seeds and environment variables

- No module constants of its own. `ChainPrior` defaults to `coordinates.TC_RANGE` = (-6 h, +6 h) in Julian years.
- No seeds. Random draws (`simulate_batch`, and the marginalised phi0 and psi columns of every `forward`) use torch's
  global RNG, as in falcon's `Product`.
- No environment variables.

## Pitfalls

- **`forward` is random in phi0 and psi.** Columns 4 and 8 are marginalised: falcon's `Product.forward` fills them
  with fresh prior draws on every call. Two calls with the same `u` agree only in the 9 free columns. Code that needs
  the angles must draw them elsewhere (the likelihood marginalises them; `gibbs.py` and `reconstruction.py` draw
  them from their grid conditional).
- **Latent density, not z density.** N(u; 0, I) is the prior density with respect to the latent. An importance
  weight computed in z coordinates would need the Jacobian of the map, which the code never forms. Keep weights
  in the latent.
- **Node priors must agree.** `block_product_prior` copies source 1's spec for every source. This is right for the
  shipped configs, where all nodes share the same priors apart from column 5. If you give the nodes different
  priors, the Gibbs prior will not match the training prior.
- **Ranges must agree.** `ChainPrior.tc_range`, the `t_c1` range of node z1, and `graph.s.simulator.tc_range` must
  be identical. Nothing checks this.
- **Ordering.** `ChainPrior.inverse` raises on unordered rows. `chain_to_joint` clips `v_k` to [0, 1], so `forward`
  never produces unordered rows.
- **`bounds_of` assumes two parameters per entry.** It reads `p[1:3]` of every entry, so a `fixed` entry (one
  parameter) breaks it.
- **Hypercube mode.** The warp works in either mode, but every caller in this repository uses
  `mode="standard_normal"`. `MinUniformProduct`'s own default is `"hypercube"` (inherited from falcon), while
  `ChainPrior` defaults to `"standard_normal"`. Pass the mode explicitly when calling a node prior.
