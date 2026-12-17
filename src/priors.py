"""Priors: falcon's Product, the min-of-uniforms prior of the multi-source nodes, and the joint view of a run.

Every prior maps a standard-normal latent u (the space the falcon flows live in) to the 11-column parameters z of
coordinates.py; N(u; 0, I) is the prior density in the latent, which is what the importance weights use.

Multi-source runs ("distributed": one estimator node per source) label the sources by t_c order; the joint prior of
(t_c1 .. t_cN) is uniform on the ordered simplex lo <= t_c1 <= ... <= t_cN <= hi. Two parameterisations
(graph.s.simulator.tc_param, coordinates.py):
  absolute (current configs): every node prior is the plain single-source Product (t_ck uniform on [lo, hi]) and the
      order is the falcon latent constraint ``OrderedTc`` (draws out of order are dropped before simulation). The
      nodes' variables are not coupled, so each node learns the marginal posterior of its own t_ck.
  chain (older runs):
    node z1:  t_c1 ~ min of N uniforms on [lo, hi]                       (MinUniformProduct, m = N)
    node zk:  v_k  ~ min of (N - k + 1) uniforms on [0, 1]               (MinUniformProduct; m = 1 is Product)
    t_ck = t_c(k-1) + v_k (hi - t_c(k-1))                                (coordinates.chain_to_joint)
  Every node prior is independent, but v_k is a function of t_ck AND t_c(k-1): the product of the node marginals
  (falcon's posterior draws) loses the strong t_c(k-1)-v_k posterior correlation and rebuilds t_ck too broad.

``ChainPrior`` joins the node priors (either parameterisation) into the joint latent [u_1 | ... | u_N] <-> joint (rows, 11 N) z, and
``block_product_prior`` is the prior the Gibbs sampler moves in: N independent copies of source 1's single-source
prior (t_c uniform), restricted to t_c1 <= ... <= t_cN (the same ordered-simplex prior up to a constant).
"""
from __future__ import annotations

import importlib

import numpy as np
import torch
from falcon.priors import Product

import coordinates as C


class MinUniformProduct(Product):
    """Product whose listed columns follow the minimum of m i.i.d. uniforms.

        MinUniformProduct(priors=[...], min_of=[[5, 2]], marginalize=[...], hypercube_range=[-2, 2])

    Each [col, m]: column col must be a free 'uniform' [lo, hi]; its density becomes m (1 - y)^(m-1) / (hi - lo),
    y = (t - lo) / (hi - lo). Latent: Product's uniform transform gives y ~ U(0, 1), then y' = 1 - (1 - y)^(1/m)
    (inverse CDF of the minimum); inverse() uses y = 1 - (1 - y')^m.
    """

    def __init__(self, priors=[], hypercube_range=[-2, 2], marginalize=None, min_of=()):
        super().__init__(priors=priors, hypercube_range=hypercube_range, marginalize=marginalize)
        self.min_of, used = [], set()
        for entry in min_of or ():
            col, m = int(entry[0]), int(entry[1])
            if not 0 <= col < len(priors):
                raise ValueError(f"min_of column {col} out of range [0, {len(priors)})")
            if col in used:
                raise ValueError(f"min_of: column {col} appears twice")
            if col not in self._free_indices:
                raise ValueError(f"min_of: column {col} must be free (not fixed / marginalised)")
            if priors[col][0] != "uniform":
                raise ValueError(f"min_of: column {col} must be 'uniform', got {priors[col][0]!r}")
            if m < 1:
                raise ValueError(f"min_of: column {col} needs m >= 1, got {m}")
            lo, hi = float(priors[col][1]), float(priors[col][2])
            if not hi > lo:
                raise ValueError(f"min_of: column {col} has an empty range [{lo}, {hi}]")
            used.add(col)
            self.min_of.append((col, m, lo, hi))

    def _warp(self, x, inverse=False):
        x = x.clone()
        for col, m, lo, hi in self.min_of:
            if m == 1:
                continue
            L = hi - lo
            y = ((x[..., col] - lo) / L).clamp(0.0, 1.0)
            y = 1.0 - (1.0 - y) ** m if inverse else 1.0 - (1.0 - y) ** (1.0 / m)
            x[..., col] = lo + L * y
        return x

    def forward(self, z, mode="hypercube"):
        return self._warp(super().forward(z, mode=mode))

    def inverse(self, x, mode="hypercube"):
        return super().inverse(self._warp(torch.as_tensor(x), inverse=True), mode=mode)

    def simulate_batch(self, batch_size):
        return self._warp(torch.as_tensor(super().simulate_batch(batch_size))).numpy()


class OrderedTc:
    """falcon latent constraint (top-level ``constraint:`` of a config): keep t_c(node 1) <= ... <= t_c(node N).

        constraint: {_target_: priors.OrderedTc, nodes: [z1, z2, z3], column: 5}

    Called by falcon's driver with {node: values (n, 11)}; returns the (n,) mask of ordered rows.
    """

    def __init__(self, nodes, column: int = C.TC_COL):
        self.nodes = [str(n) for n in nodes]
        if len(self.nodes) < 2:
            raise ValueError("OrderedTc needs at least two nodes")
        self.column = int(column)

    def __call__(self, values: dict) -> np.ndarray:
        tc = np.stack([np.asarray(values[n], dtype=np.float64).reshape(len(values[n]), -1)[:, self.column]
                       for n in self.nodes], axis=1)
        return (np.diff(tc, axis=1) >= 0).all(1)


def from_spec(spec: dict):
    """A prior from its config entry (graph.<node>.simulator: _target_ + arguments) -> (prior, arguments)."""
    pz = dict(spec)
    target = pz.pop("_target_")
    mod, _, cls = target.rpartition(".")
    if mod in ("ordered_prior", "priors"):         # old runs: ordered_prior.MinUniformProduct
        return globals()[cls](**pz), pz
    return getattr(importlib.import_module(mod), cls)(**pz), pz


def bounds_of(spec: dict) -> np.ndarray:
    """(columns, 2) box of a Product-style prior spec."""
    return np.array([list(map(float, p[1:3])) for p in spec["priors"]], float)


class ChainPrior:
    """The joint (9 N-dim latent <-> (rows, 11 N) z) view of a multi-source run with nodes z1..zN.

    Latent u = [u_1 | ... | u_N], each node's own N(0, I) latent, so N(u; 0, I) is still the prior of u.
    forward(): each node prior maps its block, then blocks_to_joint gives absolute t_c; inverse() undoes it. With
    tc_param "absolute" the t_c order is not enforced here (callers mask unordered rows: coordinates.tc_ordered).
    """

    def __init__(self, priors, tc_range=C.TC_RANGE, tc_param: str = "chain"):
        self.priors = list(priors)
        self.dims = [p.param_dim for p in self.priors]
        self.tc_range = tuple(float(v) for v in tc_range)
        self.tc_param = str(tc_param)

    @property
    def param_dim(self):
        return sum(self.dims)

    def forward(self, u, mode="standard_normal"):
        u = torch.as_tensor(u)
        blocks, i = [], 0
        for p, d in zip(self.priors, self.dims):
            blocks.append(np.asarray(p.forward(u[..., i:i + d], mode=mode), dtype=np.float64))
            i += d
        return torch.as_tensor(C.blocks_to_joint(blocks, self.tc_param, self.tc_range))

    def inverse(self, x, mode="standard_normal"):
        blocks = C.joint_to_blocks(np.asarray(x, dtype=np.float64), self.tc_param, self.tc_range)
        return torch.cat([torch.as_tensor(p.inverse(torch.as_tensor(b), mode=mode))
                          for p, b in zip(self.priors, blocks)], -1)


def block_product_prior(node_spec: dict, n_sources: int) -> Product:
    """N independent copies of a one-source prior spec (source 1's node, with its min-of-N t_c replaced by the plain
    uniform), in the joint layout with phi0/psi of every source marginalised: the Gibbs sampler's prior."""
    one = [list(q) for q in node_spec["priors"]]
    if len(one) != C.N_COLS:
        raise ValueError(f"node prior has {len(one)} columns, expected {C.N_COLS}")
    return Product(priors=one * n_sources, marginalize=[c + C.N_COLS * k for k in range(n_sources) for c in (4, 8)],
                   hypercube_range=node_spec.get("hypercube_range", [-2.0, 2.0]))

