"""Priors: falcon's t_c order constraint of the multi-source configs, and the joint view of a run.

Every prior maps a standard-normal latent u (the space the falcon flows live in) to the 11-column parameters z of
coordinates.py; N(u; 0, I) is the prior density in the latent, which is what the importance weights use.

Multi-source runs ("distributed": one estimator node per source) label the sources by t_c order; the joint prior of
(t_c1 .. t_cN) is uniform on the ordered simplex lo <= t_c1 <= ... <= t_cN <= hi. Every node prior is the plain
single-source Product (t_ck uniform on [lo, hi]) and the order is the falcon latent constraint ``OrderedTc`` (draws
out of order are dropped before simulation), so each node learns the marginal posterior of its own t_ck.

``JointPrior`` joins the node priors into the joint latent [u_1 | ... | u_N] <-> joint (rows, 11 N) z, and
``block_product_prior`` is the prior the Gibbs sampler moves in: N independent copies of source 1's single-source
prior, restricted to t_c1 <= ... <= t_cN (the same ordered-simplex prior up to a constant).
"""
from __future__ import annotations

import importlib

import numpy as np
import torch
from falcon.priors import Product

import coordinates as C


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
    if mod == "priors":                            # classes of this module
        return globals()[cls](**pz), pz
    return getattr(importlib.import_module(mod), cls)(**pz), pz


def bounds_of(spec: dict) -> np.ndarray:
    """(columns, 2) box of a Product-style prior spec."""
    return np.array([list(map(float, p[1:3])) for p in spec["priors"]], float)


class JointPrior:
    """The joint (9 N-dim latent <-> (rows, 11 N) z) view of a multi-source run with nodes z1..zN.

    Latent u = [u_1 | ... | u_N], each node's own N(0, I) latent, so N(u; 0, I) is still the prior of u.
    forward(): each node prior maps its block, then blocks_to_joint concatenates them; inverse() undoes it. The t_c
    order is not enforced here (callers mask unordered rows: coordinates.tc_ordered).
    """

    def __init__(self, priors):
        self.priors = list(priors)
        self.dims = [p.param_dim for p in self.priors]

    @property
    def param_dim(self):
        return sum(self.dims)

    def forward(self, u, mode="standard_normal"):
        u = torch.as_tensor(u)
        blocks, i = [], 0
        for p, d in zip(self.priors, self.dims):
            blocks.append(np.asarray(p.forward(u[..., i:i + d], mode=mode), dtype=np.float64))
            i += d
        return torch.as_tensor(C.blocks_to_joint(blocks))

    def inverse(self, x, mode="standard_normal"):
        blocks = C.joint_to_blocks(x)
        return torch.cat([torch.as_tensor(p.inverse(torch.as_tensor(b), mode=mode))
                          for p, b in zip(self.priors, blocks)], -1)


def block_product_prior(node_spec: dict, n_sources: int) -> Product:
    """N independent copies of a one-source prior spec (source 1's node), in the joint layout with phi0/psi of every
    source marginalised: the Gibbs sampler's prior."""
    one = [list(q) for q in node_spec["priors"]]
    if len(one) != C.N_COLS:
        raise ValueError(f"node prior has {len(one)} columns, expected {C.N_COLS}")
    return Product(priors=one * n_sources, marginalize=[c + C.N_COLS * k for k in range(n_sources) for c in (4, 8)],
                   hypercube_range=node_spec.get("hypercube_range", [-2.0, 2.0]))

