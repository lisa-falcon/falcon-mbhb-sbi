"""priors.py: the node priors, the OrderedTc constraint and the joint prior of the multi-source configs."""
import numpy as np
import pytest
import torch
import yaml

import coordinates as C
import priors
from conftest import REPO


def _node_priors(name):
    graph = yaml.safe_load((REPO / name).read_text())["graph"]
    nodes = sorted((n for n, v in graph.items() if isinstance(v, dict) and v.get("estimator")), key=lambda n: (len(n), n))
    return [priors.from_spec(graph[n]["simulator"])[0] for n in nodes]


def _graph(name):
    return yaml.safe_load((REPO / name).read_text())


def _check_ordered_uniform(tc, n):
    lo, hi = C.TC_RANGE
    assert np.all(np.diff(tc, axis=1) >= 0) and tc.min() >= lo and tc.max() <= hi
    # ordered uniforms on [lo, hi]: E[t_(k)] = lo + (hi - lo) k / (N + 1)
    expect = lo + (hi - lo) * np.arange(1, n + 1) / (n + 1)
    assert np.allclose(tc.mean(0), expect, atol=0.01 * (hi - lo))


@pytest.mark.parametrize("name,n", [("config_2src.yml", 2), ("config_3src.yml", 3)])
def test_absolute_prior_with_constraint(name, n):
    """Plain node priors + falcon's OrderedTc constraint = uniform on the ordered simplex."""
    cfg = _graph(name)
    assert cfg["graph"]["s"]["simulator"]["tc_param"] == "absolute"
    con = priors.OrderedTc(**{k: v for k, v in cfg["constraint"].items() if k != "_target_"})
    node_priors = _node_priors(name)
    cp = priors.JointPrior(node_priors)
    assert cp.param_dim == 9 * n
    torch.manual_seed(1)
    u = torch.randn(300_000, cp.param_dim, dtype=torch.float64)
    z = cp.forward(u).numpy()
    assert z.shape == (len(u), 11 * n)
    keep = con({node: z[:, 11 * k:11 * k + 11] for k, node in enumerate(con.nodes)})
    assert np.array_equal(keep, C.tc_ordered(z))
    assert abs(keep.mean() - 1 / np.prod(np.arange(1, n + 1))) < 0.01        # 1 / N! of the product prior
    _check_ordered_uniform(z[keep][:, [11 * k + C.TC_COL for k in range(n)]], n)
    back = cp.inverse(z[:2000]).numpy()
    assert np.allclose(back, u[:2000].numpy(), atol=1e-5)


def test_block_product_prior():
    spec = yaml.safe_load((REPO / "config_3src.yml").read_text())["graph"]["z1"]["simulator"]
    p = priors.block_product_prior(spec, 3)
    assert p.param_dim == 27
