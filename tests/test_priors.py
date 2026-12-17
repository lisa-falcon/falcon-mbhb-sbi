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


def test_min_uniform_distribution():
    lo, hi, m = -1.0, 2.0, 3
    p = priors.MinUniformProduct(priors=[["uniform", lo, hi], ["uniform", 0.0, 1.0]], min_of=[[0, m]])
    torch.manual_seed(0)
    x = p.simulate_batch(200_000)
    assert abs(x[:, 0].mean() - (lo + (hi - lo) / (m + 1))) < 5e-3       # E[min of m uniforms]
    assert abs(x[:, 1].mean() - 0.5) < 5e-3


def test_min_uniform_roundtrip():
    p = priors.MinUniformProduct(priors=[["uniform", 0.0, 1.0]] * 3, min_of=[[1, 4]])
    u = torch.randn(1000, 3, dtype=torch.float64) * 0.8
    back = p.inverse(p.forward(u, mode="standard_normal"), mode="standard_normal")
    assert torch.allclose(back, u, atol=1e-6)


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
    """Current configs: plain node priors + falcon's OrderedTc constraint = uniform on the ordered simplex."""
    cfg = _graph(name)
    assert cfg["graph"]["s"]["simulator"]["tc_param"] == "absolute"
    con = priors.OrderedTc(**{k: v for k, v in cfg["constraint"].items() if k != "_target_"})
    node_priors = _node_priors(name)
    cp = priors.ChainPrior(node_priors, tc_param="absolute")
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


@pytest.mark.parametrize("n", [2, 3])
def test_chain_prior(n):
    """Older runs: MinUniformProduct node priors with v_k columns (tc_param chain) give the same joint prior."""
    one = _graph("config_2src.yml")["graph"]["z1"]["simulator"]["priors"]
    node_priors = []
    for k in range(n):
        p = [list(q) for q in one]
        if k > 0:
            p[C.TC_COL] = ["uniform", 0.0, 1.0]
        node_priors.append(priors.MinUniformProduct(priors=p, marginalize=[4, 8], min_of=[[C.TC_COL, n - k]]))
    cp = priors.ChainPrior(node_priors)
    torch.manual_seed(1)
    u = torch.randn(100_000, cp.param_dim, dtype=torch.float64)
    z = cp.forward(u).numpy()
    _check_ordered_uniform(z[:, [11 * k + C.TC_COL for k in range(n)]], n)
    back = cp.inverse(z[:2000]).numpy()
    assert np.allclose(back, u[:2000].numpy(), atol=1e-5)


def test_block_product_prior():
    spec = yaml.safe_load((REPO / "config_3src.yml").read_text())["graph"]["z1"]["simulator"]
    p = priors.block_product_prior(spec, 3)
    assert p.param_dim == 27
