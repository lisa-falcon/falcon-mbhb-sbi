"""The three configs and the training-config derivation (src/config.py)."""
import numpy as np
import pytest
import yaml

import config
import coordinates as C
from conftest import REPO

CONFIGS = {"config_1src.yml": 1, "config_2src.yml": 2, "config_3src.yml": 3}


def _load(name):
    return yaml.safe_load((REPO / name).read_text())


@pytest.mark.parametrize("name,n", CONFIGS.items())
def test_nodes_and_observation(name, n):
    cfg = _load(name)
    nodes = config.estimator_nodes(cfg["graph"])
    assert len(nodes) == n
    obs = REPO / cfg["graph"]["x"]["observed"]
    assert obs.exists(), f"{obs}: run src/data.py first"
    assert np.load(obs).shape == (2, 8640)
    assert cfg["paths"]["imports"] == ["./src"]


@pytest.mark.parametrize("name", CONFIGS)
@pytest.mark.parametrize("frame", ["lframe", "ssb"])
def test_derive(name, frame):
    cfg = _load(name)
    out, changes = config.derive(cfg, frame=frame, sim_actors=2, observed="/tmp/x.npy", noise_seed=7,
                                 compile_embedding=True, compile_mode="reduce-overhead")
    assert cfg == _load(name), "derive must not modify its input"
    s = out["graph"]["s"]["simulator"]["_target_"]
    assert config.frame_of(s) == frame and s.startswith("simulator.")
    for node in config.estimator_nodes(out["graph"]):
        est = out["graph"][node]["estimator"]
        assert est["_target_"] == "model.FastFlowMatching" and est["compile_mode"] == "reduce-overhead"
        assert "model.FastDynamicSVD" in yaml.safe_dump(est)
    assert out["graph"]["x"]["observed"] == "/tmp/x.npy" and out["graph"]["x"]["simulator"]["seed"] == 7
    assert out["graph"]["x"].get("num_actors", 1) == 1      # one fixed noise stream
    assert out["graph"]["s"]["num_actors"] == 2


def test_single_source_prior_box():
    spec = _load("config_1src.yml")["graph"]["z"]["simulator"]
    assert spec["marginalize"] == [4, 8]
    b = np.array([p[1:3] for p in spec["priors"]], float)
    assert np.allclose(b[C.TC_COL], C.TC_RANGE)


def test_tc_labelling_check():
    import copy
    cfg = yaml.safe_load((REPO / "config_3src.yml").read_text())
    assert "absolute" in config.check_tc_labelling(cfg)
    bad = copy.deepcopy(cfg)
    del bad["constraint"]
    with pytest.raises(ValueError):
        config.check_tc_labelling(bad)
    bad = copy.deepcopy(cfg)
    bad["constraint"]["nodes"] = ["z1", "z2"]
    with pytest.raises(ValueError):
        config.check_tc_labelling(bad)
    bad = copy.deepcopy(cfg)
    bad["graph"]["s"]["simulator"]["tc_param"] = "relative"
    with pytest.raises(ValueError):
        config.check_tc_labelling(bad)
    default = copy.deepcopy(cfg)
    del default["graph"]["s"]["simulator"]["tc_param"]    # absolute is the default
    assert "absolute" in config.check_tc_labelling(default)
