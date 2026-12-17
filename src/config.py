"""Derive the training config of a run from config_1src.yml / config_2src.yml / config_3src.yml (stage 0 of the pipeline).

    python src/config.py SRC.yml DST.yml [--observed PATH] [--noise-seed N]     # options also from the environment

Changes (the model and its settings stay those of SRC):

* frame (top-level key ``frame``, env FRAME wins): sets graph.s.simulator._target_ within its family
      one source:  lframe -> simulator.CleanSignalLframe        ssb -> simulator.CleanSignal
      N sources:   lframe -> simulator.CleanSignalChainLframe   ssb -> simulator.CleanSignalChain
* every estimator node: falcon.estimators.FlowMatching -> model.FastFlowMatching and DynamicSVD -> model.FastDynamicSVD
  (same mathematics, less overhead; model.py), with the falcon-fast round-loop options
      FAST_LADDER=1        propose_current, reuse_mout_draws, ess_bail_factor 0.5 (after 262144 draws)
      FROZEN_PATIENCE=5    stop after 5 rejected rounds on an unchanged, full buffer (0 = off)
      FAST_GRAPH=1         CUDA-graph training step;  FAST_EMBED_BF16=0  bf16 transformer (changes numerics)
      FAST_COMPILE_EMBED=1, FAST_COMPILE_MODE=reduce-overhead   torch.compile of the transformer embedding
      FAST_LADDER_EXACT=0  exact divergence in the ladder (changes numerics)
* sim_actors (top-level key, env SIM_ACTORS wins, default 2): num_actors of the deterministic nodes s and tokens,
  each node's GPU share split among its actors (x keeps one actor: one fixed noise seed)
* --observed / env OBSERVED: graph.x.observed (an injection's x_obs.npy);  --noise-seed / env NOISE_SEED:
  graph.x.simulator.seed (an injection's own training-noise seed)
* ray.init.include_dashboard = false
* N sources: checks that the t_c labelling is consistent -- graph.s.simulator.tc_param "absolute" (every node's
  column 5 = its own t_c) needs the top-level constraint priors.OrderedTc over all nodes; "chain" (older runs) none
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import os

import yaml

FRAME_TARGETS = {
    "single": {"lframe": "simulator.CleanSignalLframe", "ssb": "simulator.CleanSignal"},
    "chain": {"lframe": "simulator.CleanSignalChainLframe", "ssb": "simulator.CleanSignalChain"},
}
SVD_TARGETS = ("falcon.embeddings.DynamicSVD", "model.FastDynamicSVD")
DETERMINISTIC_SIM_NODES = ("s", "tokens")      # outputs depend on the inputs only (no random stream)
FRAMES = ("lframe", "ssb")


def _walk(node, fn):
    if isinstance(node, dict):
        fn(node)
        for v in node.values():
            _walk(v, fn)
    elif isinstance(node, list):
        for v in node:
            _walk(v, fn)


def estimator_nodes(graph: dict) -> list:
    """Names of the nodes with an estimator, in source order: [z] or [z1, z2, ...]."""
    names = [n for n, node in graph.items() if isinstance(node, dict) and node.get("estimator")]
    if not names:
        raise ValueError("no estimator node in the graph")
    return sorted(names, key=lambda n: (len(n), n))


def family_of(target: str) -> str:
    for fam, targets in FRAME_TARGETS.items():
        if target in targets.values():
            return fam
    raise ValueError(f"graph.s.simulator._target_ {target!r} is not one of the simulator.py clean-signal nodes")


def frame_of(target: str) -> str:
    """'lframe' or 'ssb' of a clean-signal target."""
    return next(f for f, t in FRAME_TARGETS[family_of(target)].items() if t == target)


def apply_frame(cfg: dict, frame=None) -> str:
    frame = str(frame or cfg.get("frame") or "lframe").strip().lower()
    if frame not in FRAMES:
        raise ValueError(f"frame must be one of {FRAMES}, got {frame!r}")
    sim = cfg["graph"]["s"]["simulator"]
    sim["_target_"] = FRAME_TARGETS[family_of(sim["_target_"])][frame]
    cfg["frame"] = frame
    return f"frame {frame} ({sim['_target_']})"


def fast_estimator(est: dict, *, cuda_graph=True, embed_bf16=False, ladder_exact=False, compile_embedding=False,
                   compile_mode="default", fast_ladder=True, frozen_patience=5) -> None:
    """One estimator node -> model.FastFlowMatching / FastDynamicSVD with the round-loop options, in place."""
    if est.get("_target_") not in ("falcon.estimators.FlowMatching", "model.FastFlowMatching"):
        raise ValueError(f"expected a FlowMatching estimator, got {est.get('_target_')}")
    est.update(_target_="model.FastFlowMatching", cuda_graph=bool(cuda_graph), embed_bf16=bool(embed_bf16),
               ladder_exact_divergence=bool(ladder_exact), svd_ema_copy=False, graph_embedding=False,
               compile_embedding=bool(compile_embedding))
    if compile_embedding:
        est["compile_mode"] = str(compile_mode)
    if fast_ladder:
        est.update(propose_current=True, reuse_mout_draws=True, ess_bail_factor=0.5, ess_bail_min_draws=262144)
    if frozen_patience:
        est["frozen_patience_rounds"] = int(frozen_patience)
    svd = []
    _walk(est.get("embedding"), lambda d: svd.append(d) if d.get("_target_") in SVD_TARGETS else None)
    if len(svd) != 1:
        raise ValueError(f"expected exactly one DynamicSVD in the embedding, found {len(svd)}")
    svd[0]["_target_"] = "model.FastDynamicSVD"


def check_tc_labelling(cfg: dict) -> str:
    """Multi-source: the t_c parameterisation of the nodes and falcon's latent constraint must agree."""
    graph = cfg["graph"]
    nodes = estimator_nodes(graph)
    if len(nodes) == 1:
        return ""
    tc_param = str(graph["s"]["simulator"].get("tc_param", "chain"))
    con = cfg.get("constraint")
    if tc_param == "absolute":
        if not con or con.get("_target_") != "priors.OrderedTc" or list(con.get("nodes", [])) != nodes:
            raise ValueError(f"tc_param absolute needs `constraint: {{_target_: priors.OrderedTc, nodes: {nodes}}}`"
                             f" (got {con})")
        for n in nodes:
            if "min_of" in graph[n]["simulator"]:
                raise ValueError(f"tc_param absolute: node {n} must have the plain uniform t_c prior (no min_of)")
    elif tc_param == "chain":
        if con:
            raise ValueError("tc_param chain (v_k columns) must not have a t_c order constraint")
    else:
        raise ValueError(f"graph.s.simulator.tc_param must be absolute or chain, got {tc_param!r}")
    return f"t_c labelling {tc_param}" + (" + OrderedTc constraint" if con else "")


def derive(cfg: dict, *, frame=None, sim_actors=None, observed=None, noise_seed=None, **fast) -> tuple:
    """(training config, list of changes); ``cfg`` is not modified. ``fast``: arguments of fast_estimator."""
    cfg = copy.deepcopy(cfg)
    graph = cfg["graph"]
    changes = [apply_frame(cfg, frame)]
    tc = check_tc_labelling(cfg)
    if tc:
        changes.append(tc)
    nodes = estimator_nodes(graph)
    for name in nodes:
        fast_estimator(graph[name]["estimator"], **fast)
    changes.append(f"estimators ({', '.join(nodes)}) -> model.FastFlowMatching / FastDynamicSVD")
    k = int(sim_actors if sim_actors is not None else cfg.get("sim_actors", 2))
    cfg["sim_actors"] = k
    if k > 1:
        for name in DETERMINISTIC_SIM_NODES:
            node = graph.get(name)
            if node is None:
                continue
            before = int(node.get("num_actors", 1))          # the GPU share in the config is per `before` actors
            node["num_actors"] = k
            for key in ("num_sample_gpus", "num_gpus"):
                if key in node.setdefault("ray", {}):
                    node["ray"][key] = round(float(node["ray"][key]) * before / k, 6)
        changes.append(f"s, tokens: {k} actors")
    if observed:
        graph["x"]["observed"] = str(observed)
        changes.append(f"observed {observed}")
    if noise_seed is not None:
        graph["x"]["simulator"]["seed"] = int(noise_seed)
        changes.append(f"training noise seed {int(noise_seed)}")
    cfg.setdefault("ray", {}).setdefault("init", {}).setdefault("include_dashboard", False)
    changes.append("ray dashboard off")
    return cfg, changes


def _flag(name, default):
    return os.environ.get(name, default) not in ("0", "", "false", "False", "no")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--observed", default=os.environ.get("OBSERVED") or None)
    ap.add_argument("--noise-seed", type=int, default=int(os.environ["NOISE_SEED"]) if os.environ.get("NOISE_SEED") else None)
    a = ap.parse_args(argv)
    text = open(a.src).read()
    cfg, changes = derive(
        yaml.safe_load(text), frame=os.environ.get("FRAME") or None,
        sim_actors=int(os.environ["SIM_ACTORS"]) if os.environ.get("SIM_ACTORS") else None,
        observed=a.observed, noise_seed=a.noise_seed,
        cuda_graph=_flag("FAST_GRAPH", "1"), embed_bf16=_flag("FAST_EMBED_BF16", "0"),
        ladder_exact=_flag("FAST_LADDER_EXACT", "0"), compile_embedding=_flag("FAST_COMPILE_EMBED", "1"),
        compile_mode=os.environ.get("FAST_COMPILE_MODE", "reduce-overhead"), fast_ladder=_flag("FAST_LADDER", "1"),
        frozen_patience=int(os.environ.get("FROZEN_PATIENCE", "5") or 0))
    header = (f"# Derived by src/config.py from {a.src} (sha256 {hashlib.sha256(text.encode()).hexdigest()[:16]}).\n"
              f"# Changes: {'; '.join(changes)}.\n")
    with open(a.dst, "w") as f:
        f.write(header + yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None, width=120))
    print(f"training config {a.dst}: " + "; ".join(changes))


if __name__ == "__main__":
    main()
