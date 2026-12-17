"""A finished falcon run directory, as the later stages read it.

    <run dir>/config.yml (falcon's resolved config; config_frozen.yml = the derived training config)
    <run dir>/graph/<node>/...           the trained estimator of every node (z, or z1..zN)
    <run dir>/samples/posterior/*.npz    falcon's posterior readout, one draw per file (keys = node names)

``Run(run_dir)`` gives the training frame, the estimator nodes and number of sources, the prior in the flows' latent
space (falcon Product for one source, priors.ChainPrior for N), the SSB prior box, the observation, falcon's posterior
draws in SSB coordinates, and the trained conditional flows with the embedded observation.
"""
from __future__ import annotations

import importlib
import re
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

import config as CFG
import coordinates as C
import priors as P

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def build(spec: dict, **extra):
    """Instantiate a ``_target_`` config entry (module from src/ or an installed package)."""
    cfg = dict(spec)
    mod, _, cls = cfg.pop("_target_").rpartition(".")
    cfg.update(extra)
    return getattr(importlib.import_module(mod), cls)(**cfg)


def load_array(spec: str, run_dir=None) -> np.ndarray:
    """An observation path as written in a config ('file.npy' or "file.npz['key']"), resolved against the run dir,
    the repository root and the CWD."""
    m = re.match(r"^(.+\.npz)\['([^']+)'\]$", str(spec))
    name, key = (m.group(1), m.group(2)) if m else (str(spec), None)
    path = Path(name).expanduser()
    tries = [path] if path.is_absolute() else [Path(d) / path for d in (run_dir, REPO, Path.cwd()) if d is not None]
    for p in tries:
        if p.exists():
            data = np.load(p, allow_pickle=False)
            if isinstance(data, np.lib.npyio.NpzFile):
                with data:
                    return np.asarray(data[key] if key else data[data.files[0]])
            return np.asarray(data)
    raise FileNotFoundError(f"observation {spec!r} not found; tried {', '.join(map(str, tries))}")


class Run:
    def __init__(self, run_dir):
        self.dir = Path(run_dir).resolve()
        path = self.dir / "config.yml" if (self.dir / "config.yml").is_file() else self.dir / "config_frozen.yml"
        if not path.is_file():
            raise FileNotFoundError(f"{self.dir}: no config.yml or config_frozen.yml (not a falcon run directory)")
        from omegaconf import OmegaConf
        cfg = OmegaConf.load(path)
        cfg.run_dir = str(self.dir)                     # falcon interpolates ${run_dir}
        self.config = OmegaConf.to_container(cfg, resolve=True)
        self.graph = self.config["graph"]

    # ---------------------------------------------------------------- structure
    @property
    def nodes(self) -> list:
        return CFG.estimator_nodes(self.graph)

    @property
    def n_sources(self) -> int:
        return len(self.nodes)

    @property
    def frame(self) -> str:
        return CFG.frame_of(self.graph["s"]["simulator"]["_target_"])

    @property
    def signal_padding(self) -> int:
        return int(self.graph["s"]["simulator"].get("signal_padding", 1))

    @property
    def tc_range(self) -> tuple:
        return tuple(self.graph["s"]["simulator"].get("tc_range", C.TC_RANGE))

    @property
    def tc_param(self) -> str:
        """How the nodes' column 5 holds t_c: "absolute" (t_ck) or "chain" (v_k, runs before 2026-12-17)."""
        return str(self.graph["s"]["simulator"].get("tc_param", "chain"))

    @cached_property
    def prior(self):
        """The latent <-> z map of the flows: falcon Product (one source) or priors.ChainPrior (joint z of N)."""
        node_priors = [P.from_spec(self.graph[n]["simulator"])[0] for n in self.nodes]
        return node_priors[0] if self.n_sources == 1 else P.ChainPrior(node_priors, self.tc_range, self.tc_param)

    @cached_property
    def bounds(self) -> np.ndarray:
        """(11 N, 2) prior box of the joint z (column 5 of every source = its t_c range)."""
        rows = []
        for k, n in enumerate(self.nodes):
            b = P.bounds_of(self.graph[n]["simulator"])
            if k > 0:
                b[C.TC_COL] = self.tc_range
            rows.append(b)
        return np.concatenate(rows)

    # ---------------------------------------------------------------- data
    @cached_property
    def x_obs(self) -> np.ndarray:
        """The observation (2, 8640), float64."""
        return np.asarray(load_array(self.graph["x"]["observed"], self.dir), dtype=np.float64).reshape(2, -1)

    @property
    def observed_path(self) -> Path:
        spec = str(self.graph["x"]["observed"]).split("['")[0]
        for d in (self.dir, REPO, Path.cwd()):
            if (d / spec).exists():
                return (d / spec).resolve()
        return Path(spec)

    def scenario(self):
        """(clean signals (N, 2, T), noise (2, T), truth (11 N,)) of a simulated observation, from the
        components.npz next to it (data.py writes one for every multi-source data set); None if absent."""
        path = self.observed_path.parent / "components.npz"
        if not path.is_file():
            return None
        with np.load(path) as c:
            return np.asarray(c["s"], float), np.asarray(c["noise"], float), np.asarray(c["z_true"], float)

    def tokens(self) -> np.ndarray:
        """Chirp tokens of the observation (1, n_tokens, 13), as falcon computes them when sampling."""
        return np.asarray(build(self.graph["tokens"]["simulator"]).simulate_batch(1, self.x_obs[None]), np.float32)

    def falcon_draws(self, ssb: bool = True) -> np.ndarray:
        """falcon's posterior draws (samples/posterior) as the joint (rows, 11 N) z, in the SSB frame (ssb=False: the
        training frame). For N sources every saved draw holds one independent draw per node (the product of the
        nodes' marginal posteriors); with tc_param "absolute" falcon's constraint keeps them in t_c order, and rows
        out of order (only from runs without the constraint) are dropped here."""
        files = sorted((self.dir / "samples" / "posterior").glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"{self.dir}: no samples/posterior/*.npz")
        blocks = [np.stack([np.atleast_1d(np.load(f)[n]) for f in files]).astype(np.float64) for n in self.nodes]
        z = blocks[0] if self.n_sources == 1 else C.blocks_to_joint(blocks, self.tc_param, self.tc_range)
        if self.n_sources > 1 and self.tc_param == "absolute":
            ok = C.tc_ordered(z)
            if not ok.all():
                print(f"[run] {self.dir.name}: {int((~ok).sum())} of {len(z)} falcon draws out of t_c order dropped")
                z = z[ok]
        return C.to_ssb(z, self.frame) if ssb else z

    # ---------------------------------------------------------------- trained flows
    def posterior(self, node: str, device=DEV):
        import falcon
        return falcon.load_posterior(self.dir / "graph" / node, device=device, import_dirs=[str(SRC)])

    def flows(self, device=DEV) -> list:
        """[(conditional flow, marginal flow, embedded observation s_obs (1, C))] per estimator node, on ``device``."""
        x = torch.as_tensor(self.x_obs[None], dtype=torch.float32)
        tok = torch.as_tensor(self.tokens()) if "tokens" in self.graph else None
        out = []
        for n in self.nodes:
            model = self.posterior(n, device).model
            cond = {"x": x.to(model.device)}
            if tok is not None:
                cond["tokens"] = tok.to(model.device)
            with torch.no_grad():
                s_obs = model._summary("conditional", cond).float()[:1].to(device)
            out.append((model._flow_c.to(device).eval(), model._flow_m.to(device).eval(), s_obs))
        return out
