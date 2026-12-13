"""The falcon estimator used for training: faster drop-in implementations of falcon's FlowMatching and DynamicSVD.

config.py writes these targets into every training config (same graph, same estimator, same settings):

    graph.<node>.estimator._target_                falcon.estimators.FlowMatching -> model.FastFlowMatching
    DynamicSVD inside graph.<node>.estimator      falcon.embeddings.DynamicSVD   -> model.FastDynamicSVD

The mathematics is falcon's; the changes only remove overhead (up to float rounding and the order of random draws):

1. FastDynamicSVD: the momentum update of the PCA basis takes the top-k right singular vectors from the Gram matrix
   in float64 (eigh) instead of a float32 cuSOLVER SVD; row signs are aligned to the previous basis.
2. FastFlowMatching.train_step: fused EMA (torch._foreach), fused AdamW, host-side cache flags (no device sync per
   step), and once the embedding is frozen for the round the whole optimisation step of the two flows is captured
   as a CUDA graph and replayed (GraphStep, also used by flows.train_flow).
3. fuge's chirp-token embedding: its "frozen" flag is cached on the host once set.

Optional switches that DO change numerics (off by default, set through config.py's environment flags):
``embed_bf16`` (transformer half of the embedding under bf16 autocast) and ``ladder_exact_divergence`` (exact
divergence in the region ladder instead of 4 Hutchinson probes).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, List

import numpy as np
import torch
import torch.nn as nn

import precision  # noqa: F401  (TF32 off in this process, as in every training actor)

from dataclasses import fields

from falcon.core.base_estimator import RoundConfig
from falcon.core.logger import info, warning
from falcon.embeddings.svd import DynamicSVD
from falcon.estimators.flow_matching import (
    FlowMatching,
    WhitenedFlow,
    _velocity_and_divergence,
    cnf_logprob,
    copy_buffers,
    fm_loss_late,
)

__all__ = [
    "FastDynamicSVD", "FastFlowMatching", "FastWhitenedFlow", "GraphStep", "HostRowCache",
    "fast_ema_update", "velocity_and_exact_divergence", "cnf_logprob_fast",
]


# ==================== EMA ====================


def _ema_pairs(ema: nn.Module, model: nn.Module):
    """(ema tensors, model tensors) grouped by (device, dtype): parameters and same-shape floating buffers.

    Exactly the tensors ``falcon.estimators.flow_matching.ema_update`` averages.
    """
    groups: Dict[tuple, tuple] = {}

    def add(e, m):
        key = (e.device, e.dtype)
        dst, src = groups.setdefault(key, ([], []))
        dst.append(e)
        src.append(m.detach())

    params = dict(model.named_parameters())
    for name, p in ema.named_parameters():
        add(p, params[name])
    current = dict(ema.named_buffers())
    for name, buffer in model.named_buffers():
        mine = current.get(name)
        if (mine is not None and mine.is_floating_point() and mine.shape == buffer.shape
                and mine.dtype == buffer.dtype):
            add(mine, buffer)
    return list(groups.values())


@torch.no_grad()
def fast_ema_update(ema: nn.Module, model: nn.Module, decay: float, copy_rest: bool = True) -> None:
    """``falcon.estimators.flow_matching.ema_update`` with fused foreach kernels.

    ``ema <- decay * ema + (1 - decay) * model`` for the parameters and the floating-point buffers of the same
    shape; the remaining buffers are copied (``copy_rest``), creating those ``ema`` lacks (lazy buffers).
    """
    for dst, src in _ema_pairs(ema, model):
        torch._foreach_mul_(dst, decay)
        torch._foreach_add_(dst, src, alpha=1.0 - decay)
    if copy_rest:
        copy_buffers(ema, model, skip_float=True)


@torch.no_grad()
def copy_svd_state(ema: nn.Module, model: nn.Module) -> int:
    """Set the fitted basis of every DynamicSVD in ``ema`` to that of the same module in ``model``.

    The basis (components, eigenvalues, Procrustes rotation, noise variance) is a fitted statistic, not a learned
    weight: averaging it element-wise while it rotates gives no valid basis, and summaries that differ from the
    ones the flows are trained on. Returns the number of modules copied.
    """
    mods = dict(model.named_modules())
    n = 0
    for name, mine in ema.named_modules():
        other = mods.get(name)
        if not isinstance(mine, DynamicSVD) or not isinstance(other, DynamicSVD):
            continue
        for key in DynamicSVD._lazy_buffers:
            src = other._buffers.get(key)
            dst = mine._buffers.get(key)
            if src is None:
                mine._buffers[key] = None
            elif dst is None or dst.shape != src.shape or dst.dtype != src.dtype:
                mine._buffers[key] = src.detach().clone()
            else:
                dst.copy_(src)
        n += 1
    return n


def _needs_buffer_copy(ema: nn.Module, model: nn.Module) -> bool:
    """True if ``copy_buffers(ema, model, skip_float=True)`` would do anything."""
    current = dict(ema.named_buffers())
    for name, buffer in model.named_buffers():
        mine = current.get(name)
        if mine is None or mine.shape != buffer.shape or mine.dtype != buffer.dtype or not mine.is_floating_point():
            return True
    return False


# ==================== CUDA graph of one optimisation step ====================


class GraphStep:
    """Run ``body(*inputs)`` eagerly for ``warmup`` calls, then capture it once as a CUDA graph and replay it.

    ``body`` must be a complete optimisation step that starts with ``optimizer.zero_grad(set_to_none=True)`` and
    returns a tuple of tensors; every tensor it reads besides its inputs (parameters, optimizer state, EMA
    copies, a learning-rate tensor) must keep its storage between calls (in-place updates, ``load_state_dict``).
    The optimizer must be built with ``capturable=True``. The warm-up calls are real steps, run on a side stream
    as the PyTorch whole-network capture recipe requires. If the capture fails, or an input's shape differs
    from the captured one, the step runs eagerly instead.
    """

    def __init__(self, body, enabled: bool = True, warmup: int = 3, name: str = "step"):
        self.body = body
        self.enabled = bool(enabled) and torch.cuda.is_available()
        self.warmup = warmup
        self.name = name
        self.calls = 0
        self.graph = None
        self.static_in = None
        self.static_out = None
        self.error: Optional[str] = None

    @property
    def captured(self) -> bool:
        return self.graph is not None

    def _eager_side_stream(self, inputs):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            out = self.body(*inputs)
        torch.cuda.current_stream().wait_stream(stream)
        return out

    def _capture(self, inputs) -> bool:
        self.static_in = [x.detach().clone() for x in inputs]
        graph = torch.cuda.CUDAGraph()
        try:
            torch.cuda.synchronize()
            # default (global) capture mode, as in PyTorch's whole-network capture recipe; the train actor's
            # second thread only answers status calls and does no CUDA work
            with torch.cuda.graph(graph):
                out = self.body(*self.static_in)
        except Exception as exc:  # pragma: no cover - GPU only
            self.enabled = False
            self.static_in = None
            self.error = f"{type(exc).__name__}: {exc}"
            warning(f"[fast] CUDA graph capture of {self.name} failed ({self.error}); continuing eagerly")
            return False
        self.graph, self.static_out = graph, tuple(out)
        info(f"[fast] {self.name}: CUDA graph captured after {self.calls} eager steps")
        return True

    def __call__(self, *inputs):
        if not self.enabled:
            return self.body(*inputs)
        self.calls += 1
        if self.graph is None:
            if self.calls <= self.warmup:
                return self._eager_side_stream(inputs)
            if not self._capture(inputs):
                return self.body(*inputs)
        for dst, src in zip(self.static_in, inputs):
            if dst.shape != src.shape or dst.dtype != src.dtype:
                return self.body(*inputs)
        for dst, src in zip(self.static_in, inputs):
            dst.copy_(src)
        self.graph.replay()
        return self.static_out


# ==================== DynamicSVD ====================


class FastDynamicSVD(DynamicSVD):
    """``falcon.embeddings.DynamicSVD`` with the momentum update computed from the Gram matrix.

    The update needs the top ``n_components`` right singular vectors V and singular values S of
    ``U = [sqrt(1-a) diag(sqrt(L_old)) V_old ; sqrt(a/M) X]`` ((k + M) x D, here 576 x 17280). With
    ``U U^T = P diag(S^2) P^T`` (float64 eigh of a 576 x 576 matrix), ``V = diag(1/S) P^T U`` exactly. The rest of
    the update (eigenvalues = S^2, the Procrustes rotation that keeps the output frame stable) is unchanged.

    The sign of each singular vector is arbitrary in both methods; here each new row is oriented to have a
    non-negative overlap with the previous row, so the basis, and its exponential moving average in the EMA
    embedding, changes smoothly. The module output is invariant to these signs (the Procrustes rotation absorbs
    them). State dict and checkpoints are identical in layout to DynamicSVD.
    """

    def __init__(self, *args, gram_dtype: str = "float64", **kwargs):
        super().__init__(*args, **kwargs)
        self.gram_dtype = getattr(torch, gram_dtype)

    def _svd_update(self) -> None:
        if self.components is None:
            super()._svd_update()  # the first fit is already an eigh of the (M x M) Gram matrix
            return
        X = torch.cat(self.buffer, dim=0)
        M = X.shape[0]
        alpha = self.momentum
        k = self.n_components

        lam_sqrt = torch.sqrt(self.eigenvalues.clamp(min=1e-12))
        scaled_old = np.sqrt(1 - alpha) * (lam_sqrt.unsqueeze(1) * self.components)
        scaled_new = np.sqrt(alpha / M) * X
        U = torch.cat([scaled_old, scaled_new], dim=0).to(self.gram_dtype)

        gram = U @ U.T
        ev, P = torch.linalg.eigh(gram)                 # ascending
        ev = ev.flip(0)[:k].clamp(min=0.0)
        P = P.flip(1)[:, :k]
        s = ev.sqrt()
        V_new = (P.T @ U) / s.clamp(min=torch.finfo(s.dtype).tiny).unsqueeze(1)
        overlap = (V_new * self.components.to(V_new.dtype)).sum(1)
        V_new = V_new * torch.where(overlap < 0, -1.0, 1.0).to(V_new.dtype).unsqueeze(1)
        V_new = V_new.to(X.dtype)
        lam_new = ev.to(X.dtype)

        V_stable_old = self._R @ self.components
        C = V_stable_old @ V_new.T
        U2, _, Wt = torch.linalg.svd(C)
        self.components = V_new
        self.eigenvalues = lam_new
        self._R = U2 @ Wt


# ==================== Exact divergence, forward mode ====================


def _plain_mlp(net) -> bool:
    mods = list(net.net)
    if len(mods) < 1 or len(mods) % 2 != 1 or not isinstance(mods[0], nn.Linear):
        return False
    return all(isinstance(a, nn.SiLU) and isinstance(b, nn.Linear) for a, b in zip(mods[1::2], mods[2::2]))


@torch.no_grad()
def velocity_and_exact_divergence(net, w: torch.Tensor, t: torch.Tensor, s: torch.Tensor):
    """``v(w, t, s)`` and ``tr(dv/dw)`` of a falcon ``VelocityField`` (Linear/SiLU MLP), exact.

    The Jacobian with respect to the D latent inputs, shape (n, D, hidden), is carried through the layers next to
    the activations (fast-falcon's ``vel_div``): one (n*D, hidden) x (hidden, hidden) GEMM per layer, i.e. about
    D + 1 forward passes, against 1 forward + D reverse passes for the autograd version. The velocity is computed
    with the same ops as ``net(w, t, s)``.
    """
    if not _plain_mlp(net):  # e.g. layernorm: True
        return _velocity_and_divergence(net, w, t, s, "exact", 0)
    if t.ndim == 1:
        t = t[:, None]
    mods = list(net.net)
    d = w.shape[1]
    first = mods[0]
    a = first(torch.cat([w, net.time_embed(t), s], dim=-1))
    J = first.weight[:, :d].T.unsqueeze(0)          # (1, D, H): d a / d w
    for act, lin in zip(mods[1::2], mods[2::2]):
        sg = torch.sigmoid(a)
        J = J * (sg * (1 + a * (1 - sg))).unsqueeze(1)   # SiLU'(a)
        a = lin(act(a))
        J = J @ lin.weight.T
    return a, torch.diagonal(J, dim1=1, dim2=2).sum(-1)


def cnf_logprob_fast(net, w: torch.Tensor, s: torch.Tensor, steps: int, divergence: str = "exact",
                     n_probe: int = 4) -> torch.Tensor:
    """``falcon.estimators.flow_matching.cnf_logprob`` with the forward-mode exact divergence."""
    if divergence != "exact":
        return cnf_logprob(net, w, s, steps, divergence, n_probe)
    z = w
    logdet = torch.zeros(w.shape[0], device=w.device, dtype=w.dtype)
    dt = -1.0 / steps
    for i in range(steps):
        t = torch.full((z.shape[0], 1), 1.0 + i * dt, device=z.device, dtype=z.dtype)
        v, d = velocity_and_exact_divergence(net, z, t, s)
        z = z + dt * v
        logdet = logdet + dt * d
    base = -0.5 * (z.pow(2).sum(1) + z.shape[1] * math.log(2 * math.pi))
    return base + logdet


class FastWhitenedFlow(WhitenedFlow):
    """``WhitenedFlow`` whose exact-divergence densities use the forward-mode trace (same state dict)."""

    def log_prob(self, u: torch.Tensor, s: torch.Tensor, steps: int = 32, divergence: str = "exact",
                 n_probe: int = 4, chunk: int = 16384) -> torch.Tensor:
        if len(u) == 0:
            return torch.zeros(0, dtype=torch.float64, device=u.device)
        w = self.whitener.whiten(u).to(s.dtype)
        lp = torch.cat([
            cnf_logprob_fast(self.velocity, w[i:i + chunk], s[i:i + chunk], steps, divergence, n_probe)
            for i in range(0, len(w), chunk)
        ])
        return torch.nan_to_num(lp.double() + self.whitener.logdet, nan=-math.inf)


# ==================== Host-side row cache ====================


class HostRowCache:
    """``falcon.estimators.flow_matching.RowCache`` with its "have" flags on the host.

    The batch ids arrive as a numpy array, so the hit/miss test needs no device-to-host transfer; the rows stay
    on the device.
    """

    def __init__(self):
        self.rows = None
        self.have = np.zeros(0, dtype=bool)

    def clear(self) -> None:
        self.have[:] = False

    def get(self, ids_np: np.ndarray, ids: torch.Tensor, compute) -> torch.Tensor:
        """Rows for ``ids``; ``compute(missing)`` returns the rows of the boolean (device) mask ``missing``."""
        size = int(ids_np.max()) + 1
        if size > len(self.have):
            size = max(size, 2 * len(self.have))
            have = np.zeros(size, dtype=bool)
            have[: len(self.have)] = self.have
            if self.rows is not None:
                rows = self.rows.new_zeros(size, *self.rows.shape[1:])
                rows[: len(self.rows)] = self.rows
                self.rows = rows
            self.have = have
        missing = ~self.have[ids_np]
        if missing.any():
            values = compute(torch.from_numpy(missing).to(ids.device))
            if self.rows is None:
                self.rows = values.new_zeros(len(self.have), *values.shape[1:])
            self.rows[torch.from_numpy(ids_np[missing]).to(ids.device)] = values
            self.have[ids_np[missing]] = True
        return self.rows[ids]


# ==================== bf16 transformer (optional) ====================

_AUTOCAST_CLASSES: Dict[type, type] = {}


def _autocast_class(cls: type) -> type:
    if cls not in _AUTOCAST_CLASSES:
        def forward(self, *args, **kwargs):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = cls.forward(self, *args, **kwargs)
            return out.float()
        _AUTOCAST_CLASSES[cls] = type(f"BF16{cls.__name__}", (cls,), {"forward": forward, "__module__": __name__})
    return _AUTOCAST_CLASSES[cls]


def autocast_transformers(module: nn.Module, class_name: str = "TransformerEmbedding") -> int:
    """Run every submodule of class ``class_name`` under bf16 autocast (class swap: state dict unchanged)."""
    n = 0
    for m in module.modules():
        if type(m).__name__ == class_name:
            m.__class__ = _autocast_class(type(m))
            n += 1
    return n


# ==================== torch.compile of the transformer embedding ====================


def compile_transformers(module: nn.Module, mode: str = "default",
                         class_name: str = "TransformerEmbedding") -> List[nn.Module]:
    """``torch.compile`` every submodule of class ``class_name`` in place (``nn.Module.compile``: parameters,
    state dict and EMA pairing unchanged). The training batches have one shape (drop_last), so one graph
    serves all steps; dropout runs inside the compiled graph with its own (Philox) random stream."""
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
    mods = [m for m in module.modules() if type(m).__name__ == class_name]
    for m in mods:
        m.compile(dynamic=False, mode=None if mode in (None, "", "default") else mode)
    return mods


def uncompile(mods) -> None:
    for m in mods:
        m._compiled_call_impl = None


# ==================== CUDA graph of a submodule (transformer embedding) ====================


class GraphedForward:
    """A submodule's forward and backward as CUDA graphs (``torch.cuda.make_graphed_callables``).

    Used only for calls that match the captured input (shape, dtype, requires_grad) in training mode with
    gradients enabled; every other call (evaluation, a short last batch) runs the original eager forward.
    """

    def __init__(self, module: nn.Module, sample: torch.Tensor):
        self.module = module
        self.orig = module.forward
        torch.cuda.make_graphed_callables(module, (sample,))
        self.graphed = module.forward
        self.key = (tuple(sample.shape), sample.dtype, sample.requires_grad)
        module.forward = self

    def __call__(self, *args, **kwargs):
        if (len(args) == 1 and not kwargs and isinstance(args[0], torch.Tensor) and self.module.training
                and torch.is_grad_enabled()
                and (tuple(args[0].shape), args[0].dtype, args[0].requires_grad) == self.key):
            return self.graphed(args[0])
        return self.orig(*args, **kwargs)


# ==================== fuge frozen flag cached on the host ====================

_CACHED_FROZEN_CLASSES: Dict[type, type] = {}


def _cached_frozen_class(cls: type) -> type:
    if cls not in _CACHED_FROZEN_CLASSES:
        def _frozen(self) -> bool:
            if self.__dict__.get("_fast_frozen_cache", False):
                return True
            frozen = bool(self._is_frozen.item())
            if frozen:
                self.__dict__["_fast_frozen_cache"] = True
            return frozen

        def _load_from_state_dict(self, *args, **kwargs):
            self.__dict__.pop("_fast_frozen_cache", None)   # a loaded state may be from before the freeze
            return cls._load_from_state_dict(self, *args, **kwargs)

        _CACHED_FROZEN_CLASSES[cls] = type(f"Cached{cls.__name__}", (cls,), {
            "_frozen": property(_frozen), "_load_from_state_dict": _load_from_state_dict, "__module__": __name__})
    return _CACHED_FROZEN_CLASSES[cls]


def cache_frozen_flags(module: nn.Module) -> int:
    """Cache the GPU "frozen" flag of fuge's adaptive token embeddings on the host once set (class swap)."""
    n = 0
    for m in module.modules():
        if "_is_frozen" in m._buffers and isinstance(getattr(type(m), "_frozen", None), property) \
                and type(m) not in _CACHED_FROZEN_CLASSES.values():
            m.__class__ = _cached_frozen_class(type(m))
            n += 1
    return n


# ==================== Estimator ====================


class FastFlowMatching(FlowMatching):
    """``falcon.estimators.FlowMatching`` with the overheads of its training step removed (see module docstring).

    Extra arguments (all others are FlowMatching's, with the same meaning and defaults):
        cuda_graph: capture the frozen-embedding training step as a CUDA graph (needs ``lr_decay_factor: 1.0``,
            since the graph keeps the learning rate it was captured with; otherwise it stays eager).
        fused_optimizer: fused CUDA AdamW.
        fast_divergence: forward-mode exact divergence for the validation NLL (no faster on an H100; off).
        graph_embedding: CUDA graphs for the transformer embedding's forward/backward in the embedding epochs.
            OFF and not usable: on an H100 (torch 2.5.1) the capture fails inside the dropout attention kernel and
            leaves the CUDA generator in capture state, so the process dies at the next dropout (job 29789407).
        ladder_exact_divergence: exact divergence also for the ladder and readout densities (changes numerics).
        embed_bf16: bf16 autocast for the transformer embedding (changes numerics).
        log_every_steps: per-step training metrics every N steps (0 = epoch means only). Needs a falcon whose
            RoundTrainer knows this setting (huifang-lyu falcon main); then the training step returns its losses as
            device tensors and never waits for the GPU. Ignored by older falcon versions.
        svd_ema_copy: the averaged (EMA) embedding takes the DynamicSVD basis of the trained one as is, instead of
            averaging it element-wise (changes numerics; see ``copy_svd_state``).
        compile_embedding: ``torch.compile`` the trained transformer embedding(s) (fused kernels, fp32 as before;
            dropout draws a different random stream). Falls back to eager if the compiled call fails.
        compile_mode: torch.compile mode ("default", "max-autotune-no-cudagraphs", "reduce-overhead").
    """

    def __init__(self, *, cuda_graph: bool = True, fused_optimizer: bool = True, fast_divergence: bool = False,
                 graph_embedding: bool = False,
                 ladder_exact_divergence: bool = False, embed_bf16: bool = False, svd_ema_copy: bool = False,
                 log_every_steps: int = 0, compile_embedding: bool = False, compile_mode: str = "default",
                 **kwargs):
        super().__init__(**kwargs)
        self.cuda_graph = cuda_graph
        self.fused_optimizer = fused_optimizer
        self.fast_divergence = fast_divergence
        self.graph_embedding = graph_embedding
        self.ladder_exact_divergence = ladder_exact_divergence
        self.embed_bf16 = embed_bf16
        self.svd_ema_copy = svd_ema_copy
        self.log_every_steps = log_every_steps
        self.compile_embedding = compile_embedding
        self.compile_mode = compile_mode
        self._compiled = []
        # the fast falcon (huifang-lyu/falcon main) sums 0-d tensors on the device; older RoundTrainers need floats
        self._tensor_metrics = any(f.name == "log_every_steps" for f in fields(RoundConfig))

    def setup(self, simulator_instance, theta_key=None, condition_keys=None):
        super().setup(simulator_instance, theta_key, condition_keys)
        self._latent_rows = HostRowCache()
        self._summary_rows = HostRowCache()
        self._frozen_step = None
        self._ema_c = self._ema_m = None
        self._emb_graph = None      # None: not tried yet; "probing"; "done"; "off"
        self._emb_probe = {}

    @property
    def _on_cuda(self) -> bool:
        return torch.device(self.device).type == "cuda"

    # ---------- networks ----------

    def build(self, init_tree) -> None:
        super().build(init_tree)
        cache_frozen_flags(self._embedding)
        if self.embed_bf16 and self._on_cuda:
            n = autocast_transformers(self._embedding)
            info(f"[fast] bf16 autocast on {n} transformer embedding(s)")

    def _new_flow(self) -> WhitenedFlow:
        cls = FastWhitenedFlow if self.fast_divergence else WhitenedFlow
        return cls(
            self.param_dim, self._cond_dim, hidden=self.hidden, layers=self.layers,
            time_dim=self.time_dim, layernorm=self.layernorm,
        ).to(self.device)

    def _density_kw(self, exact: bool = False) -> dict:
        return super()._density_kw(exact=exact or self.ladder_exact_divergence)

    # ---------- training ----------

    def _ensure_training(self) -> None:
        if self._train_nets is not None:
            return
        super()._ensure_training()
        use_graph = self.cuda_graph and self._on_cuda and self.lr_decay_factor >= 1.0
        if self.fused_optimizer and self._on_cuda:
            self._optimizer = torch.optim.AdamW(
                [{"params": self._params_c}, {"params": self._params_m}], lr=self.lr, betas=tuple(self.betas),
                fused=True, capturable=use_graph,
            )
        elif use_graph:
            self._optimizer = torch.optim.AdamW(
                [{"params": self._params_c}, {"params": self._params_m}], lr=self.lr, betas=tuple(self.betas),
                capturable=True,
            )
        self._build_scheduler()
        nets = self._train_nets
        self._ema_c = _ema_pairs(self._flow_c.velocity, nets["velocity_c"])
        self._ema_m = _ema_pairs(self._flow_m.velocity, nets["velocity_m"])
        if _needs_buffer_copy(self._flow_c.velocity, nets["velocity_c"]) or \
                _needs_buffer_copy(self._flow_m.velocity, nets["velocity_m"]):
            use_graph = False  # the velocity nets have no such buffers; be safe if that ever changes
        self._frozen_step = GraphStep(self._flow_step, enabled=use_graph, name="frozen-embedding train step")
        if self.compile_embedding and self._on_cuda and self.embedding_epochs != 0:
            try:
                self._compiled = compile_transformers(nets["embedding"], self.compile_mode)
                info(f"[fast] torch.compile ({self.compile_mode}) on {len(self._compiled)} transformer embedding(s)")
            except Exception as exc:  # pragma: no cover - GPU only
                warning(f"[fast] torch.compile setup failed ({type(exc).__name__}: {exc}); eager")
                self._compiled = []
        info(f"[fast] fused AdamW={self.fused_optimizer and self._on_cuda} cuda_graph={use_graph} "
             f"fast_divergence={self.fast_divergence} ladder_exact_divergence={self.ladder_exact_divergence} "
             f"embed_bf16={self.embed_bf16} svd_ema_copy={self.svd_ema_copy} graph_embedding={self.graph_embedding} "
             f"sync_free_steps={self._tensor_metrics} log_every_steps={self.log_every_steps} "
             f"compile_embedding={self.compile_embedding}({self.compile_mode})")

    def _flow_step(self, w_c: torch.Tensor, w_m: torch.Tensor, s: torch.Tensor, zeros: torch.Tensor):
        """One optimisation step of the two flows with the summaries ``s`` given; returns the two losses."""
        nets = self._train_nets
        self._optimizer.zero_grad(set_to_none=True)
        loss_c = fm_loss_late(nets["velocity_c"], w_c, s, self.time_late_k, self.time_late_mix)
        loss_m = fm_loss_late(nets["velocity_m"], w_m, zeros, self.time_late_k, self.time_late_mix)
        (loss_c + loss_m).backward()
        if self.grad_clip:
            torch.nn.utils.clip_grad_norm_(self._params_c, self.grad_clip)
            torch.nn.utils.clip_grad_norm_(self._params_m, self.grad_clip)
        self._optimizer.step()
        with torch.no_grad():
            for pairs in (self._ema_c, self._ema_m):
                for dst, src in pairs:
                    torch._foreach_mul_(dst, self.ema_decay)
                    torch._foreach_add_(dst, src, alpha=1.0 - self.ema_decay)
        return loss_c.detach(), loss_m.detach()

    def train_step(self, batch) -> Dict[str, float]:
        self._ensure_training()
        nets = self._train_nets
        u = self._latent(batch)
        w_c = self._flow_c.whitener.whiten(u).float()
        w_m = self._flow_m.whitener.whiten(u).float()

        if self._embedding_trains():
            nets["embedding"].train(True)
            self._prepare_embedding_graph(len(batch))
            s = self._embed_train(nets["embedding"], self._conditions(batch))
            loss_c, loss_m = self._flow_step(w_c, w_m, s, torch.zeros_like(s))
            self._finish_embedding_graph()
            fast_ema_update(self._embedding, nets["embedding"], self.ema_decay)
            if self.svd_ema_copy:
                copy_svd_state(self._embedding, nets["embedding"])
            self._summary_stale = True
        else:
            with torch.no_grad():
                s = self._fixed_summary(batch)
            loss_c, loss_m = self._frozen_step(w_c, w_m, s, torch.zeros_like(s))
        self._steps += 1
        if self._tensor_metrics:
            # copies: a replayed CUDA graph overwrites its static outputs at the next step
            return {"loss": loss_c.clone(), "loss_aux": loss_m.clone()}
        loss_c, loss_m = torch.stack([loss_c, loss_m]).tolist()
        return {"loss": loss_c, "loss_aux": loss_m}

    def _embed_train(self, embedding, conditions) -> torch.Tensor:
        """The trained embedding's forward; a failing compiled transformer falls back to eager once."""
        try:
            return embedding(conditions).float()
        except Exception as exc:
            if not self._compiled:
                raise
            warning(f"[fast] compiled transformer embedding failed ({type(exc).__name__}: {exc}); eager from now on")
            uncompile(self._compiled)
            self._compiled = []
            self._optimizer.zero_grad(set_to_none=True)
            return embedding(conditions).float()

    # ---------- transformer embedding as CUDA graphs ----------

    def _prepare_embedding_graph(self, batch_len: int) -> None:
        """First full-size embedding step: record the transformer's input (one pre-hook per transformer)."""
        if self._emb_graph is not None:
            return
        if not (self.graph_embedding and self._on_cuda) or self.embed_bf16:
            self._emb_graph = "off"
            return
        if batch_len != self.batch_size:
            return
        targets = [m for m in self._train_nets["embedding"].modules() if type(m).__name__ == "TransformerEmbedding"]
        if not targets:
            self._emb_graph = "off"
            return
        self._emb_probe = {}
        for m in targets:
            def hook(mod, args, _probe=self._emb_probe):
                if len(args) == 1 and isinstance(args[0], torch.Tensor) and id(mod) not in _probe:
                    _probe[id(mod)] = (mod, args[0].detach().clone())
                    mod._fast_probe_handle.remove()
            m._fast_probe_handle = m.register_forward_pre_hook(hook)
        self._emb_graph = "probing"

    def _finish_embedding_graph(self) -> None:
        """After the probed step: capture the recorded transformers as CUDA graphs (eager on failure)."""
        if self._emb_graph != "probing":
            return
        self._emb_graph = "done"
        for mod, sample in self._emb_probe.values():
            if hasattr(mod, "_fast_probe_handle"):
                mod._fast_probe_handle.remove()
                del mod._fast_probe_handle
            try:
                GraphedForward(mod, sample)
                info(f"[fast] transformer embedding: CUDA graphs captured for input {tuple(sample.shape)}")
            except Exception as exc:  # pragma: no cover - GPU only
                warning(f"[fast] transformer embedding CUDA graph failed ({type(exc).__name__}: {exc}); eager")
        self._emb_probe = {}

    # ---------- per-sample caches ----------

    def _ids_pair(self, batch):
        ids = getattr(batch, "_ids", None)
        if ids is None or len(ids) == 0:
            return None, None
        cached = getattr(batch, "_fast_ids", None)
        if cached is not None:
            return cached
        ids_np = np.ascontiguousarray(np.asarray(ids), dtype=np.int64)
        host = torch.from_numpy(ids_np)
        if self._on_cuda:
            host = host.pin_memory()
        pair = (ids_np, host.to(self.device, non_blocking=True))
        try:
            batch._fast_ids = pair
        except AttributeError:
            pass
        return pair

    def _latent(self, batch) -> torch.Tensor:
        def compute(rows=None):
            theta = self._to_tensor(batch[f"{self.theta_key}.value"], self.device)
            theta = theta if rows is None else theta[rows]
            return self.simulator_instance.inverse(theta, mode="standard_normal").double()

        ids_np, ids = self._ids_pair(batch)
        return compute() if ids is None else self._latent_rows.get(ids_np, ids, compute)

    def _fixed_summary(self, batch) -> torch.Tensor:
        def compute(rows=None):
            conditions = self._conditions(batch)
            n = len(batch) if rows is None else int(rows.sum())
            chunks = []
            for i in range(0, n, self.embed_chunk):
                part = {k: (v if rows is None else v[rows])[i:i + self.embed_chunk]
                        for k, v in conditions.items()}
                chunks.append(self._summary("conditional", part).float())
            return torch.cat(chunks)

        ids_np, ids = self._ids_pair(batch)
        if ids is None:
            return compute()
        if self._summary_stale:
            self._summary_rows.clear()
            self._summary_stale = False
        return self._summary_rows.get(ids_np, ids, compute)
