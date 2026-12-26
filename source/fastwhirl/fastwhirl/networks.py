"""FastWhirl neural networks: TwinWorldModel, deployable Actor (STE-Tanh), and TwinCritic."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .config import FastWhirlConfig
from .dynamics_math import Q, QD, full_features, integrate_physical, physical_features
from .geometry import HandObjectGeometry


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(x.abs())


class RunningNorm(nn.Module):
    """Streaming feature normalizer updated exclusively from real simulator transitions."""

    def __init__(self, dim: int, eps: float = 1e-2, max_window: float | None = None):
        super().__init__()
        self.eps = eps
        self.max_window = float(max_window) if max_window is not None else None
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("variance", torch.ones(dim))
        self.register_buffer("count", torch.tensor(0.0, dtype=torch.float64))

    @torch.no_grad()
    def update(self, x: torch.Tensor, distributed=None) -> None:
        if self.max_window is None and self.count >= 2e8:
            return
        x = x.reshape(-1, x.shape[-1])
        if not torch.isfinite(x).all():
            raise FloatingPointError("Nonfinite real normalization sample")
        n = len(x)
        mean = x.mean(0)
        var = x.var(0, unbiased=False)
        if distributed is not None:
            n, mean, var = distributed.moments(n, mean, var)
        eff_old = torch.clamp_max(self.count, self.max_window) if self.max_window is not None else self.count
        total = eff_old + n
        delta = mean - self.mean
        self.variance.copy_((self.variance * eff_old + var * n + delta.square() * eff_old * n / total) / total)
        self.mean.add_(delta * (n / total))
        self.count.add_(n)

    @property
    def std(self) -> torch.Tensor:
        return (self.variance + self.eps**2).sqrt()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


def _build_mlp(input_dim: int, hidden: tuple[int, ...], output_dim: int, layer_norm: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    for width in hidden:
        layers.append(nn.Linear(input_dim, width))
        if layer_norm:
            layers.extend((nn.LayerNorm(width), nn.SiLU()))
        else:
            layers.append(nn.ELU())
        input_dim = width
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


def _run_mlp(net: nn.Module, x: torch.Tensor, amp: str) -> torch.Tensor:
    if amp == "none":
        return net(x)
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        return net(x).float()


class TwinWorldModel(nn.Module):
    """Contact-aware differentiable twin world models predicting 54-D physical state increments."""

    def __init__(self, context_dim: int, cfg: FastWhirlConfig, geometry_spec: dict):
        super().__init__()
        self.amp = cfg.amp
        self.ensemble_size = int(cfg.wm_ensemble)
        self.control_dt = float(cfg.control_dt)
        self.geometry = HandObjectGeometry(geometry_spec)
        # 57 physical features + 21 joint targets + 42 tracking errors + 300 local geometry + context
        in_dim = 57 + 21 + 42 + context_dim + self.geometry.feature_dim
        self.input_norm = RunningNorm(in_dim, max_window=cfg.wm_norm_window)
        self.delta_norm = RunningNorm(54, eps=1e-4, max_window=cfg.wm_norm_window)
        self.register_buffer("context_scale", torch.ones(context_dim))
        self.nets = nn.ModuleList([_build_mlp(in_dim, cfg.wm_hidden, 54, layer_norm=True) for _ in range(self.ensemble_size)])
        for m in self.nets:
            nn.init.normal_(m[-1].weight, std=1e-3)
            nn.init.zeros_(m[-1].bias)

    def inputs(
        self,
        s: torch.Tensor,
        target: torch.Tensor,
        context: torch.Tensor,
        geo_features: torch.Tensor | None = None,
        obj_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q_err = target - s[:, Q]
        q_drive = q_err - self.control_dt * s[:, QD]
        geo = self.geometry(s, obj_ids=obj_ids) if geo_features is None else geo_features
        return torch.cat((physical_features(s), target, q_err, q_drive, geo, context / self.context_scale), -1)

    def _member_impl(
        self,
        m_idx: int,
        s: torch.Tensor,
        target: torch.Tensor,
        context: torch.Tensor,
        geo_features: torch.Tensor,
    ) -> torch.Tensor:
        x_norm = self.input_norm(self.inputs(s, target, context, geo_features=geo_features))
        delta = _run_mlp(self.nets[m_idx], x_norm, self.amp)
        return integrate_physical(s, delta * self.delta_norm.std + self.delta_norm.mean)

    def enable_compilation(self) -> None:
        m_tr, m_im = [], []
        for idx in range(self.ensemble_size):
            @torch.compile
            def _mt(s, target, context, geo_features, _i=idx):
                return self._member_impl(_i, s, target, context, geo_features)

            @torch.compile
            def _mi(s, target, context, geo_features, _i=idx):
                return self._member_impl(_i, s, target, context, geo_features)

            m_tr.append(_mt)
            m_im.append(_mi)
        object.__setattr__(self, "_compiled_member_train", tuple(m_tr))
        object.__setattr__(self, "_compiled_member_imagine", tuple(m_im))

    def forward_member(
        self,
        m_idx: int,
        s: torch.Tensor,
        target: torch.Tensor,
        context: torch.Tensor,
        geo_features: torch.Tensor | None = None,
        obj_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if geo_features is not None:
            if self.nets[m_idx][0].weight.requires_grad:
                comps = getattr(self, "_compiled_member_train", None)
                if comps is not None:
                    return comps[m_idx](s, target, context, geo_features)
            elif target.requires_grad:
                comps = getattr(self, "_compiled_member_imagine", None)
                if comps is not None:
                    return comps[m_idx](s, target, context, geo_features)
        if geo_features is None:
            geo_features = self.geometry(s, obj_ids=obj_ids)
        return self._member_impl(m_idx, s, target, context, geo_features)

    def forward(
        self,
        s: torch.Tensor,
        target: torch.Tensor,
        context: torch.Tensor,
        geo_features: torch.Tensor | None = None,
        obj_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mean prediction across twin members (used for open-loop diagnostics)."""
        if geo_features is None:
            geo_features = self.geometry(s, obj_ids=obj_ids)
        x_norm = self.input_norm(self.inputs(s, target, context, geo_features=geo_features))
        deltas = [_run_mlp(m, x_norm, self.amp) for m in self.nets]
        delta_mean = torch.stack(deltas, dim=0).mean(dim=0)
        return integrate_physical(s, delta_mean * self.delta_norm.std + self.delta_norm.mean)


class _AsymmetricSteTanh(torch.autograd.Function):
    """Exact 1 - y^2 slope when pushing deeper into saturation; floored slope when pulling back toward 0."""

    @staticmethod
    def forward(ctx, z: torch.Tensor, min_slope: float) -> torch.Tensor:
        y = z.tanh()
        ctx.save_for_backward(z, y)
        ctx.min_slope = float(min_slope)
        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        z, y = ctx.saved_tensors
        natural = 1.0 - y.square()
        floored = natural.clamp_min(ctx.min_slope)
        unsaturating = (z * grad_output) > 0
        slope = torch.where(unsaturating, floored, natural)
        return grad_output * slope, None


class Actor(nn.Module):
    """Deployable 10x124 observation-history policy (no privileged state or object mesh at execution)."""

    def __init__(self, cfg: FastWhirlConfig):
        super().__init__()
        self.amp = cfg.amp
        self.tanh_grad_floor = float(cfg.tanh_grad_floor)
        self.obs_norm = RunningNorm(124)
        self.net = _build_mlp(124 * cfg.history, cfg.actor_hidden, 21, layer_norm=False)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.zero_()

    def enable_compilation(self) -> None:
        @torch.compile
        def _logits_train(history):
            return _run_mlp(self.net, self.obs_norm(history).flatten(1), self.amp)

        object.__setattr__(self, "_compiled_logits_train", _logits_train)

    def logits(self, history: torch.Tensor) -> torch.Tensor:
        comp = getattr(self, "_compiled_logits_train", None)
        if comp is not None and torch.is_grad_enabled() and self.net[0].weight.requires_grad and history.shape[0] >= 1024:
            return comp(history)
        return _run_mlp(self.net, self.obs_norm(history).flatten(1), self.amp)

    def forward_with_logits(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.logits(history)
        if self.tanh_grad_floor > 0.0 and z.requires_grad and not torch.jit.is_tracing():
            return _AsymmetricSteTanh.apply(z, self.tanh_grad_floor), z
        return z.tanh(), z

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        action, _ = self.forward_with_logits(history)
        return action

    def sample(self, history: torch.Tensor, noise_std: float) -> torch.Tensor:
        logits = self.logits(history)
        return (logits + noise_std * torch.randn_like(logits)).tanh()


class TwinCritic(nn.Module):
    """Twin 101-bin symlog two-hot distributional value networks with local contact geometry."""

    def __init__(self, context_dim: int, cfg: FastWhirlConfig, geometry_spec: dict):
        super().__init__()
        self.amp = cfg.amp
        self.num_bins = int(cfg.critic_bins)
        self.symlog_max = float(cfg.critic_symlog_max)
        self.geometry = HandObjectGeometry(geometry_spec)
        in_dim = 177 + context_dim + self.geometry.feature_dim
        self.input_norm = RunningNorm(in_dim)
        self.register_buffer("context_scale", torch.ones(context_dim))
        self.net1 = _build_mlp(in_dim, cfg.critic_hidden, self.num_bins, layer_norm=True)
        self.net2 = _build_mlp(in_dim, cfg.critic_hidden, self.num_bins, layer_norm=True)
        for net in (self.net1, self.net2):
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
        bins = torch.linspace(-self.symlog_max, self.symlog_max, self.num_bins)
        self.register_buffer("bins", bins)
        self.register_buffer("symexp_bins", symexp(bins))

    def inputs(
        self,
        s: torch.Tensor,
        context: torch.Tensor,
        geo_features: torch.Tensor | None = None,
        obj_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        geo = self.geometry(s, obj_ids=obj_ids) if geo_features is None else geo_features
        return torch.cat((full_features(s), geo, context / self.context_scale), -1)

    def _value_from_logits(self, raw: torch.Tensor) -> torch.Tensor:
        return (F.softmax(raw, dim=-1) * self.symexp_bins).sum(dim=-1)

    def _two_hot_ce(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        y = symlog(targets).clamp(-self.symlog_max, self.symlog_max)
        step = (2.0 * self.symlog_max) / (self.num_bins - 1)
        pos = (y + self.symlog_max) / step
        below = pos.floor().long().clamp(0, self.num_bins - 2)
        above = below + 1
        w_above = (pos - below.to(pos.dtype)).clamp(0.0, 1.0)
        w_below = 1.0 - w_above
        log_probs = F.log_softmax(logits, dim=-1)
        lp_below = log_probs.gather(-1, below.unsqueeze(-1)).squeeze(-1)
        lp_above = log_probs.gather(-1, above.unsqueeze(-1)).squeeze(-1)
        return -(w_below * lp_below + w_above * lp_above)

    def forward_from_normed(self, x_norm: torch.Tensor) -> torch.Tensor:
        v1 = self._value_from_logits(_run_mlp(self.net1, x_norm, self.amp))
        v2 = self._value_from_logits(_run_mlp(self.net2, x_norm, self.amp))
        return torch.minimum(v1, v2)

    def _loss_from_normed_impl(self, x_norm: torch.Tensor, targets: torch.Tensor):
        out1 = _run_mlp(self.net1, x_norm, self.amp)
        out2 = _run_mlp(self.net2, x_norm, self.amp)
        v1 = self._value_from_logits(out1)
        v2 = self._value_from_logits(out2)
        loss = 0.5 * (self._two_hot_ce(out1, targets) + self._two_hot_ce(out2, targets))
        return loss, torch.minimum(v1, v2).detach(), (v1 - v2).abs().detach()

    def enable_compilation(self, include_loss: bool = True) -> None:
        @torch.compile
        def _fwd_nograd(s, context, geo_features):
            return self.forward_from_normed(self.input_norm(self.inputs(s, context, geo_features=geo_features)))

        object.__setattr__(self, "_compiled_fwd_nograd", _fwd_nograd)
        if include_loss:
            @torch.compile
            def _fwd_imagine(s, context, geo_features):
                return self.forward_from_normed(self.input_norm(self.inputs(s, context, geo_features=geo_features)))

            @torch.compile(dynamic=True)
            def _loss_comp(x_norm, targets):
                return self._loss_from_normed_impl(x_norm, targets)

            object.__setattr__(self, "_compiled_fwd_imagine", _fwd_imagine)
            object.__setattr__(self, "_compiled_loss_from_normed", _loss_comp)

    def loss_from_normed(self, x_norm: torch.Tensor, targets: torch.Tensor):
        comp = getattr(self, "_compiled_loss_from_normed", None)
        if comp is not None and self.net1[0].weight.requires_grad and x_norm.shape[0] >= 64:
            return comp(x_norm, targets)
        return self._loss_from_normed_impl(x_norm, targets)

    def forward(
        self,
        s: torch.Tensor,
        context: torch.Tensor,
        geo_features: torch.Tensor | None = None,
        obj_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if geo_features is not None and s.shape[0] >= 1024:
            if not torch.is_grad_enabled():
                comp_ng = getattr(self, "_compiled_fwd_nograd", None)
                if comp_ng is not None:
                    return comp_ng(s, context, geo_features)
            elif s.requires_grad and not self.net1[0].weight.requires_grad:
                comp_im = getattr(self, "_compiled_fwd_imagine", None)
                if comp_im is not None:
                    return comp_im(s, context, geo_features)
        x_norm = self.input_norm(self.inputs(s, context, geo_features=geo_features, obj_ids=obj_ids))
        return self.forward_from_normed(x_norm)
