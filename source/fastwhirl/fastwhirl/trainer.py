"""FastWhirl trainer: independent twin world model fitting, CRN Twin-MinG BPTT, and TwinCritic updates."""

from __future__ import annotations

from contextlib import contextmanager
import copy
from dataclasses import asdict
import math
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

from .config import FastWhirlConfig, PerceptionNoiseCfg
from .distributed import Distributed
from .dynamics_math import (
    COUNT,
    GOAL_ROT,
    POS,
    ROT,
    TIME,
    action_target,
    advance,
    goal_event_ste,
    physical_delta,
    push_history,
    quat_conjugate,
    quat_mul,
    quat_unique,
    reward,
    rotation_log,
    sample_xy_goal,
)
from .networks import Actor, TwinCritic, TwinWorldModel
from .sensors import observe

CHECKPOINT_VERSION = 1
IMAGINATION_PROTOCOL = "fastwhirl_twin_ming_v1"


def _imagined_continuation(state: torch.Tensor, next_physical: torch.Tensor, survival_width: float) -> torch.Tensor:
    survival = torch.sigmoid((0.3 - next_physical[:, POS].norm(dim=-1)) / survival_width)
    return survival * (state[:, COUNT].squeeze(-1) < 50)


@contextmanager
def _frozen(*models):
    saved = [(p, p.requires_grad) for m in models if m is not None for p in m.parameters()]
    for p, _ in saved:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, requires in saved:
            p.requires_grad_(requires)


def _lambda_returns(
    rewards: torch.Tensor,
    continuation: torch.Tensor,
    values: torch.Tensor,
    gamma: float,
    lam: float,
) -> torch.Tensor:
    result = []
    acc = values[-1]
    for t in reversed(range(len(rewards))):
        acc = rewards[t] + gamma * continuation[t] * ((1.0 - lam) * values[t + 1] + lam * acc)
        result.append(acc)
    return torch.stack(result[::-1])


def _checked_step(model: nn.Module, optimizer, *, value_clip: bool = False, distributed=None, max_norm: float = 1.0) -> float:
    if distributed is not None:
        distributed.gradients(model)
    norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm, error_if_nonfinite=True)
    if value_clip:
        nn.utils.clip_grad_value_(model.parameters(), 0.1)
    optimizer.step()
    return float(norm)


def _actor_ramp(iteration: int, warmup: int, duration: int) -> float:
    if iteration < warmup:
        return 0.0
    return min((iteration - warmup + 1) / max(1, duration), 1.0)


def _exploration_schedule(iteration: int, cfg: FastWhirlConfig) -> float:
    if iteration <= cfg.exploration_anneal_start:
        val = float(cfg.exploration)
    elif iteration >= cfg.exploration_anneal_end:
        val = float(cfg.exploration_end)
    else:
        span = max(1, cfg.exploration_anneal_end - cfg.exploration_anneal_start)
        frac = (iteration - cfg.exploration_anneal_start) / span
        val = float(cfg.exploration_end + (cfg.exploration - cfg.exploration_end) * 0.5 * (1.0 + math.cos(math.pi * frac)))
    return max(float(cfg.exploration_floor), val)


def _progress_schedule(iteration: int, cfg: FastWhirlConfig) -> float:
    w = float(cfg.progress_shaping_weight)
    if w <= 0.0 or iteration >= cfg.progress_anneal_end:
        return 0.0
    if iteration <= cfg.progress_anneal_start:
        return w
    frac = (iteration - cfg.progress_anneal_start) / max(1, cfg.progress_anneal_end - cfg.progress_anneal_start)
    return float(w * 0.5 * (1.0 + math.cos(math.pi * frac)))


def _make_state_autoclip_hook(floor: float, p90_mult: float):
    def _hook(g: torch.Tensor) -> torch.Tensor:
        norms = g.norm(dim=-1, keepdim=True)
        if p90_mult > 0.0 and g.shape[0] > 1:
            dyn_c = (p90_mult * torch.quantile(norms.detach().squeeze(-1).float(), 0.90)).clamp_min(floor).to(g.dtype)
        else:
            dyn_c = floor
        return g * (dyn_c / norms.clamp_min(dyn_c))

    return _hook


class FastWhirlTrainer:
    """Single-GPU / distributed trainer for FastWhirl contact-aware Twin-MinG world models."""

    def __init__(
        self,
        cfg: FastWhirlConfig,
        noise_cfg: PerceptionNoiseCfg,
        context: torch.Tensor,
        limits: torch.Tensor,
        base_inverse: torch.Tensor,
        device,
        episode_steps: int = 400,
        distributed: Distributed | None = None,
        geometry_spec: dict | None = None,
        obj_ids: torch.Tensor | None = None,
    ):
        if geometry_spec is None:
            raise ValueError("FastWhirl requires authored hand-object geometry metadata")
        self.cfg, self.noise_cfg = cfg, noise_cfg
        self.context, self.limits, self.base_inverse = context, limits, base_inverse
        self.obj_ids = obj_ids.to(device=device, dtype=torch.long) if obj_ids is not None else None
        self.device, self.episode_steps = device, episode_steps
        self.distributed = distributed or Distributed(device)
        self.geometry_spec = geometry_spec

        self.wm = TwinWorldModel(context.shape[-1], cfg, geometry_spec).to(device)
        self.actor = Actor(cfg).to(device)
        self.critic = TwinCritic(context.shape[-1], cfg, geometry_spec).to(device)
        if cfg.compile_geometry:
            self.wm.geometry.enable_compilation()
            self.critic.geometry.enable_compilation()

        with torch.no_grad():
            scale = self.distributed.reduce(context.abs().mean(0)).clamp_min(1e-12)
            self.wm.context_scale.copy_(scale)
            self.critic.context_scale.copy_(scale)
        self.distributed.broadcast_models(self.wm, self.actor, self.critic)

        self.critic_target = TwinCritic(context.shape[-1], cfg, geometry_spec).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_target.eval().requires_grad_(False)

        self.actor_ema = copy.deepcopy(self.actor).requires_grad_(False)
        self.actor_ema.eval()

        use_fused = torch.device(device).type == "cuda" and cfg.compile_models
        self.opt_wm = torch.optim.AdamW(
            self.wm.parameters(),
            lr=cfg.learning_rate * cfg.wm_lr_scale,
            betas=(0.9, cfg.wm_beta2),
            weight_decay=cfg.wm_weight_decay,
            fused=use_fused,
        )
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=cfg.learning_rate, betas=(0.9, 0.95), fused=use_fused)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.learning_rate, fused=use_fused)

        if cfg.compile_models:
            self.wm.enable_compilation()
            self.actor.enable_compilation()
            self.critic.enable_compilation(include_loss=True)
            self.critic_target.enable_compilation(include_loss=False)

        self.iteration = 0
        self.step_credit = 0.0
        self.real_steps = 0
        self.optimizer_steps = dict(wm=0, actor=0, critic=0)
        self._last_imagine_stats: dict[str, float] = {}
        self._last_imagine_geo: torch.Tensor | None = None

    def current_exploration(self) -> float:
        return _exploration_schedule(self.iteration, self.cfg)

    def sync_models(self):
        return (self.wm, self.actor, self.critic, self.critic_target, self.actor_ema)

    @torch.no_grad()
    def _update_critic_target(self) -> None:
        decay = float(self.cfg.critic_ema_decay)
        for p_tgt, p_src in zip(self.critic_target.parameters(), self.critic.parameters()):
            p_tgt.lerp_(p_src, 1.0 - decay)
        for b_tgt, b_src in zip(self.critic_target.buffers(), self.critic.buffers()):
            b_tgt.copy_(b_src)

    @torch.no_grad()
    def _update_actor_ema(self) -> None:
        tau = float(self.cfg.actor_ema_decay)
        for p_e, p_a in zip(self.actor_ema.parameters(), self.actor.parameters()):
            p_e.mul_(tau).add_(p_a, alpha=1.0 - tau)
        for b_e, b_a in zip(self.actor_ema.buffers(), self.actor.buffers()):
            b_e.copy_(b_a)

    @torch.no_grad()
    def update_real_statistics(self, state, target, nxt, observation, env_ids=None) -> None:
        ctx = self.context[env_ids] if env_ids is not None else self.context
        oids = self.obj_ids[env_ids] if (env_ids is not None and self.obj_ids is not None) else self.obj_ids
        geo_feat = self.wm.geometry(state, oids)
        self.wm.input_norm.update(self.wm.inputs(state, target, ctx, geo_features=geo_feat, obj_ids=oids), self.distributed)
        self.wm.delta_norm.update(physical_delta(state, nxt), self.distributed)
        self.actor.obs_norm.update(observation, self.distributed)
        self.critic.input_norm.update(self.critic.inputs(state, ctx, geo_features=geo_feat, obj_ids=oids), self.distributed)

    def wm_update(self, replay) -> dict[str, float]:
        """Train each twin world model independently on separate 8-step replay batches."""
        cfg = self.cfg
        ens_n = self.wm.ensemble_size
        chunk_size = cfg.wm_microbatch or cfg.microbatch
        self.opt_wm.zero_grad(set_to_none=True)
        loss_total = 0.0
        physical_totals = torch.zeros(6, device=self.device)
        geometry_totals = torch.zeros(5, device=self.device)
        floor = torch.tensor(
            [0.003] * 21 + [0.05] * 21 + [0.003] * 3 + [0.005] * 3 + [0.02] * 3 + [0.05] * 3,
            device=self.device,
        )
        scale = torch.maximum(self.wm.delta_norm.std, floor)
        grp_w = torch.tensor([0.65, 0.65, 1.15, 1.85, 0.80, 1.30], device=self.device) * (6.0 / 6.40)
        huber_d = float(cfg.wm_huber_delta)
        wm_hook = _make_state_autoclip_hook(cfg.wm_state_grad_clip, 3.0) if cfg.wm_state_grad_clip > 0.0 else None

        for m_i in range(ens_n):
            batch = replay.sample(cfg.wm_batch, cfg.wm_window)
            for begin in range(0, cfg.wm_batch, chunk_size):
                w = {k: v[begin : begin + chunk_size] for k, v in batch.items()}
                context = self.context[w["env_id"]]
                limits = self.limits[w["env_id"]]
                obj_ids = self.obj_ids[w["env_id"]] if self.obj_ids is not None else None
                s = w["state"][:, 0]
                geo_feat = self.wm.geometry(s, obj_ids)
                with torch.no_grad():
                    b_c, t_c = w["next_physical"].shape[:2]
                    oid_flat = obj_ids[:, None].expand(b_c, t_c).reshape(b_c * t_c) if obj_ids is not None else None
                    flat_ro = self.wm.geometry.readout_fast(w["next_physical"].reshape(b_c * t_c, -1), oid_flat)
                    shaped_ro = tuple(x.view(b_c, t_c, *x.shape[1:]) for x in flat_ro)
                    actual_readouts = [tuple(x[:, t] for x in shaped_ro) for t in range(t_c)]

                loss = 0.0
                for t in range(cfg.wm_window):
                    target = action_target(s, w["action"][:, t], limits, cfg)
                    pred = self.wm.forward_member(m_i, s, target, context, geo_features=geo_feat, obj_ids=obj_ids)
                    if wm_hook is not None and pred.requires_grad:
                        pred.register_hook(wm_hook)

                    err = physical_delta(w["next_physical"][:, t], pred) / scale
                    mse_groups = torch.stack([p.detach().square().mean(-1) for p in err.split((21, 21, 3, 3, 3, 3), -1)], -1)
                    physical_totals += (mse_groups * w["mask"][:, t, None]).sum(0) / (cfg.wm_batch * ens_n)

                    elem = (2.0 * huber_d * huber_d) * (torch.sqrt(1.0 + (err / huber_d).square()) - 1.0)
                    grps = torch.stack([p.mean(-1) for p in elem.split((21, 21, 3, 3, 3, 3), -1)], -1)
                    step_loss = (grps * grp_w).mean(-1)

                    pred_readout, next_geo_feat = self.wm.geometry.readout_and_features(pred, obj_ids)
                    geometric = self.wm.geometry.loss_from_readouts(pred_readout, actual_readouts[t])
                    geo_robust = 18.0 * (torch.sqrt(1.0 + geometric / 9.0) - 1.0)
                    step_loss = step_loss + cfg.geometry_loss_weight * geo_robust.mean(-1)
                    geometry_totals += (geometric.detach() * w["mask"][:, t, None]).sum(0) / (cfg.wm_batch * ens_n)

                    loss = loss + (cfg.wm_step_decay**t) * (step_loss * w["mask"][:, t]).sum() / cfg.wm_batch
                    s = torch.cat((pred, target, s[:, 76:]), -1)
                    geo_feat = next_geo_feat

                loss.backward()
                loss_total += float(loss.detach()) / ens_n

        self.distributed.gradients(self.wm)
        member_norms = [
            float(nn.utils.clip_grad_norm_(m.parameters(), cfg.wm_grad_clip, error_if_nonfinite=True))
            for m in self.wm.nets
        ]
        self.opt_wm.step()
        self.optimizer_steps["wm"] += 1

        metrics = {"wm_loss": loss_total / cfg.wm_window, "wm_grad_norm": sum(member_norms) / len(member_norms)}
        for name, val in zip(
            ("joint_position", "joint_velocity", "object_position", "object_rotation", "object_velocity", "object_omega"),
            physical_totals,
        ):
            metrics["wm_loss_" + name] = float(val) / cfg.wm_window
        for name, val in zip(
            ("point_position", "point_velocity", "relative_position", "relative_velocity", "surface_gap"),
            geometry_totals,
        ):
            metrics["wm_loss_" + name] = float(val) / cfg.wm_window
        return metrics

    def _imagine_branch(
        self,
        batch: dict[str, torch.Tensor],
        m_idx: int,
        context: torch.Tensor,
        limits: torch.Tensor,
        base_inv: torch.Tensor,
        obj_ids: torch.Tensor | None,
        init_geo_feat: torch.Tensor,
        init_val: torch.Tensor,
        prog_w: float,
    ):
        cfg = self.cfg
        s = batch["state"]
        history = batch["history"]
        sensors = {k[7:]: v for k, v in batch.items() if k.startswith("sensor/")}
        geo_feat = init_geo_feat
        oid_kw = {"obj_ids": obj_ids} if obj_ids is not None else {}
        actor_hook = _make_state_autoclip_hook(cfg.state_grad_clip, cfg.autoclip_p90_mult) if cfg.state_grad_clip > 0.0 else None

        states = [s]
        geo_feats = [geo_feat.detach()]
        rewards, continuations, valid = [], [], []
        values = [init_val]
        actor_rewards, actor_values = [], [init_val]
        alive = torch.ones(len(s), device=self.device)
        logit_reg_total = torch.zeros_like(alive)
        ended = torch.zeros_like(alive, dtype=torch.bool)

        for t in range(cfg.horizon):
            action, raw_logits = self.actor.forward_with_logits(history)
            target = action_target(s, action, limits, cfg)
            nxt = self.wm.forward_member(m_idx, s, target, context, geo_features=geo_feat, **oid_kw)
            if actor_hook is not None and nxt.requires_grad:
                nxt.register_hook(actor_hook)

            ticks_ste, reached_bool, comp_ste = goal_event_ste(
                s, nxt, cfg, episode_steps=self.episode_steps, ste_scale=cfg.hold_ste_scale
            )
            r = reward(s, nxt, action, cfg, success_override=comp_ste)
            if prog_w > 0.0:
                err_prev = rotation_log(quat_mul(s[..., ROT], quat_conjugate(s[..., GOAL_ROT]))).norm(dim=-1)
                err_next = rotation_log(quat_mul(nxt[..., ROT], quat_conjugate(s[..., GOAL_ROT]))).norm(dim=-1)
                in_palm = torch.sigmoid((0.22 - nxt[:, POS].norm(dim=-1).detach()) / 0.02)
                r = r + prog_w * in_palm * (err_prev - err_next)

            timeout = s[:, TIME].squeeze(-1) <= (1.0 / self.episode_steps + 1e-7)
            continuation = _imagined_continuation(s, nxt, cfg.survival_width)
            count_limit = s[:, COUNT].squeeze(-1) >= 50
            goal = quat_unique(quat_mul(base_inv, sample_xy_goal(s[:, GOAL_ROT])))
            s = advance(s, nxt, action, target, goal, cfg, self.episode_steps, event_override=(ticks_ste, reached_bool))
            obs, sensors = observe(s, sensors, limits, self.noise_cfg)
            history = push_history(history, obs)

            geo_feat = self.wm.geometry(s, obj_ids)
            value = self.critic(s, context, geo_features=geo_feat, **oid_kw)
            with torch.no_grad():
                target_value = self.critic_target(s, context, geo_features=geo_feat, **oid_kw).detach()

            active = ~ended
            valid.append(active)
            if cfg.logit_bound_weight > 0.0:
                excess = F.relu(raw_logits.abs() - cfg.logit_bound_margin).square().sum(-1)
                logit_reg_total = logit_reg_total + (cfg.gamma**t) * alive.detach() * active.to(alive.dtype) * (
                    cfg.control_dt * cfg.logit_bound_weight * excess
                )

            actor_rewards.append(torch.where(active, r + cfg.gamma * continuation * timeout * value, torch.zeros_like(r)))
            actor_values.append(value)
            rewards.append(torch.where(active, r.detach() + cfg.gamma * continuation.detach() * timeout * target_value, 0.0))
            continuations.append(continuation * (~timeout) * active)
            ended = ended | timeout | count_limit
            alive = alive * continuation * (~timeout)
            states.append(s)
            geo_feats.append(geo_feat.detach())
            values.append(target_value)

        actor_ret = _lambda_returns(
            torch.stack(actor_rewards), torch.stack(continuations), torch.stack(actor_values), cfg.gamma, cfg.actor_lam
        )
        objective = actor_ret[0] - logit_reg_total
        with torch.no_grad():
            targets = _lambda_returns(
                torch.stack(rewards), torch.stack([c.detach() for c in continuations]), torch.stack(values), cfg.gamma, cfg.lam
            )
        return (
            objective,
            torch.stack(states[:-1]).detach(),
            targets.detach(),
            torch.stack(valid),
            torch.stack(geo_feats[:-1]),
            float(alive.detach().mean()),
        )

    def imagine(self, batch: dict[str, torch.Tensor]):
        """Dual-branch Common-Random-Numbers Twin-MinG pessimistic rollout."""
        cfg = self.cfg
        ens_n = self.wm.ensemble_size
        s0 = batch["state"]
        ids = batch["env_id"]
        context, limits, base_inv = self.context[ids], self.limits[ids], self.base_inverse[ids]
        obj_ids = self.obj_ids[ids] if self.obj_ids is not None else None
        oid_kw = {"obj_ids": obj_ids} if obj_ids is not None else {}
        init_geo_feat = self.wm.geometry(s0, obj_ids)
        with torch.no_grad():
            init_val = self.critic_target(s0, context, geo_features=init_geo_feat, **oid_kw).detach()
        prog_w = _progress_schedule(self.iteration, cfg)

        dev_obj = torch.device(self.device)
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(dev_obj) if dev_obj.type == "cuda" else None

        branch_objs, branch_states, branch_targets, branch_valids, branch_geos, branch_alives = [], [], [], [], [], []
        for m_i in range(ens_n):
            if m_i > 0:
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, dev_obj)
            obj_i, st_i, tgt_i, val_i, geo_i, alive_i = self._imagine_branch(
                batch, m_i, context, limits, base_inv, obj_ids, init_geo_feat, init_val, prog_w
            )
            branch_objs.append(obj_i)
            branch_states.append(st_i)
            branch_targets.append(tgt_i)
            branch_valids.append(val_i)
            branch_geos.append(geo_i)
            branch_alives.append(alive_i)

        if ens_n == 1:
            objective = branch_objs[0]
            ret_spread = torch.zeros_like(objective)
            states, targets, valid, geo_cat = branch_states[0], branch_targets[0], branch_valids[0], branch_geos[0]
        else:
            obj_stack = torch.stack(branch_objs, dim=0)
            beta = float(cfg.wm_ming_beta)
            if ens_n == 2:
                diff = obj_stack[0] - obj_stack[1]
                ret_spread = diff.abs()
                objective = 0.5 * (obj_stack[0] + obj_stack[1]) - beta * torch.sqrt(diff.square() + 1e-6)
            else:
                obj_mean = obj_stack.mean(dim=0)
                ret_var = (obj_stack - obj_mean.unsqueeze(0)).square().mean(dim=0)
                ret_spread = 2.0 * ret_var.clamp_min(0.0).sqrt()
                objective = obj_mean - beta * (2.0 * (ret_var + 1e-6).sqrt())

            # Combine branch rollouts evenly across members for Critic fitting; average real t=0 targets.
            b_size = len(s0)
            t0_mean = torch.stack([t[0] for t in branch_targets], dim=0).mean(dim=0)
            edges = [i * b_size // ens_n for i in range(ens_n + 1)]
            st_parts, tgt_parts, val_parts, geo_parts = [], [], [], []
            for m_i in range(ens_n):
                lo, hi = edges[m_i], edges[m_i + 1]
                st_parts.append(branch_states[m_i][:, lo:hi])
                tp = branch_targets[m_i][:, lo:hi].clone()
                tp[0] = t0_mean[lo:hi]
                tgt_parts.append(tp)
                val_parts.append(branch_valids[m_i][:, lo:hi])
                geo_parts.append(branch_geos[m_i][:, lo:hi])
            states = torch.cat(st_parts, dim=1)
            targets = torch.cat(tgt_parts, dim=1)
            valid = torch.cat(val_parts, dim=1)
            geo_cat = torch.cat(geo_parts, dim=1)

        self._last_imagine_stats = {
            "imagined_alive_final": float(sum(branch_alives) / ens_n),
            "twin_return_spread": float(ret_spread.detach().mean()),
        }
        self._last_imagine_geo = geo_cat
        return -objective.mean(), states, targets, context, valid

    def policy_update(self, replay) -> dict[str, float]:
        cfg = self.cfg
        actor_chunk = cfg.actor_microbatch or cfg.microbatch
        start = replay.sample(cfg.actor_batch)
        self.opt_wm.zero_grad(set_to_none=True)
        self.opt_critic.zero_grad(set_to_none=True)
        self.opt_actor.zero_grad(set_to_none=True)

        datasets, geo_chunks, oid_chunks = [], [], []
        objective = alive_final = return_spread = 0.0
        with _frozen(self.wm, self.critic, self.critic_target):
            for begin in range(0, cfg.actor_batch, actor_chunk):
                batch = {k: v[begin : begin + actor_chunk] for k, v in start.items()}
                loss, states, targets, context, valid = self.imagine(batch)
                weight = len(batch["state"]) / cfg.actor_batch
                (loss * weight).backward()
                objective += float(loss.detach()) * weight
                alive_final += self._last_imagine_stats["imagined_alive_final"] * weight
                return_spread += self._last_imagine_stats["twin_return_spread"] * weight
                datasets.append((states[valid], targets[valid], context[None].expand(cfg.horizon, -1, -1)[valid]))
                geo_chunks.append(self._last_imagine_geo[valid])
                if self.obj_ids is not None:
                    oid_chunks.append(self.obj_ids[batch["env_id"]][None].expand(cfg.horizon, -1)[valid])

        gn = _checked_step(self.actor, self.opt_actor, value_clip=True, distributed=self.distributed)
        self.optimizer_steps["actor"] += 1
        states, targets, context = (torch.cat([d[i] for d in datasets]) for i in range(3))
        geo_all = torch.cat(geo_chunks)
        oid_all = torch.cat(oid_chunks) if oid_chunks else None
        metrics = self._fit_critic(states, targets, context, geo_all, oid_all)
        self._update_critic_target()

        return {
            "actor_loss": objective,
            "actor_grad_norm": gn,
            "imagined_valid_fraction": len(states) / (cfg.actor_batch * cfg.horizon),
            "imagined_alive_final": alive_final,
            "twin_return_spread": return_spread,
            **metrics,
        }

    def _fit_critic(self, states, targets, context, geo_feats, obj_ids) -> dict[str, float]:
        if targets.requires_grad:
            raise ValueError("Critic targets must be detached before fitting")
        critic_chunk = self.cfg.critic_microbatch or self.cfg.microbatch
        with torch.no_grad():
            parts = []
            for begin in range(0, len(states), critic_chunk):
                gf = geo_feats[begin : begin + critic_chunk]
                oi = obj_ids[begin : begin + critic_chunk] if obj_ids is not None else None
                parts.append(
                    self.critic.input_norm(
                        self.critic.inputs(states[begin : begin + critic_chunk], context[begin : begin + critic_chunk], geo_features=gf, obj_ids=oi)
                    )
                )
            normed_inputs = torch.cat(parts, 0)

        loss_sum_t = torch.zeros((), device=self.device)
        mae_sum_t = torch.zeros((), device=self.device)
        val_sum_t = torch.zeros((), device=self.device)
        gap_sum_t = torch.zeros((), device=self.device)
        num_mb = count_sum = 0
        for _ in range(self.cfg.critic_epochs):
            splits = torch.tensor_split(torch.randperm(len(states), device=self.device), self.cfg.critic_minibatches)
            for idx in splits:
                self.opt_critic.zero_grad(set_to_none=True)
                denominator = self.distributed.batch_denominator(len(idx))
                for chunk in idx.split(critic_chunk):
                    t_chunk = targets[chunk]
                    per_loss, pred_v, twin_gap = self.critic.loss_from_normed(normed_inputs[chunk], t_chunk)
                    loss = per_loss.sum() / denominator
                    loss.backward()
                    loss_sum_t = loss_sum_t + loss.detach()
                    mae_sum_t = mae_sum_t + (pred_v - t_chunk).abs().sum()
                    val_sum_t = val_sum_t + pred_v.sum()
                    gap_sum_t = gap_sum_t + twin_gap.sum()
                    count_sum += len(chunk)
                if not len(idx):
                    per_loss, _, _ = self.critic.loss_from_normed(normed_inputs[:1], targets[:1])
                    (per_loss.sum() * 0).backward()
                _checked_step(self.critic, self.opt_critic, distributed=self.distributed)
                self.optimizer_steps["critic"] += 1
                num_mb += 1

        denom = max(1, count_sum)
        return {
            "critic_loss": float(loss_sum_t) / max(1, num_mb),
            "critic_value_mean": float(val_sum_t) / denom,
            "critic_target_mean": float(targets.mean()),
            "critic_value_mae": float(mae_sum_t) / denom,
            "critic_twin_gap": float(gap_sum_t) / denom,
        }

    def update(self, replay) -> dict[str, float]:
        fraction = min(self.iteration / self.cfg.lr_decay_iters, 1.0)
        lr = self.cfg.learning_rate * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * fraction)))
        for optimizer in (self.opt_actor, self.opt_critic):
            for group in optimizer.param_groups:
                group["lr"] = lr
        for group in self.opt_wm.param_groups:
            group["lr"] = lr * self.cfg.wm_lr_scale
        ramp = _actor_ramp(self.iteration, self.cfg.wm_only_iters, self.cfg.actor_ramp_iters)
        for group in self.opt_actor.param_groups:
            group["lr"] = lr * ramp

        metrics: dict[str, float] = {
            "learning_rate": lr,
            "actor_learning_rate": lr * ramp,
            "actor_ramp": ramp,
            "exploration": self.current_exploration(),
            "progress_shaping_weight": _progress_schedule(self.iteration, self.cfg),
            "event_archive_size": replay.archive_size,
            "actor_event_archive_size": replay.actor_archive_size,
        }
        for _ in range(self.cfg.wm_updates):
            metrics.update(self.wm_update(replay))
        if self.iteration >= self.cfg.wm_only_iters:
            metrics.update(self.policy_update(replay))
            self._update_actor_ema()
        self.iteration += 1
        return metrics

    def save(self, path: Path | str, metadata: dict) -> None:
        if self.distributed.rank != 0:
            raise RuntimeError("Only rank zero writes shared checkpoints")
        cuda_rng = []
        if torch.cuda.is_available():
            if not self.distributed.enabled:
                cuda_rng = torch.cuda.get_rng_state_all()
            elif torch.device(self.device).type == "cuda":
                cuda_rng = [torch.cuda.get_rng_state(self.device)]
        payload = dict(
            version=CHECKPOINT_VERSION,
            imagination_protocol=IMAGINATION_PROTOCOL,
            geometry_spec=self.geometry_spec,
            config=asdict(self.cfg),
            noise_config=asdict(self.noise_cfg),
            metadata=metadata,
            iteration=self.iteration,
            real_steps=self.real_steps,
            step_credit=self.step_credit,
            optimizer_steps=self.optimizer_steps,
            rng_cpu=torch.get_rng_state(),
            rng_cuda=cuda_rng,
            wm=self.wm.state_dict(),
            actor=self.actor.state_dict(),
            actor_ema=self.actor_ema.state_dict(),
            critic=self.critic.state_dict(),
            critic_target=self.critic_target.state_dict(),
            opt_wm=self.opt_wm.state_dict(),
            opt_actor=self.opt_actor.state_dict(),
            opt_critic=self.opt_critic.state_dict(),
        )
        path = Path(path)
        tmp = path.with_suffix(".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)

        # Save lightweight deployable EMA actor checkpoint alongside latest.pt
        slim_ema = {
            "version": CHECKPOINT_VERSION,
            "imagination_protocol": IMAGINATION_PROTOCOL,
            "config": payload["config"],
            "noise_config": payload["noise_config"],
            "metadata": metadata,
            "iteration": self.iteration,
            "real_steps": self.real_steps,
            "actor": payload["actor_ema"],
        }
        ema_p = path.with_name("ema_" + path.name)
        ema_tmp = ema_p.with_suffix(".tmp")
        torch.save(slim_ema, ema_tmp)
        ema_tmp.replace(ema_p)

    def restore(self, payload: dict, metadata: dict, restore_rng: bool = True) -> None:
        if payload.get("version") != CHECKPOINT_VERSION or payload.get("imagination_protocol") != IMAGINATION_PROTOCOL:
            raise ValueError("Incompatible FastWhirl checkpoint version or protocol")
        if payload.get("geometry_spec") != self.geometry_spec:
            raise ValueError("Resume geometry contract changed")
        saved_cfg = FastWhirlConfig(**payload["config"])
        if asdict(saved_cfg) != asdict(self.cfg) or payload["noise_config"] != asdict(self.noise_cfg):
            raise ValueError("Resume configuration changed")
        for key in ("environment_contract", "joint_names", "context_schema", "observation_protocol"):
            if payload["metadata"][key] != metadata[key]:
                raise ValueError(f"Resume contract changed: {key}")
        for name in ("wm", "actor", "actor_ema", "critic", "critic_target", "opt_wm", "opt_actor", "opt_critic"):
            getattr(self, name).load_state_dict(payload[name])
        for name in ("iteration", "real_steps", "step_credit", "optimizer_steps"):
            setattr(self, name, payload[name])
        self.optimizer_steps = dict(self.optimizer_steps)
        if restore_rng:
            torch.set_rng_state(payload["rng_cpu"].cpu())
            if payload["rng_cuda"] and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([s.cpu() for s in payload["rng_cuda"]])

    def warm_start(self, payload: dict, metadata: dict) -> None:
        """Load pretrained WM/Actor/Critic weights onto a new object manifest with fresh optimizers."""
        if payload.get("version") != CHECKPOINT_VERSION or payload.get("imagination_protocol") != IMAGINATION_PROTOCOL:
            raise ValueError("Incompatible FastWhirl checkpoint for warm-start")
        for key in ("environment_contract", "joint_names", "context_schema", "observation_protocol"):
            if payload["metadata"][key] != metadata[key]:
                raise ValueError(f"Warm-start contract changed: {key}")

        def _is_geo_buf(k: str) -> bool:
            return k.startswith("geometry.") or ".geometry." in k

        def _load_preserving_geometry(module: nn.Module, sd: dict) -> None:
            filtered = {k: v for k, v in sd.items() if not _is_geo_buf(k)}
            res = module.load_state_dict(filtered, strict=False)
            if res.unexpected_keys:
                raise RuntimeError(f"Unexpected warm_start keys: {res.unexpected_keys}")
            bad_missing = [k for k in res.missing_keys if not _is_geo_buf(k)]
            if bad_missing:
                raise RuntimeError(f"Missing non-geometry warm_start keys: {bad_missing}")

        for name in ("wm", "actor", "actor_ema", "critic", "critic_target"):
            _load_preserving_geometry(getattr(self, name), payload[name])
