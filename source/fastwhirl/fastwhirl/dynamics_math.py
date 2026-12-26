"""Differentiable SO(3), task reward, consecutive-hold, and state-transition algebra.

Quaternions use XYZW convention; all spatial quantities live in the hand base frame.
The 173-D privileged state packs:
  [0:21]    joint angles q
  [21:42]   joint velocities qd
  [42:45]   object position p
  [45:49]   object quaternion q_obj (XYZW)
  [49:52]   object linear velocity v
  [52:55]   object angular velocity omega
  [55:76]   applied EMA joint targets
  [76:160]  last 4 raw actions (newest first)
  [160:163] goal position
  [163:167] goal quaternion (XYZW)
  [167:168] remaining episode time fraction
  [168:169] consecutive goal count
  [169:172] hand base position in env frame
  [172:173] consecutive qualifying hold steps
"""

from __future__ import annotations

import math
import torch

from .config import FastWhirlConfig, required_hold_steps

Q = slice(0, 21)
QD = slice(21, 42)
POS = slice(42, 45)
ROT = slice(45, 49)
VEL = slice(49, 52)
OMEGA = slice(52, 55)
EMA = slice(55, 76)
ACTIONS = slice(76, 160)
GOAL_POS = slice(160, 163)
GOAL_ROT = slice(163, 167)
TIME = slice(167, 168)
COUNT = slice(168, 169)
BASE_POS = slice(169, 172)
HOLD = slice(172, 173)
STATE_DIM = 173
OBS_DIM = 124


def quat_unique(q: torch.Tensor) -> torch.Tensor:
    q = torch.nn.functional.normalize(q, dim=-1)
    return torch.where(q[..., 3:] < 0, -q, q)


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    return torch.cat((-q[..., :3], q[..., 3:]), dim=-1)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    v = a[..., 3:] * b[..., :3] + b[..., 3:] * a[..., :3] + torch.cross(a[..., :3], b[..., :3], dim=-1)
    w = a[..., 3:] * b[..., 3:] - (a[..., :3] * b[..., :3]).sum(-1, keepdim=True)
    return torch.cat((v, w), dim=-1)


def quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    t = 2.0 * torch.cross(q[..., :3], v, dim=-1)
    return v + q[..., 3:] * t + torch.cross(q[..., :3], t, dim=-1)


def rotation_vector_quat(v: torch.Tensor) -> torch.Tensor:
    angle = v.norm(dim=-1, keepdim=True)
    xyz = 0.5 * torch.sinc(angle / (2.0 * math.pi)) * v
    return torch.cat((xyz, torch.cos(angle / 2.0)), dim=-1)


def rotation_log(q: torch.Tensor) -> torch.Tensor:
    q = quat_unique(q)
    length = q[..., :3].norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(length, q[..., 3:].clamp_min(0.0))
    scale = torch.where(length > 1e-6, angle / length.clamp_min(1e-6), 2.0 + length.square() / 3.0)
    return q[..., :3] * scale


def pose_features(position: torch.Tensor, orientation: torch.Tensor, goal_orientation: torch.Tensor) -> torch.Tensor:
    orientation = quat_unique(orientation)
    diff = quat_unique(quat_mul(orientation, quat_conjugate(goal_orientation)))
    return torch.cat((position, orientation, diff), dim=-1)


def rotation_features(q: torch.Tensor) -> torch.Tensor:
    basis = torch.eye(3, device=q.device, dtype=q.dtype)[:2]
    return quat_apply(q[..., None, :].expand(*q.shape[:-1], 2, 4), basis.expand(*q.shape[:-1], 2, 3)).flatten(-2)


def physical_features(s: torch.Tensor) -> torch.Tensor:
    return torch.cat((s[..., :45], rotation_features(s[..., ROT]), s[..., 49:55]), -1)


def full_features(s: torch.Tensor) -> torch.Tensor:
    return torch.cat((physical_features(s), s[..., 55:163], rotation_features(s[..., GOAL_ROT]), s[..., 167:]), -1)


def physical_delta(s: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        (
            nxt[..., :45] - s[..., :45],
            rotation_log(quat_mul(nxt[..., ROT], quat_conjugate(s[..., ROT]))),
            nxt[..., 49:55] - s[..., 49:55],
        ),
        -1,
    )


def integrate_physical(s: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        (
            s[..., :45] + delta[..., :45],
            quat_unique(quat_mul(rotation_vector_quat(delta[..., 45:48]), s[..., ROT])),
            s[..., 49:55] + delta[..., 48:54],
        ),
        -1,
    )


def action_target(s: torch.Tensor, action: torch.Tensor, limits: torch.Tensor, cfg: FastWhirlConfig) -> torch.Tensor:
    """Home-relative joint target with EMA filtering and initial grasp-cradle warmup."""
    home = action.new_tensor(cfg.action_home)
    lower, upper = limits[..., 0], limits[..., 1]
    raw = (home + cfg.action_offset_scale * action.clamp(-1.0, 1.0)).clamp(lower, upper)
    filtered = cfg.ema_alpha * raw + (1.0 - cfg.ema_alpha) * s[..., EMA]
    ticks = torch.round((1.0 - s[..., TIME]) * round(20.0 / cfg.control_dt))
    warmup_steps = math.ceil(cfg.action_warmup_s / cfg.control_dt - 1e-9)
    return torch.where(ticks < warmup_steps, home, filtered).clamp(lower, upper)


def hold_transition(
    previous: torch.Tensor,
    error: torch.Tensor,
    speed: torch.Tensor,
    dt: float,
    *,
    angle_threshold: float = 0.1,
    speed_threshold: float = 0.5,
    duration: float = 0.5,
    blocked: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One sampled-time hold step; pulses once on completion and clears the counter."""
    n = required_hold_steps(dt, duration)
    valid = torch.isfinite(error) & torch.isfinite(speed)
    valid = valid & (error < angle_threshold) & (speed < speed_threshold)
    if blocked is not None:
        valid = valid & ~blocked
    ticks = torch.where(valid, previous + 1.0, torch.zeros_like(previous))
    completed = ticks >= n
    return torch.where(completed, torch.zeros_like(ticks), ticks), completed


def goal_event_ste(
    s: torch.Tensor,
    physical_next: torch.Tensor,
    cfg: FastWhirlConfig,
    *,
    error: torch.Tensor | None = None,
    speed: torch.Tensor | None = None,
    episode_steps: int | None = None,
    blocked: torch.Tensor | None = None,
    ste_scale: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact hard hold transition in forward; smooth surrogate gradient in backward when ste_scale > 0."""
    dt = cfg.control_dt
    if error is None:
        error = rotation_log(quat_mul(physical_next[..., ROT], quat_conjugate(s[..., GOAL_ROT]))).norm(dim=-1)
    if speed is None:
        speed = physical_next[..., OMEGA].norm(dim=-1)
    episode_steps = episode_steps or round(20.0 / dt)
    if blocked is None:
        blocked = (
            (s[..., TIME].squeeze(-1) <= 1.0 / episode_steps + 1e-7)
            | (physical_next[..., POS].norm(dim=-1) > 0.3)
            | (s[..., COUNT].squeeze(-1) >= 50)
        )
    prev = s[..., HOLD].squeeze(-1)
    ticks, completed = hold_transition(
        prev,
        error,
        speed,
        dt,
        angle_threshold=cfg.hold_angle_threshold,
        speed_threshold=cfg.hold_speed_threshold,
        duration=cfg.hold_duration,
        blocked=blocked,
    )
    if ste_scale > 0.0 and (error.requires_grad or speed.requires_grad or prev.requires_grad):
        n = required_hold_steps(dt, cfg.hold_duration)
        not_blk = (~blocked).to(s.dtype)
        soft_angle = torch.sigmoid((cfg.hold_angle_threshold - error) / 0.03)
        soft_speed = torch.sigmoid((cfg.hold_speed_threshold - speed) / 0.15)
        soft_valid = soft_angle * soft_speed * not_blk
        soft_ticks = soft_valid * (prev + 1.0)
        soft_comp = soft_valid * torch.sigmoid((prev + soft_valid - (n - 0.5)) / 0.35)
        ticks_out = ticks + ste_scale * (soft_ticks - soft_ticks.detach())
        comp_float = completed.to(s.dtype) + ste_scale * (soft_comp - soft_comp.detach())
        return ticks_out, completed, comp_float
    return ticks, completed, completed.to(s.dtype)


def reward_from_orientation_error(
    s: torch.Tensor,
    physical_next: torch.Tensor,
    action: torch.Tensor,
    error: torch.Tensor,
    cfg: FastWhirlConfig,
    *,
    success_event: torch.Tensor | None = None,
) -> torch.Tensor:
    if success_event is None:
        _, success_event, _ = goal_event_ste(s, physical_next, cfg, error=error, ste_scale=0.0)
    home = physical_next.new_tensor(cfg.action_home)
    pose_penalty = cfg.hand_pose_weight * (physical_next[..., Q] - home).square().sum(-1)
    success_term = success_event if success_event.is_floating_point() else success_event.to(s.dtype)
    return cfg.control_dt * (
        1.0 / (error + 0.1)
        - pose_penalty
        + cfg.success_bonus * success_term
        - cfg.joint_vel_weight * physical_next[..., QD].square().sum(-1)
        - cfg.action_l2_weight * action.square().sum(-1)
        - cfg.action_rate_weight * (action - s[..., 76:97]).square().sum(-1)
        - cfg.action_second_diff_weight * (action - 2.0 * s[..., 76:97] + s[..., 97:118]).square().sum(-1)
    )


def reward(
    s: torch.Tensor,
    physical_next: torch.Tensor,
    action: torch.Tensor,
    cfg: FastWhirlConfig,
    *,
    success_override: torch.Tensor | None = None,
) -> torch.Tensor:
    error = rotation_log(quat_mul(physical_next[..., ROT], quat_conjugate(s[..., GOAL_ROT]))).norm(dim=-1)
    return reward_from_orientation_error(s, physical_next, action, error, cfg, success_event=success_override)


def sample_xy_goal(reference: torch.Tensor) -> torch.Tensor:
    angles = (2.0 * torch.rand(*reference.shape[:-1], 2, device=reference.device) - 1.0) * math.pi
    x = torch.zeros_like(reference[..., :3])
    y = torch.zeros_like(x)
    x[..., 0] = angles[..., 0]
    y[..., 1] = angles[..., 1]
    return quat_mul(rotation_vector_quat(x), rotation_vector_quat(y))


def advance(
    s: torch.Tensor,
    physical_next: torch.Tensor,
    action: torch.Tensor,
    target: torch.Tensor,
    sampled_goal_base: torch.Tensor,
    cfg: FastWhirlConfig,
    episode_steps: int = 400,
    *,
    event_override: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    if event_override is None:
        ticks, reached, _ = goal_event_ste(s, physical_next, cfg, episode_steps=episode_steps, ste_scale=0.0)
    else:
        ticks, reached = event_override
    goal = torch.where(reached[..., None], sampled_goal_base, s[..., GOAL_ROT])
    history = torch.cat((action, s[..., 76:139]), -1)
    return torch.cat(
        (
            physical_next,
            target,
            history,
            s[..., GOAL_POS],
            goal,
            (s[..., TIME] - 1.0 / episode_steps).clamp_min(0.0),
            s[..., COUNT] + reached[..., None],
            s[..., BASE_POS],
            ticks[..., None],
        ),
        -1,
    )


def push_history(history: torch.Tensor, observation: torch.Tensor, reset: torch.Tensor | None = None) -> torch.Tensor:
    updated = torch.cat((history[:, 1:], observation[:, None]), 1)
    if reset is not None:
        updated = torch.where(reset[:, None, None], observation[:, None].expand_as(updated), updated)
    return updated
