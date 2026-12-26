"""Differentiable deployable-observation sensor model for both simulation and BPTT rollouts."""

from __future__ import annotations

import math
import torch

from .config import PerceptionNoiseCfg
from .dynamics_math import ACTIONS, BASE_POS, GOAL_ROT, POS, Q, ROT, TIME, pose_features, quat_mul, quat_unique, rotation_vector_quat


def initial_sensors(n: int, device: torch.device | str, cfg: PerceptionNoiseCfg) -> dict[str, torch.Tensor]:
    def zeros(*shape: int) -> torch.Tensor:
        return torch.zeros(n, *shape, device=device)

    return dict(
        joint_bias=zeros(21),
        joint_history=zeros(cfg.joint_delay_max_steps + 1, 21),
        delay=torch.zeros(n, device=device, dtype=torch.long),
        joint_fresh=torch.ones(n, device=device, dtype=torch.bool),
        age=torch.zeros(n, device=device, dtype=torch.long),
        period=torch.ones(n, 2, device=device, dtype=torch.long),
        jitter=zeros(2),
        failure=zeros(2),
        bias=zeros(6),
        held_pos=zeros(3),
        held_quat=zeros(4),
        fresh=torch.ones(n, device=device, dtype=torch.bool),
    )


def reset_sensors(sensor: dict[str, torch.Tensor], mask: torch.Tensor, cfg: PerceptionNoiseCfg) -> dict[str, torch.Tensor]:
    d = {k: v.clone() for k, v in sensor.items()}
    ids = mask.nonzero().flatten()
    n = ids.numel()
    dev = mask.device
    d["joint_fresh"][ids] = True
    if cfg.joint_enabled:
        d["joint_bias"][ids] = torch.randn(n, 21, device=dev) * cfg.joint_bias_std
        d["delay"][ids] = torch.randint(cfg.joint_delay_max_steps + 1, (n,), device=dev)
    d["age"][ids] = 0
    d["fresh"][ids] = True
    d["period"][ids] = torch.randint(1, cfg.max_period + 1, (n, 2), device=dev)
    d["jitter"][ids] = torch.rand(n, 2, device=dev) * cfg.jitter_probability
    d["failure"][ids] = torch.rand(n, 2, device=dev) * cfg.failure_probability
    d["bias"][ids, :3] = (2.0 * torch.rand(n, 3, device=dev) - 1.0) * cfg.position_bias
    d["bias"][ids, 3:] = (2.0 * torch.rand(n, 3, device=dev) - 1.0) * math.radians(cfg.rotation_bias_deg)
    return d


def observe(
    s: torch.Tensor,
    sensor: dict[str, torch.Tensor],
    limits: torch.Tensor,
    cfg: PerceptionNoiseCfg,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Build the 124-D deployable observation functionally (no in-place mutation for BPTT)."""
    d = dict(sensor)
    lower, upper = limits[..., 0], limits[..., 1]
    joints = 2.0 * (s[:, Q] - lower) / (upper - lower) - 1.0
    if cfg.joint_enabled:
        measured = joints + d["joint_bias"] + torch.randn_like(joints) * cfg.joint_noise_std
        history = torch.cat((measured[:, None], d["joint_history"][:, :-1]), 1)
        d["joint_history"] = torch.where(d["joint_fresh"][:, None, None], measured[:, None], history)
        joints = d["joint_history"][torch.arange(len(s), device=s.device), d["delay"]]
        d["joint_fresh"] = torch.zeros_like(d["joint_fresh"])
    position, orientation = s[:, POS], s[:, ROT]
    if cfg.enabled:
        pos = position + d["bias"][:, :3] + (2.0 * torch.rand_like(position) - 1.0) * cfg.position_noise
        rv = d["bias"][:, 3:] + (2.0 * torch.rand_like(position) - 1.0) * math.radians(cfg.rotation_noise_deg)
        quat = quat_unique(quat_mul(rotation_vector_quat(rv), orientation))
        failed = torch.rand(len(s), 2, device=s.device) < d["failure"]
        replacement_pos = (2.0 * torch.rand_like(position) - 1.0) * cfg.failure_position_extent
        replacement_quat = quat_unique(torch.randn_like(orientation))
        pos = torch.where(failed[:, :1], replacement_pos, pos)
        quat = torch.where(failed[:, 1:], replacement_quat, quat)
        update = ((d["age"][:, None] % d["period"]) == 0) & (torch.rand(len(s), 2, device=s.device) >= d["jitter"])
        update = update | d["fresh"][:, None]
        d["held_pos"] = torch.where(update[:, :1], pos, d["held_pos"])
        d["held_quat"] = torch.where(update[:, 1:], quat, d["held_quat"])
        d["age"] = d["age"] + 1
        d["fresh"] = torch.zeros_like(d["fresh"])
        position, orientation = d["held_pos"], d["held_quat"]
    obs = torch.cat(
        (
            joints,
            s[:, ACTIONS],
            quat_unique(s[:, GOAL_ROT]),
            s[:, BASE_POS],
            s[:, TIME],
            pose_features(position, orientation, s[:, GOAL_ROT]),
        ),
        -1,
    )
    return obs, d
