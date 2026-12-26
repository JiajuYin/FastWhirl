"""Holdout open-loop rollout error evaluation and simulator reward parity audit."""

from __future__ import annotations

import torch

from .config import FastWhirlConfig
from .dynamics_math import (
    GOAL_ROT,
    ROT,
    action_target,
    physical_delta,
    quat_conjugate,
    quat_mul,
    reward,
    reward_from_orientation_error,
    rotation_log,
)


@torch.no_grad()
def audit_real_reward(
    state: torch.Tensor,
    physical_next: torch.Tensor,
    action: torch.Tensor,
    world_error: torch.Tensor,
    actual_reward: torch.Tensor,
    cfg: FastWhirlConfig,
    *,
    success_event: torch.Tensor | None = None,
) -> dict:
    """Verify frame conversion and reward parity against simulator output."""
    local_error = rotation_log(quat_mul(physical_next[..., ROT], quat_conjugate(state[..., GOAL_ROT]))).norm(dim=-1)
    torch.testing.assert_close(local_error, world_error, atol=2e-6, rtol=1e-5)
    expected = reward_from_orientation_error(
        state, physical_next, action, world_error, cfg, success_event=success_event
    )
    torch.testing.assert_close(expected, actual_reward, atol=1e-4, rtol=1e-4)
    return {
        "reward": float((expected - actual_reward).abs().max()),
        "orientation_frame": float((local_error - world_error).abs().max()),
    }


@torch.no_grad()
def open_loop_errors(
    model,
    records: list[dict],
    context: torch.Tensor,
    limits: torch.Tensor,
    cfg: FastWhirlConfig | None = None,
    obj_ids: torch.Tensor | None = None,
) -> dict:
    """Evaluate open-loop rollout error on fresh transitions collected before fitting."""
    cfg = cfg or FastWhirlConfig()
    state = records[0]["state"].clone()
    initial = state.clone()
    mask = torch.ones(len(state), device=state.device, dtype=torch.bool)
    output = {}
    groups = dict(
        joint_position_rad=slice(0, 21),
        joint_velocity_rad_s=slice(21, 42),
        object_position_m=slice(42, 45),
        object_orientation_rad=slice(45, 48),
        object_linear_velocity_m_s=slice(48, 51),
        object_angular_velocity_rad_s=slice(51, 54),
    )
    for i, row in enumerate(records, 1):
        target = action_target(state, row["action"], limits, cfg)
        nxt = model(state, target, context, obj_ids=obj_ids) if obj_ids is not None else model(state, target, context)
        error = physical_delta(row["next_physical"], nxt)
        baseline = physical_delta(row["next_physical"], initial)
        entry: dict = {"valid_environments": int(mask.sum())}
        for name, sl in groups.items():
            entry[name] = float(error[mask, sl].square().mean().sqrt()) if mask.any() else None
            entry["persistence_" + name] = float(baseline[mask, sl].square().mean().sqrt()) if mask.any() else None
        for name, sl in (
            ("object_position_vector_rmse_m", slice(42, 45)),
            ("object_orientation_geodesic_rmse_rad", slice(45, 48)),
        ):
            entry[name] = float(error[mask, sl].square().sum(-1).mean().sqrt()) if mask.any() else None
        if getattr(model, "geometry", None) is not None:
            predicted = model.geometry.readout(nxt, obj_ids=obj_ids)
            actual = model.geometry.readout(row["next_physical"], obj_ids=obj_ids)
            names = (
                "hand_point_position_m",
                "hand_point_velocity_m_s",
                "relative_position_m",
                "relative_velocity_m_s",
                "surface_gap_m",
            )
            for name, a, b in zip(names, predicted[:5], actual[:5]):
                entry[name] = float((a[mask] - b[mask]).square().mean().sqrt()) if mask.any() else None
        real_r = row.get("reward", reward(row["state"], row["next_physical"], row["action"], cfg))
        predicted_r = reward(torch.cat((state[:, :76], row["state"][:, 76:]), -1), nxt, row["action"], cfg)
        entry["real_reward_mean"] = float(real_r[mask].mean()) if mask.any() else None
        entry["predicted_reward_mean"] = float(predicted_r[mask].mean()) if mask.any() else None
        entry["reward_mae"] = float((real_r[mask] - predicted_r[mask]).abs().mean()) if mask.any() else None
        output[str(i)] = entry
        mask = mask & ~row["done"]
        state = torch.cat((nxt, target, state[:, 76:]), -1)
    return output
