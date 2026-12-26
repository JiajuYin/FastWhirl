"""Task termination conditions for in-hand reorientation."""

from __future__ import annotations

import torch
from isaaclab.managers import SceneEntityCfg


def max_consecutive_success(env, num_success: int, command_name: str) -> torch.Tensor:
    command = env.command_manager.get_term(command_name)
    return command.metrics["consecutive_success"] >= num_success


def object_away_from_robot(
    env,
    threshold: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    obj = env.scene[object_cfg.name]
    return torch.linalg.vector_norm(robot.data.root_pos_w.torch - obj.data.root_pos_w.torch, dim=1) > threshold
