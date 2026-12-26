"""Home-relative position targets with EMA smoothing and post-reset warmup."""

from __future__ import annotations

import math
import torch
from isaaclab.envs.mdp.actions.actions_cfg import EMAJointPositionToLimitsActionCfg
from isaaclab.envs.mdp.actions.joint_actions_to_limits import EMAJointPositionToLimitsAction
from isaaclab.utils import configclass


class HomeOffsetEMAAction(EMAJointPositionToLimitsAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.home = self._asset.data.default_joint_pos.torch[:, self._joint_ids].clone()
        self.warmup_steps = max(0, math.ceil(cfg.warmup_time_s / env.step_dt - 1e-9))
        self._prev_applied_actions.copy_(self.home)
        self._processed_actions.copy_(self.home)

    def process_actions(self, actions):
        self._raw_actions.copy_(actions)
        limits = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids]
        raw = self.home + self.cfg.offset_scale * actions.clamp(-1.0, 1.0)
        raw = raw.clamp(limits[..., 0], limits[..., 1])
        filtered = self._alpha * raw + (1.0 - self._alpha) * self._prev_applied_actions
        target = torch.where((self._env.episode_length_buf < self.warmup_steps)[:, None], self.home, filtered)
        self._processed_actions.copy_(target.clamp(limits[..., 0], limits[..., 1]))
        self._prev_applied_actions.copy_(self._processed_actions)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._prev_applied_actions[ids] = self.home[ids]
        self._processed_actions[ids] = self.home[ids]


@configclass
class HomeOffsetEMAActionCfg(EMAJointPositionToLimitsActionCfg):
    class_type: type = HomeOffsetEMAAction
    rescale_to_limits: bool = False
    alpha: float = 0.5
    offset_scale: float = 0.5
    warmup_time_s: float = 0.4
