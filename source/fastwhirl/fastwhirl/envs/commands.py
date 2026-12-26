"""In-hand reorientation command with consecutive angle-and-speed hold verification."""

from __future__ import annotations

from collections.abc import Sequence

import isaaclab.utils.math as math_utils
import torch
from isaaclab.utils import configclass
from isaaclab_tasks.core.reorient.mdp import ReorientCommand, ReorientCommandCfg

from ..config import required_hold_steps
from ..dynamics_math import hold_transition


class XYReorientCommand(ReorientCommand):
    """Sample q_x(alpha) * q_y(beta) with angles uniform in [-pi, pi] (XYZW convention)."""

    def _resample_command(self, env_ids: Sequence[int] | slice):
        self._success.record_goal_reached(env_ids)
        num_envs = len(range(self.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        rand_floats = 2.0 * torch.rand((num_envs, 2), device=self.device) - 1.0
        x_axis = rand_floats.new_tensor((1.0, 0.0, 0.0)).expand(num_envs, -1)
        y_axis = rand_floats.new_tensor((0.0, 1.0, 0.0)).expand(num_envs, -1)
        quat = math_utils.quat_mul(
            math_utils.quat_from_angle_axis(rand_floats[:, 0] * torch.pi, x_axis),
            math_utils.quat_from_angle_axis(rand_floats[:, 1] * torch.pi, y_axis),
        )
        self.quat_command_w[env_ids] = math_utils.quat_unique(quat) if self.cfg.make_quat_unique else quat


@configclass
class XYReorientCommandCfg(ReorientCommandCfg):
    class_type: type[ReorientCommand] = XYReorientCommand


class HoldReorientCommand(XYReorientCommand):
    """Require consecutive steps within angular error and angular speed bounds."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        required_hold_steps(env.step_dt, cfg.hold_duration)
        self.hold_ticks = torch.zeros(self.num_envs, device=self.device)
        self.just_completed = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.last_angle = torch.zeros(self.num_envs, device=self.device)
        self.last_speed = torch.zeros(self.num_envs, device=self.device)
        self._evaluated_step = -1

    def evaluate_step(self):
        if self._evaluated_step == self._env.common_step_counter:
            return self.just_completed
        self._evaluated_step = self._env.common_step_counter
        self.last_angle.copy_(math_utils.quat_error_magnitude(self.object.data.root_quat_w.torch, self.quat_command_w))
        self.last_speed.copy_(self.object.data.root_ang_vel_w.torch.norm(dim=-1))
        ticks, event = hold_transition(
            self.hold_ticks,
            self.last_angle,
            self.last_speed,
            self._env.step_dt,
            angle_threshold=self.cfg.orientation_success_threshold,
            speed_threshold=self.cfg.hold_speed_threshold,
            duration=self.cfg.hold_duration,
            blocked=self._env.reset_buf,
        )
        self.hold_ticks.copy_(ticks)
        self.just_completed.copy_(event)
        self.metrics["consecutive_success"].add_(event)
        return self.just_completed

    def _update_metrics(self):
        self.metrics["orientation_error"] = math_utils.quat_error_magnitude(
            self.object.data.root_quat_w.torch, self.quat_command_w
        )
        self.metrics["position_error"] = (self.object.data.root_pos_w.torch - self.pos_command_w).norm(dim=-1)

    def _update_command(self):
        earned = self._success.earned(self.just_completed)
        self._resample(earned.nonzero(as_tuple=False).squeeze(-1))

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.hold_ticks[env_ids] = 0
        self.just_completed[env_ids] = False

    def reset(self, env_ids=None):
        result = super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.hold_ticks[ids] = 0
        self.just_completed[ids] = False
        return result


@configclass
class HoldReorientCommandCfg(XYReorientCommandCfg):
    class_type: type = HoldReorientCommand
    hold_speed_threshold: float = 0.5
    hold_duration: float = 0.5


def hold_success_bonus(env, command_name: str = "object_pose"):
    return env.command_manager.get_term(command_name).evaluate_step().float()
