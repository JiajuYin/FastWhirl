"""Simulator adapter, pre-reset transition recorder, and live parity verification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from isaaclab.managers import RecorderTermCfg
from isaaclab.managers.recorder_manager import DatasetExportMode, RecorderManagerBaseCfg, RecorderTerm
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_error_magnitude

from ..assets.revo3_spec import REVO3_JOINT_NAMES
from ..config import FastWhirlConfig, PerceptionNoiseCfg
from ..dynamics_math import (
    BASE_POS,
    COUNT,
    GOAL_POS,
    GOAL_ROT,
    HOLD,
    OMEGA,
    POS,
    Q,
    QD,
    ROT,
    TIME,
    VEL,
    action_target,
    advance,
    goal_event_ste,
    pose_features,
    push_history,
    quat_apply,
    quat_conjugate,
    quat_mul,
    quat_unique,
)
from ..geometry import HandObjectGeometry
from ..geometry_asset import build_geometry_spec, build_multi_geometry_spec
from ..sensors import initial_sensors, observe, reset_sensors
from ..validation import audit_real_reward
from .rewards import hand_pose_penalty

TASK_ID = "FastWhirl-Revo3-MultiObject-v1"
TASK_ID_SPHERE = "FastWhirl-Revo3-Sphere-v1"


class TransitionRecorder(RecorderTerm):
    """Capture pre-reset physical state, reward terms, and hold state before auto-reset."""

    def record_post_step(self):
        adapter = getattr(self._env, "fastwhirl_adapter", None)
        if adapter is not None:
            adapter.captured_physical = adapter.physical().clone()
            adapter.captured_hand_pose = (
                hand_pose_penalty(self._env).clone()
                if getattr(self._env.cfg.rewards, "hand_pose", None) is not None
                else None
            )
            adapter.captured_second_diff = (
                self._env.reward_manager.get_term_cfg("action_second_diff_l2").func.last_penalty.clone()
                if getattr(self._env.cfg.rewards, "action_second_diff_l2", None) is not None
                else None
            )
            if getattr(adapter, "geometry", None) is not None:
                if adapter.geometry_audit_steps < 8 or adapter.geometry_audit_steps % 500 == 0:
                    adapter.audit_geometry(adapter.captured_physical)
                adapter.geometry_audit_steps += 1
            command = self._env.command_manager.get_term("object_pose")
            adapter.captured_completion = command.just_completed.clone()
            adapter.captured_hold = command.hold_ticks.clone()
            adapter.captured_angular_speed = command.last_speed.clone()
            adapter.captured_target = self._env.action_manager.get_term("joint_pos").processed_actions.clone()
            adapter.captured_orientation_error = quat_error_magnitude(
                tensor(adapter.obj.data.root_quat_w),
                command.quat_command_w,
            ).clone()
        return None, None


@configclass
class TransitionRecorderCfg(RecorderManagerBaseCfg):
    dataset_export_mode = DatasetExportMode.EXPORT_NONE
    export_in_record_pre_reset = False
    transition = RecorderTermCfg(class_type=TransitionRecorder)


def tensor(value) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    if hasattr(value, "torch"):
        return value.torch
    import warp as wp

    return wp.to_torch(value.contiguous())


def collision_shape_mask(asset, model, num_envs: int) -> torch.Tensor:
    from newton import ShapeFlags

    flags = tensor(asset._root_view.get_attribute("shape_flags", model)).reshape(num_envs, -1)
    mask = (flags & int(ShapeFlags.COLLIDE_SHAPES)) != 0
    if not torch.equal(mask, mask[:1].expand_as(mask)):
        raise ValueError("Collision shape layout differs across replicated environments")
    return mask


def resolve_env_object_ids(env, usd_paths: list[str]) -> torch.Tensor:
    """Resolve per-environment object index [0..N_obj-1] from Isaac Lab's ClonePlan."""
    target_by_path = {str(Path(p).resolve()): idx for idx, p in enumerate(usd_paths)}
    plan = env.sim.get_clone_plan() if hasattr(env.sim, "get_clone_plan") else None
    if plan is not None and hasattr(plan, "topology"):
        topo = plan.topology
        starts = np.asarray(
            topo.world_prototype_starts.numpy()
            if hasattr(topo.world_prototype_starts, "numpy")
            else topo.world_prototype_starts
        )
        protos = np.asarray(
            topo.world_prototypes.numpy()
            if hasattr(topo.world_prototypes, "numpy")
            else topo.world_prototypes
        )
        layout = np.asarray(
            topo.world_prototype_layout.numpy()
            if hasattr(topo.world_prototype_layout, "numpy")
            else topo.world_prototype_layout
        )
        num_worlds = len(starts) - 2
        world_to_obj = []
        for w in range(num_worlds):
            matched = None
            for a_idx in protos[int(starts[w + 1]) : int(starts[w + 2])]:
                spawn = getattr(plan.asset_cfgs[int(a_idx)], "spawn", None)
                cand = None
                if spawn is not None:
                    if hasattr(spawn, "usd_path") and isinstance(spawn.usd_path, str):
                        cand = spawn.usd_path
                    elif (
                        hasattr(spawn, "assets_cfg")
                        and len(spawn.assets_cfg) == 1
                        and hasattr(spawn.assets_cfg[0], "usd_path")
                    ):
                        cand = spawn.assets_cfg[0].usd_path
                if cand is not None:
                    resolved = str(Path(cand).resolve())
                    if resolved in target_by_path:
                        matched = target_by_path[resolved]
                        break
            if matched is None:
                raise RuntimeError(f"Could not match world prototype {w} to any multi-object USD path")
            world_to_obj.append(matched)
        obj_ids_np = np.asarray([world_to_obj[int(w)] for w in layout], dtype=np.int64)
        return torch.as_tensor(obj_ids_np, device=env.device, dtype=torch.long)
    return torch.arange(env.num_envs, device=env.device, dtype=torch.long) % len(usd_paths)


class EnvAdapter:
    """Bridge Isaac Lab Newton environments with FastWhirl's 173-D state and 10x124 observation history."""

    def __init__(
        self, env, noise_cfg: PerceptionNoiseCfg, history_length: int = 10,
        multi_object_info: dict | None = None, *, action_offset_scale: float | None = None,
    ):
        self.env = env
        self.noise_cfg = noise_cfg
        command_cfg = env.command_manager.get_term("object_pose").cfg
        self.hold_cfg = FastWhirlConfig()
        # Evaluation may supply the checkpoint's scale. Still check it against the live action term.
        if action_offset_scale is not None:
            self.hold_cfg.action_offset_scale = action_offset_scale
        cmd_tuple = (
            round(float(command_cfg.orientation_success_threshold), 6),
            round(float(command_cfg.hold_speed_threshold), 6),
            round(float(command_cfg.hold_duration), 6),
        )
        if cmd_tuple in ((0.15, 0.5, 0.15), (0.1, 100.0, 0.05)):
            self.hold_cfg.hold_angle_threshold = float(command_cfg.orientation_success_threshold)
            self.hold_cfg.hold_speed_threshold = float(command_cfg.hold_speed_threshold)
            self.hold_cfg.hold_duration = float(command_cfg.hold_duration)
        if (
            command_cfg.orientation_success_threshold != self.hold_cfg.hold_angle_threshold
            or command_cfg.hold_speed_threshold != self.hold_cfg.hold_speed_threshold
            or command_cfg.hold_duration != self.hold_cfg.hold_duration
            or not command_cfg.update_goal_on_success
        ):
            raise ValueError("Hold success protocol differs from the task contract")

        self.robot, self.obj = env.scene["robot"], env.scene["object"]
        ids, names = self.robot.find_joints(list(REVO3_JOINT_NAMES), preserve_order=True)
        if list(names) != list(REVO3_JOINT_NAMES):
            raise ValueError("Joint order changed")
        self.ids = ids
        self.limits = tensor(self.robot.data.soft_joint_pos_limits)[:, ids].clone()
        self.base_inverse = quat_conjugate(tensor(self.robot.data.root_quat_w)).clone()
        self.raw_history = torch.zeros(env.num_envs, 84, device=env.device)
        self.ema = tensor(self.robot.data.default_joint_pos)[:, ids].clone()
        self.sensors = initial_sensors(env.num_envs, env.device, noise_cfg)
        self.sensors = reset_sensors(
            self.sensors, torch.ones(env.num_envs, device=env.device, dtype=torch.bool), noise_cfg
        )
        self.state = self.read_state()
        obs, self.sensors = observe(self.state, self.sensors, self.limits, noise_cfg)
        self.history = obs[:, None].expand(-1, history_length, -1).clone()
        self.captured_physical = None
        self.captured_target = None
        self.captured_second_diff = None
        self.captured_hand_pose = None
        self.captured_orientation_error = None
        self.max_errors: dict[str, float] = dict(reward=0.0, ema=0.0, clean_observation=0.0)

        if multi_object_info is not None:
            self.object_names = list(multi_object_info["object_ids"])
            usd_paths = list(multi_object_info["usd_paths"])
            self.obj_ids = (
                multi_object_info["obj_ids"].to(env.device, dtype=torch.long)
                if "obj_ids" in multi_object_info and multi_object_info["obj_ids"] is not None
                else resolve_env_object_ids(env, usd_paths)
            )
            self.geometry_spec = build_multi_geometry_spec(
                env.cfg.scene.robot.spawn.usd_path,
                usd_paths,
                object_ids=self.object_names,
                robot_scale=getattr(env.cfg.scene.robot.spawn, "scale", None),
            )
            self.geometry = HandObjectGeometry(self.geometry_spec).to(env.device)
            from .convex_audit import audit_live_multi_convex

            self.convex_audit = audit_live_multi_convex(self.obj, env, self.geometry_spec, self.obj_ids)
        else:
            self.object_names = None
            self.obj_ids = None
            self.geometry_spec = build_geometry_spec(
                env.cfg.scene.robot.spawn.usd_path,
                env.cfg.scene.object.spawn.usd_path,
                getattr(env.cfg.scene.robot.spawn, "scale", None),
                getattr(env.cfg.scene.object.spawn, "scale", None),
            )
            self.geometry = HandObjectGeometry(self.geometry_spec).to(env.device)
            if self.geometry_spec["object_shape"] == "sphere":
                from .convex_audit import audit_live_sphere

                self.convex_audit = audit_live_sphere(self.obj, env, self.geometry_spec)
            elif self.geometry_spec["object_shape"] == "convex_mesh":
                from .convex_audit import audit_live_convex

                self.convex_audit = audit_live_convex(self.obj, env, self.geometry_spec)
            else:
                raise ValueError(f"Unsupported single-object collision shape: {self.geometry_spec['object_shape']}")

        self.context, self.context_schema = self.read_context()
        self.max_errors.update(self.convex_audit["errors"])
        self.geometry_body_ids, found = self.robot.find_bodies(self.geometry.body_names, preserve_order=True)
        if list(found) != self.geometry.body_names:
            raise ValueError("Geometry body ordering differs from simulator")
        self.geometry_audit_steps = 0
        self.audit_geometry(self.state)
        self.reset_count = 0
        env.fastwhirl_adapter = self

        if abs(env.step_dt - self.hold_cfg.control_dt) > 1e-8 or abs(env.max_episode_length * env.step_dt - 20.0) > 1e-8:
            raise ValueError("Expected 20 Hz control period and 20 second episode length")
        action_cfg = env.action_manager.get_term("joint_pos").cfg
        self.action_alpha = action_cfg.alpha
        torch.testing.assert_close(
            tensor(self.robot.data.default_joint_pos)[:, ids],
            self.limits.new_tensor(self.hold_cfg.action_home).expand(env.num_envs, -1),
            atol=1e-7,
            rtol=0,
        )
        if (
            action_cfg.rescale_to_limits
            or action_cfg.offset_scale != self.hold_cfg.action_offset_scale
            or action_cfg.warmup_time_s != self.hold_cfg.action_warmup_s
        ):
            raise ValueError("Home-offset action contract changed")
        if abs(env.cfg.rewards.hand_pose.weight + self.hold_cfg.hand_pose_weight) > 1e-9:
            raise ValueError("Hand-pose reward weight differs between simulator and imagination")
        if abs(action_cfg.alpha - self.hold_cfg.ema_alpha) > 1e-8 or action_cfg.scale != 1.0 or action_cfg.clip is not None:
            raise ValueError("Action EMA contract changed")

    def physical(self) -> torch.Tensor:
        rb, ob = self.robot.data, self.obj.data
        return torch.cat(
            (
                tensor(rb.joint_pos)[:, self.ids],
                tensor(rb.joint_vel)[:, self.ids],
                quat_apply(self.base_inverse, tensor(ob.root_pos_w) - tensor(rb.root_pos_w)),
                quat_unique(quat_mul(self.base_inverse, tensor(ob.root_quat_w))),
                quat_apply(self.base_inverse, tensor(ob.root_lin_vel_w)),
                quat_apply(self.base_inverse, tensor(ob.root_ang_vel_w)),
            ),
            -1,
        )

    @torch.no_grad()
    def audit_geometry(self, physical: torch.Tensor) -> None:
        """Verify differentiable forward kinematics matches live simulator link poses/velocities."""
        count = min(64, len(physical))
        ids = (torch.arange(count, device=physical.device) + self.geometry_audit_steps) % len(physical)
        inv = self.base_inverse[ids, None].expand(-1, len(self.geometry.body_names), -1)
        data = self.robot.data
        root = tensor(data.root_pos_w)[ids, None]
        real_p = quat_apply(inv, tensor(data.body_link_pos_w)[ids][:, self.geometry_body_ids] - root)
        real_r = quat_mul(inv, tensor(data.body_link_quat_w)[ids][:, self.geometry_body_ids])
        real_v = quat_apply(inv, tensor(data.body_link_lin_vel_w)[ids][:, self.geometry_body_ids])
        real_w = quat_apply(inv, tensor(data.body_link_ang_vel_w)[ids][:, self.geometry_body_ids])
        p, r, v, w = self.geometry.body_kinematics(physical[ids])
        for name, predicted, actual, atol in (
            ("fk_position_m", p, real_p, 3e-5),
            ("fk_linear_velocity_m_s", v, real_v, 3e-4),
            ("fk_angular_velocity_rad_s", w, real_w, 3e-3),
        ):
            self.max_errors[name] = max(self.max_errors.get(name, 0.0), float((predicted - actual).abs().max()))
            torch.testing.assert_close(predicted, actual, atol=atol, rtol=2e-4)
        sign = torch.where((r * real_r).sum(-1, keepdim=True) >= 0, 1.0, -1.0)
        self.max_errors["fk_quaternion"] = max(
            self.max_errors.get("fk_quaternion", 0.0), float((r - real_r * sign).abs().max())
        )
        torch.testing.assert_close(r, real_r * sign, atol=3e-5, rtol=2e-4)

    def read_state(self) -> torch.Tensor:
        env = self.env
        command = env.command_manager.get_command("object_pose")
        base_local = tensor(self.robot.data.root_pos_w) - env.scene.env_origins
        goal_pos = quat_apply(self.base_inverse, command[:, :3] - base_local)
        goal_quat = quat_unique(quat_mul(self.base_inverse, command[:, 3:7]))
        count = env.command_manager.get_term("object_pose").metrics["consecutive_success"][:, None]
        return torch.cat(
            (
                self.physical(),
                self.ema,
                self.raw_history,
                goal_pos,
                goal_quat,
                (1.0 - env.episode_length_buf[:, None].float() / env.max_episode_length).clamp(0.0, 1.0),
                count,
                base_local,
                env.command_manager.get_term("object_pose").hold_ticks[:, None].clone(),
            ),
            -1,
        )

    def read_context(self) -> tuple[torch.Tensor, dict]:
        env = self.env
        fields = {}
        model = env.sim.physics_manager.get_model()
        for name, asset in (("robot", self.robot), ("object", self.obj)):
            fields[name + ".body_mass"] = tensor(asset.data.body_mass)
            fields[name + ".body_inertia"] = tensor(asset.data.body_inertia)
            collision_mask = collision_shape_mask(asset, model, env.num_envs)
            for attr in ("shape_material_mu", "shape_material_restitution"):
                values = tensor(asset._root_view.get_attribute(attr, model)).reshape(env.num_envs, -1)
                fields[name + "." + attr] = values[collision_mask].reshape(env.num_envs, -1)
        event = env.event_manager.get_term_cfg("robot_joint_stiffness_and_damping").func
        from isaaclab.actuators.newton import read_group_parameter

        for name, actuator in event._gain_actuators.items():
            if name in event._native_group_names:
                kp = read_group_parameter(self.robot.actuators, name, "controller", "kp")
                kd = read_group_parameter(self.robot.actuators, name, "controller", "kd")
            else:
                kp, kd = actuator.stiffness, actuator.damping
            fields[f"actuator.{name}.kp"] = tensor(kp)
            fields[f"actuator.{name}.kd"] = tensor(kd)
        fields["joint_limits"] = self.limits
        if self.obj_ids is not None and "multi_shape_codes" in self.geometry_spec:
            codes = torch.tensor(self.geometry_spec["multi_shape_codes"], device=env.device, dtype=torch.float32)
            fields["object.shape_code"] = codes[self.obj_ids]
        flattened = []
        schema = {}
        start = 0
        for name, values in fields.items():
            values = values.reshape(env.num_envs, -1).to(env.device).clone()
            if not torch.isfinite(values).all():
                raise ValueError(f"Nonfinite domain context {name}")
            flattened.append(values)
            schema[name] = [start, start + values.shape[-1]]
            start += values.shape[-1]
        return torch.cat(flattened, -1), schema

    @torch.no_grad()
    def audit_observation(self, clean_obs: dict) -> None:
        """Verify differentiable observation assembly matches simulator observations."""
        clean_cfg = PerceptionNoiseCfg(enabled=False, joint_enabled=False)
        ours, _ = observe(self.state, self.sensors, self.limits, clean_cfg)
        env = self.env
        base_pos = tensor(self.robot.data.root_pos_w)
        position = quat_apply(self.base_inverse, tensor(self.obj.data.root_pos_w) - base_pos)
        orientation = quat_unique(quat_mul(self.base_inverse, tensor(self.obj.data.root_quat_w)))
        goal = quat_unique(quat_mul(self.base_inverse, env.command_manager.get_command("object_pose")[:, 3:7]))
        remaining = (1.0 - env.episode_length_buf.float() / env.max_episode_length).clamp(0.0, 1.0)[:, None]
        expected_obs = torch.cat(
            (
                clean_obs["policy"][:, :21],
                self.raw_history,
                goal,
                base_pos - env.scene.env_origins,
                remaining,
                pose_features(position, orientation, goal),
            ),
            dim=-1,
        )
        error = float((ours - expected_obs).abs().max())
        self.max_errors["clean_observation"] = max(error, self.max_errors["clean_observation"])
        torch.testing.assert_close(ours, expected_obs, atol=2e-5, rtol=1e-5)

        s = self.state
        base = quat_conjugate(self.base_inverse)
        world_goal = quat_unique(quat_mul(base, s[:, GOAL_ROT]))
        world_obj = quat_unique(quat_mul(base, s[:, ROT]))
        policy = torch.cat(
            (ours[:, :21], quat_apply(base, s[:, GOAL_POS]) + s[:, BASE_POS], world_goal, s[:, 76:97]), -1
        )
        expected_policy = clean_obs["policy"].clone()
        expected_policy[:, 24:28] = quat_unique(expected_policy[:, 24:28])
        privileged = torch.cat(
            (
                (s[:, QD] - tensor(self.robot.data.default_joint_vel)[:, self.ids]) * 0.2,
                quat_apply(base, s[:, POS]) + s[:, BASE_POS],
                world_obj,
                quat_apply(base, s[:, VEL]),
                quat_apply(base, s[:, OMEGA]) * 0.2,
                quat_unique(quat_mul(world_obj, quat_conjugate(world_goal))),
            ),
            -1,
        )
        expected_privileged = clean_obs["privileged"].clone()
        expected_privileged[:, 24:28] = quat_unique(expected_privileged[:, 24:28])
        expected_privileged[:, 34:38] = quat_unique(expected_privileged[:, 34:38])
        torch.testing.assert_close(policy, expected_policy, atol=3e-5, rtol=1e-5)
        torch.testing.assert_close(privileged, expected_privileged, atol=3e-5, rtol=1e-5)
        self.max_errors["state_reconstruction"] = max(
            self.max_errors.get("state_reconstruction", 0.0),
            float((policy - expected_policy).abs().max()),
            float((privileged - expected_privileged).abs().max()),
        )

    @torch.no_grad()
    def step(self, action: torch.Tensor):
        state, history, sensors = self.state, self.history, self.sensors
        expected_target = action_target(state, action, self.limits, self.hold_cfg)
        self.captured_physical = None
        self.captured_orientation_error = None
        obs, actual_reward, terminated, truncated, _ = self.env.step(action)
        if self.captured_physical is None or self.captured_orientation_error is None:
            raise RuntimeError("Pre-reset transition recorder did not execute")
        done = (terminated | truncated).clone()
        actual_reward = actual_reward.clone()
        expected_pose = (self.captured_physical[:, Q] - state.new_tensor(self.hold_cfg.action_home)).square().sum(-1)
        torch.testing.assert_close(self.captured_hand_pose, expected_pose, atol=2e-6, rtol=1e-5)
        self.max_errors["hand_pose"] = max(
            self.max_errors.get("hand_pose", 0.0), float((self.captured_hand_pose - expected_pose).abs().max())
        )
        expected_second = (action - 2.0 * state[:, 76:97] + state[:, 97:118]).square().sum(-1)
        torch.testing.assert_close(self.captured_second_diff, expected_second, atol=2e-6, rtol=1e-5)
        self.max_errors["action_second_diff"] = max(
            self.max_errors.get("action_second_diff", 0.0),
            float((self.captured_second_diff - expected_second).abs().max()),
        )
        torch.testing.assert_close(
            self.captured_angular_speed, self.captured_physical[:, OMEGA].norm(dim=-1), atol=2e-6, rtol=1e-5
        )
        expected_hold, expected_event, _ = goal_event_ste(
            state,
            self.captured_physical,
            self.hold_cfg,
            error=self.captured_orientation_error,
            speed=self.captured_angular_speed,
            episode_steps=self.env.max_episode_length,
            blocked=done,
            ste_scale=0.0,
        )
        torch.testing.assert_close(expected_event, self.captured_completion)
        torch.testing.assert_close(expected_hold, self.captured_hold, atol=0, rtol=0)
        self.max_errors["hold_counter"] = float((expected_hold - self.captured_hold).abs().max())
        audit = audit_real_reward(
            state,
            self.captured_physical,
            action,
            self.captured_orientation_error,
            actual_reward,
            self.hold_cfg,
            success_event=expected_event,
        )
        for key in ("reward", "orientation_frame"):
            self.max_errors[key] = max(self.max_errors.get(key, 0.0), audit[key])
        self.max_errors["ema"] = max(
            self.max_errors["ema"], float((expected_target - self.captured_target).abs().max())
        )
        torch.testing.assert_close(expected_target, self.captured_target, atol=2e-6, rtol=1e-5)

        record = dict(
            state=state,
            history=history,
            action=action.clone(),
            next_physical=self.captured_physical,
            done=done,
            terminated=terminated.clone(),
            reward=actual_reward,
        )
        record.update({"sensor/" + k: v for k, v in sensors.items()})
        self.ema = torch.where(
            done[:, None], tensor(self.robot.data.default_joint_pos)[:, self.ids], self.captured_target
        )
        self.raw_history = torch.cat((action, self.raw_history[:, :63]), -1)
        self.raw_history = torch.where(done[:, None], 0.0, self.raw_history)
        self.sensors = reset_sensors(sensors, done, self.noise_cfg)
        self.state = self.read_state()
        terminal_state = advance(
            state,
            self.captured_physical,
            action,
            self.captured_target,
            self.state[:, GOAL_ROT],
            self.hold_cfg,
            self.env.max_episode_length,
            event_override=(expected_hold, expected_event),
        )
        torch.testing.assert_close(self.state[:, HOLD].squeeze(-1), expected_hold, atol=0, rtol=0)
        if (~done).any():
            torch.testing.assert_close(
                self.state[~done, COUNT].squeeze(-1),
                state[~done, COUNT].squeeze(-1) + expected_event[~done],
            )
        unchanged = ~done & ~expected_event
        torch.testing.assert_close(self.state[unchanged, GOAL_ROT], state[unchanged, GOAL_ROT])
        record["next_aux"] = torch.where(done[:, None], terminal_state, self.state)[:, 55:].clone()
        observation, self.sensors = observe(self.state, self.sensors, self.limits, self.noise_cfg)
        self.history = push_history(history, observation, done)
        self.reset_count += int(done.sum())
        if done.any():
            separation = (self.captured_physical[done, :45] - self.state[done, :45]).abs().max()
            self.max_errors["terminal_reset_state_separation"] = max(
                self.max_errors.get("terminal_reset_state_separation", 0.0), float(separation)
            )
        return record, expected_target, observation, obs
