"""Pure Isaac Lab v3.0.0 + Newton 1.6.1 MJWarp environment configurations for FastWhirl."""

from __future__ import annotations

from dataclasses import MISSING

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.simulation_cfg import SimulationCfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import GaussianNoiseCfg as Gnoise
from isaaclab.utils.string import ResolvableString
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonShapeCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg
from isaaclab_tasks.core.reorient.mdp import observations as reorient_obs
from isaaclab_tasks.core.reorient.mdp import rewards as reorient_rewards
from isaaclab_tasks.utils import PresetCfg
from isaaclab_visualizers.kit import KitVisualizerCfg

from ..assets.revo3 import REVO3_HAND_CFG
from ..assets.revo3_spec import ASSETS_ROOT, REVO3_COMPACT_USD, REVO3_JOINT_NAMES
from ..config import FastWhirlConfig, REVO3_HOME_POSITION
from .actions import HomeOffsetEMAActionCfg
from .commands import HoldReorientCommandCfg, hold_success_bonus
from .rewards import ActionSecondDifference, hand_pose_penalty
from .terminations import max_consecutive_success, object_away_from_robot

DEFAULT_DIE_USD = str(ASSETS_ROOT / "objects/rounded_die/object_newton.usda")
DEFAULT_SPHERE_USD = str(ASSETS_ROOT / "objects/sphere65/object_newton.usda")

_MULTI_MGR = ResolvableString("fastwhirl.envs.multi_mesh_solver:NewtonMultiObjectMJWarpManager")


@configclass
class FastWhirlPhysicsCfg(PresetCfg):
    """Official Isaac Lab v3.0.0 Newton MJWarp preset sized for Revo3 in-hand contacts."""

    newton_mjwarp = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            integrator="implicitfast",
            njmax=512,
            nconmax=1280,
            ls_iterations=100,
            cone="elliptic",
            update_data_interval=1,
            use_mujoco_contacts=True,
        ),
        default_shape_cfg=NewtonShapeCfg(gap=0.01),
        num_substeps=2,
        debug_mode=True,
    )
    default = newton_mjwarp


@configclass
class FastWhirlMultiObjectPhysicsCfg(FastWhirlPhysicsCfg):
    """Heterogeneous per-world convex-mesh MJWarp preset for multi-object training."""

    newton_mjwarp = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            class_type=_MULTI_MGR,
            integrator="implicitfast",
            njmax=512,
            nconmax=1280,
            ls_iterations=100,
            cone="elliptic",
            update_data_interval=1,
            use_mujoco_contacts=True,
        ),
        default_shape_cfg=NewtonShapeCfg(gap=0.01),
        num_substeps=2,
        debug_mode=True,
    )
    default = newton_mjwarp


@configclass
class FastWhirlSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = MISSING
    object: RigidObjectCfg = MISSING
    dome_light = AssetBaseCfg(
        prim_path="/World/domeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.32, 0.32, 0.32), intensity=3000.0),
    )


@configclass
class CommandsCfg:
    object_pose = HoldReorientCommandCfg(
        asset_name="object",
        init_pos_offset=(0.0, 0.0, -0.04),
        update_goal_on_success=True,
        orientation_success_threshold=0.1,
        hold_speed_threshold=0.5,
        hold_duration=0.5,
        make_quat_unique=False,
        marker_pos_offset=(0.06, -0.2, 0.08),
        debug_vis=False,
        goal_pose_visualizer_cfg=VisualizationMarkersCfg(
            prim_path="/Visuals/Command/goal_marker",
            markers={"goal": sim_utils.UsdFileCfg(usd_path=DEFAULT_DIE_USD, scale=(1.0, 1.0, 1.0))},
        ),
    )


@configclass
class ActionsCfg:
    joint_pos = HomeOffsetEMAActionCfg(
        asset_name="robot",
        joint_names=list(REVO3_JOINT_NAMES),
        preserve_order=True,
        scale=1.0,
        alpha=0.5,
        offset_scale=0.5,
        warmup_time_s=0.4,
        rescale_to_limits=False,
    )


@configclass
class ObservationsCfg:
    @configclass
    class Proprioceptive(ObsGroup):
        joint_pos = ObsTerm(
            func=base_mdp.joint_pos_limit_normalized,
            noise=Gnoise(std=0.005),
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(REVO3_JOINT_NAMES), preserve_order=True)},
        )
        goal_pose = ObsTerm(func=base_mdp.generated_commands, params={"command_name": "object_pose"})
        last_action = ObsTerm(func=base_mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True

    @configclass
    class Privileged(ObsGroup):
        joint_vel = ObsTerm(
            func=base_mdp.joint_vel_rel,
            scale=0.2,
            noise=Gnoise(std=0.01),
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(REVO3_JOINT_NAMES), preserve_order=True)},
        )
        object_pos = ObsTerm(
            func=base_mdp.root_pos_w, noise=Gnoise(std=0.002), params={"asset_cfg": SceneEntityCfg("object")}
        )
        object_quat = ObsTerm(
            func=base_mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("object"), "make_quat_unique": False}
        )
        object_lin_vel = ObsTerm(
            func=base_mdp.root_lin_vel_w, noise=Gnoise(std=0.002), params={"asset_cfg": SceneEntityCfg("object")}
        )
        object_ang_vel = ObsTerm(
            func=base_mdp.root_ang_vel_w,
            scale=0.2,
            noise=Gnoise(std=0.002),
            params={"asset_cfg": SceneEntityCfg("object")},
        )
        goal_quat_diff = ObsTerm(
            func=reorient_obs.goal_quat_diff,
            params={"asset_cfg": SceneEntityCfg("object"), "command_name": "object_pose", "make_quat_unique": False},
        )

    policy: Proprioceptive = Proprioceptive()
    privileged: Privileged = Privileged()


@configclass
class EventCfg:
    robot_physics_material = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.7, 1.5),
            "dynamic_friction_range": (0.7, 1.5),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 250,
        },
    )
    robot_scale_mass = EventTerm(
        func=base_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.95, 1.05),
            "operation": "scale",
        },
    )
    robot_joint_stiffness_and_damping = EventTerm(
        func=base_mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.6, 1.5),
            "damping_distribution_params": (0.75, 1.5),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )
    object_physics_material = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object", body_names=".*"),
            "static_friction_range": (0.7, 1.5),
            "dynamic_friction_range": (0.7, 1.5),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 250,
        },
    )
    object_scale_mass = EventTerm(
        func=base_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "mass_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    reset_object = EventTerm(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": [-0.02, 0.02],
                "y": [-0.02, 0.02],
                "z": [-0.01, 0.01],
                "yaw": [-3.14, 3.14],
                "pitch": [-3.14, 3.14],
                "roll": [-3.14, 3.14],
            },
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object", body_names=".*"),
        },
    )
    reset_robot_joints = EventTerm(
        func=base_mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=list(REVO3_JOINT_NAMES), preserve_order=True),
            "position_range": (-0.03, 0.03),
            "velocity_range": (0.0, 0.0),
        },
    )


@configclass
class RewardsCfg:
    track_orientation_inv_l2 = RewTerm(
        func=reorient_rewards.track_orientation_inv_l2,
        weight=1.0,
        params={"object_cfg": SceneEntityCfg("object"), "rot_eps": 0.1, "command_name": "object_pose"},
    )
    success_bonus = RewTerm(
        func=hold_success_bonus,
        weight=250.0 * (20.0 / 30.0),
        params={"command_name": "object_pose"},
    )
    joint_vel_l2 = RewTerm(func=base_mdp.joint_vel_l2, weight=-2.5e-5 * 2.5)
    action_l2 = RewTerm(func=base_mdp.action_l2, weight=-1e-4 * 2.5)
    action_rate_l2 = RewTerm(func=base_mdp.action_rate_l2, weight=-0.01 * (20.0 / 30.0) ** 2 * 2.5)
    action_second_diff_l2 = RewTerm(func=ActionSecondDifference, weight=-0.01 * (20.0 / 30.0) ** 2 * 2.5)
    hand_pose = RewTerm(func=hand_pose_penalty, weight=-0.2)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    max_consecutive_success = DoneTerm(
        func=max_consecutive_success, params={"num_success": 50, "command_name": "object_pose"}
    )
    object_out_of_reach = DoneTerm(func=object_away_from_robot, params={"threshold": 0.3})


@configclass
class FastWhirlEnvCfg(ManagerBasedRLEnvCfg):
    """20 Hz BrainCo Revo3 in-hand reorientation environment on Newton 1.6.1 MJWarp."""

    scene: FastWhirlSceneCfg = FastWhirlSceneCfg(num_envs=1500, env_spacing=2.0, replicate_physics=True)
    sim: SimulationCfg = SimulationCfg(
        default_visualizer_cfg=KitVisualizerCfg(
            eye=(-0.35, -0.35, 0.85), lookat=(0.02, 0.0, 0.565), origin_type="env", origin_env_index=0
        ),
        physics_material=RigidBodyMaterialBaseCfg(static_friction=1.0, dynamic_friction=1.0),
        physics=FastWhirlPhysicsCfg(),
    )
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    num_rerenders_on_reset: int = 1

    def __post_init__(self):
        from .adapter import TransitionRecorderCfg

        settings = FastWhirlConfig()
        self.scene.robot = REVO3_HAND_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.spawn.usd_path = str(REVO3_COMPACT_USD)
        self.scene.robot.init_state.joint_pos = dict(zip(REVO3_JOINT_NAMES, REVO3_HOME_POSITION))
        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/object",
            spawn=sim_utils.UsdFileCfg(
                usd_path=DEFAULT_DIE_USD,
                activate_contact_sensors=False,
                rigid_props=[
                    sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=False),
                    PhysxRigidBodyCfg(
                        disable_gravity=False,
                        enable_gyroscopic_forces=True,
                        solver_position_iteration_count=8,
                        solver_velocity_iteration_count=0,
                        sleep_threshold=0.005,
                        stabilization_threshold=0.0025,
                        max_depenetration_velocity=1000.0,
                    ),
                ],
                mass_props=None,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.02, -0.01, 0.565), rot=(0.0, 0.0, 0.0, 1.0)),
        )
        self.sim.dt = 1.0 / 120.0
        self.decimation = 6
        self.sim.render_interval = 6
        self.episode_length_s = 20.0
        self.recorders = TransitionRecorderCfg()
        self.commands.object_pose.orientation_success_threshold = settings.hold_angle_threshold
        self.commands.object_pose.hold_speed_threshold = settings.hold_speed_threshold
        self.commands.object_pose.hold_duration = settings.hold_duration
        self.actions.joint_pos.alpha = settings.ema_alpha
        self.rewards.success_bonus.weight = settings.success_bonus
        self.rewards.action_rate_l2.weight = -settings.action_rate_weight
        self.rewards.joint_vel_l2.weight = -settings.joint_vel_weight
        self.rewards.action_l2.weight = -settings.action_l2_weight
        self.rewards.action_second_diff_l2.weight = -settings.action_second_diff_weight
        self.rewards.hand_pose.weight = -settings.hand_pose_weight


@configclass
class FastWhirlSphereEnvCfg(FastWhirlEnvCfg):
    """Single-sphere 0.15 s hold benchmark environment."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1536
        self.scene.object.spawn.usd_path = DEFAULT_SPHERE_USD
        self.scene.object.init_state.pos = (0.02, 0.0, 0.565)
        self.commands.object_pose.orientation_success_threshold = 0.15
        self.commands.object_pose.hold_speed_threshold = 0.5
        self.commands.object_pose.hold_duration = 0.15
        vis_cfg = getattr(self.commands.object_pose, "goal_pose_visualizer_cfg", None)
        if vis_cfg is not None and hasattr(vis_cfg, "markers") and "goal" in vis_cfg.markers:
            if hasattr(vis_cfg.markers["goal"], "usd_path"):
                vis_cfg.markers["goal"].usd_path = DEFAULT_SPHERE_USD
