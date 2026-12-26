"""FastWhirl training and sensor-noise configurations."""

from __future__ import annotations

from dataclasses import dataclass
import math


# Canonical 21-DOF Revo3 right-hand grasp cradle pose (radians).
REVO3_HOME_POSITION: tuple[float, ...] = (
    1.0, 0.65, 0.325, 0.325, 0.2375,
    0.0, 0.55, 0.85, 0.475,
    0.0, 0.55, 0.85, 0.475,
    0.0, 0.55, 0.85, 0.475,
    0.0, 0.55, 0.85, 0.475,
)


def required_hold_steps(dt: float, duration: float = 0.5) -> int:
    if dt <= 0 or duration <= 0:
        raise ValueError("Control dt and hold duration must be positive")
    n = round(duration / dt)
    if n < 1 or not math.isclose(n * dt, duration, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError("Hold duration must be a positive integer number of control steps")
    return n


@dataclass
class PerceptionNoiseCfg:
    """Realistic encoder and object-pose observation noise injected identically in sim and rollouts."""

    enabled: bool = True
    joint_enabled: bool = True
    joint_noise_std: float = 0.005
    joint_bias_std: float = 0.01
    joint_delay_max_steps: int = 1
    max_period: int = 3
    jitter_probability: float = 0.1
    failure_probability: float = 0.3
    position_noise: float = 0.012
    position_bias: float = 0.012
    rotation_noise_deg: float = 1.0
    rotation_bias_deg: float = 0.1
    failure_position_extent: float = 0.15

    def __post_init__(self) -> None:
        if self.max_period < 1:
            raise ValueError("max_period must be positive")
        if not isinstance(self.joint_delay_max_steps, int) or self.joint_delay_max_steps < 0:
            raise ValueError("joint_delay_max_steps must be a nonnegative integer")
        if not 0.0 <= self.jitter_probability <= 1.0 or not 0.0 <= self.failure_probability <= 1.0:
            raise ValueError("Perception probabilities must lie in [0, 1]")
        if min(
            self.position_noise,
            self.position_bias,
            self.rotation_noise_deg,
            self.rotation_bias_deg,
            self.failure_position_extent,
            self.joint_noise_std,
            self.joint_bias_std,
        ) < 0.0:
            raise ValueError("Noise magnitudes must be nonnegative")


@dataclass
class FastWhirlConfig:
    """Hyperparameters for FastWhirl (Contact-Aware Twin-MinG World Models at 20 Hz)."""

    # Control and task reward contract (20 Hz control, 120 Hz Newton MJWarp physics)
    control_dt: float = 1.0 / 20.0
    ema_alpha: float = 0.5
    action_home: tuple[float, ...] = REVO3_HOME_POSITION
    action_offset_scale: float = 0.5
    action_warmup_s: float = 0.4
    hand_pose_weight: float = 0.2
    success_bonus: float = 250.0 * (20.0 / 30.0)
    action_rate_weight: float = 0.01 * (20.0 / 30.0) ** 2 * 2.5
    joint_vel_weight: float = 2.5e-5 * 2.5
    action_l2_weight: float = 1e-4 * 2.5
    action_second_diff_weight: float = 0.01 * (20.0 / 30.0) ** 2 * 2.5
    hold_angle_threshold: float = 0.1
    hold_speed_threshold: float = 0.5
    hold_duration: float = 0.5

    # Local contact geometry (30 hand landmarks -> 300-D local features + 5-term auxiliary loss)
    compile_geometry: bool = True
    geometry_loss_weight: float = 0.5

    # Twin world models & Twin-MinG pessimistic return aggregation
    wm_ensemble: int = 2
    wm_ming_beta: float = 0.50
    wm_hidden: tuple[int, ...] = (1536, 1536, 1536)
    wm_window: int = 8
    horizon: int = 8
    wm_updates: int = 7
    wm_batch: int = 2048
    wm_norm_window: float = 3_000_000.0
    wm_lr_scale: float = 1.5
    wm_weight_decay: float = 1e-4
    wm_beta2: float = 0.95
    wm_grad_clip: float = 5.0
    wm_state_grad_clip: float = 12.0
    wm_huber_delta: float = 3.0
    wm_step_decay: float = 0.94

    # Deployable 10x124 observation-history Actor & Twin 101-bin Symlog Critic
    history: int = 10
    actor_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    actor_batch: int = 4096
    actor_ema_decay: float = 0.995
    critic_hidden: tuple[int, ...] = (1024, 512, 256)
    critic_bins: int = 101
    critic_symlog_max: float = 6.0
    critic_ema_decay: float = 0.90
    critic_epochs: int = 5
    critic_minibatches: int = 4

    # Contact-gradient conditioning & smooth rollout return shaping
    gamma: float = 0.99**1.5
    lam: float = 0.95**1.5
    actor_lam: float = 0.95
    survival_width: float = 0.011
    state_grad_clip: float = 6.0
    autoclip_p90_mult: float = 3.0
    tanh_grad_floor: float = 0.12
    logit_bound_weight: float = 0.008
    logit_bound_margin: float = 2.7
    hold_ste_scale: float = 0.20
    progress_shaping_weight: float = 1.15
    progress_anneal_start: int = 1200
    progress_anneal_end: int = 4800

    # Replay, warmup, exploration, and optimization schedules
    buffer_steps: int = 1000
    warmup_steps: int = 64
    event_capacity: int = 4096
    event_fraction: float = 0.25
    actor_event_capacity: int = 8192
    actor_event_fraction: float = 0.15
    wm_only_iters: int = 120
    actor_ramp_iters: int = 180
    utd: float = 0.50
    learning_rate: float = 2e-4
    lr_decay_iters: int = 20000
    exploration: float = 0.1
    exploration_end: float = 0.035
    exploration_floor: float = 0.068
    exploration_anneal_start: int = 5000
    exploration_anneal_end: int = 16000

    # Execution & compilation (tuned for a single NVIDIA RTX 5090, 32 GB VRAM)
    microbatch: int = 128
    wm_microbatch: int | None = 2048
    actor_microbatch: int | None = 2048
    critic_microbatch: int | None = 32768
    amp: str = "bf16"
    compile_models: bool = True

    def __post_init__(self) -> None:
        if self.control_dt <= 0 or not 0.0 < self.ema_alpha <= 1.0:
            raise ValueError("Invalid control_dt or ema_alpha")
        if len(self.action_home) != 21 or not all(math.isfinite(x) for x in self.action_home):
            raise ValueError("21 finite Revo3 home joint angles are required")
        if self.action_offset_scale <= 0 or self.action_warmup_s < 0:
            raise ValueError("Invalid action_offset_scale or action_warmup_s")
        required_hold_steps(self.control_dt, self.hold_duration)
        if self.hold_angle_threshold <= 0 or self.hold_speed_threshold <= 0:
            raise ValueError("Hold thresholds must be positive")
        if self.wm_ensemble < 1:
            raise ValueError("wm_ensemble must be >= 1")
        if not math.isfinite(self.wm_ming_beta) or self.wm_ming_beta < 0.0:
            raise ValueError("wm_ming_beta must be finite and nonnegative")
        if self.amp not in ("none", "bf16"):
            raise ValueError("amp must be 'none' or 'bf16'")
        if self.critic_bins < 2 or self.critic_symlog_max <= 0:
            raise ValueError("Invalid critic distributional bins configuration")
        if self.buffer_steps < self.wm_window or self.warmup_steps < self.wm_window:
            raise ValueError("Replay/warmup must cover wm_window")
        if self.actor_batch * self.horizon < self.critic_minibatches or self.utd <= 0:
            raise ValueError("Invalid update schedule")
