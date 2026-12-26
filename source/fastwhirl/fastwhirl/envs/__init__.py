"""Gymnasium registration for FastWhirl Revo3 Newton MJWarp environments."""

TASK_ID = "FastWhirl-Revo3-MultiObject-v1"
TASK_ID_SPHERE = "FastWhirl-Revo3-Sphere-v1"


def register_envs() -> None:
    try:
        import gymnasium as gym
    except ImportError:
        return

    if TASK_ID not in gym.registry:
        gym.register(
            id=TASK_ID,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": "fastwhirl.envs.env_cfg:FastWhirlEnvCfg",
            },
        )

    if TASK_ID_SPHERE not in gym.registry:
        gym.register(
            id=TASK_ID_SPHERE,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": "fastwhirl.envs.env_cfg:FastWhirlSphereEnvCfg",
            },
        )


register_envs()
