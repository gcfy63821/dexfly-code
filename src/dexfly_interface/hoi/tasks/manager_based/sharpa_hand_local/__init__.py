"""Gym registration for the hand-local Sharpa task (v0.5 Stage A)."""

import gymnasium as gym

gym.register(
    id="Sharpa-Hand-Local-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.hand_local_env_cfg:HandLocalEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:HandLocalPPORunnerCfg",
    },
)
