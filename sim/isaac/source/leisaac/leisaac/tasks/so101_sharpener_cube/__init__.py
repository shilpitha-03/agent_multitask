import gymnasium as gym

# one id per real-dataset instruction (task_index 0, 1, 2)
for _id, _cfg in (
    ("LeIsaac-SO101-SharpenerCube-v0", "SharpenerCubeEnvCfg"),  # red cube -> brown cup
    ("LeIsaac-SO101-SharpenerCube-Yellow-v0", "SharpenerCubeYellowEnvCfg"),  # yellow cube -> brown cup
    ("LeIsaac-SO101-SharpenerCube-Sharpener-v0", "SharpenerCubeSharpenerEnvCfg"),  # sharpener -> red cup
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}.sharpener_cube_env_cfg:{_cfg}"},
    )
