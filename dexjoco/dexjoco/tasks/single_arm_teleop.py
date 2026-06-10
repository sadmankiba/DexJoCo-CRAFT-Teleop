from __future__ import annotations

import gymnasium as gym

from .hamer_teleop import (
    HamerTeleopConfig,
    SingleArmHamerTeleopWrapper,
    load_hamer_teleop_config,
)
from .policy_wrappers import SingleArmPolicyWrapper
from .sim_teleop import SingleArmTeleopConfig, SingleArmViveHandTeleopWrapper


def wrap_single_arm_teleop(
    env: gym.Env,
    *,
    policy_mode: bool,
    teleop_source: str,
    hand: str,
    vive_config: SingleArmTeleopConfig,
    hamer_config: HamerTeleopConfig | None = None,
    hamer_config_path=None,
    hamer_overrides=None,
) -> gym.Env:
    if policy_mode:
        return SingleArmPolicyWrapper(env)

    if teleop_source == "vive":
        return SingleArmViveHandTeleopWrapper(env, vive_config)

    if teleop_source == "hamer":
        if hand != "craft":
            raise ValueError("HaMeR teleoperation requires hand='craft'.")
        teleop = hamer_config or load_hamer_teleop_config(
            hamer_config_path,
            hamer_overrides,
        )
        if not isinstance(teleop, HamerTeleopConfig):
            raise TypeError(f"hamer_config must be HamerTeleopConfig, got {type(teleop)!r}.")
        return SingleArmHamerTeleopWrapper(env, teleop)

    raise ValueError(f"Unsupported single-arm teleop_source {teleop_source!r}.")
