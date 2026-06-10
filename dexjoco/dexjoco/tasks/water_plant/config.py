from typing import Literal

from ...sim.envs.panda_water_plant_env import PandaWaterPlantGymEnv
from ..config import TaskConfigBase
from ..obs_adapters import DexjocoObsAdapter
from ..policy_wrappers import SingleArmPolicyWrapper
from ..hamer_teleop import (
    HamerTeleopConfig,
    SingleArmHamerTeleopWrapper,
    load_hamer_teleop_config,
)
from ..sim_teleop import (
    SingleArmTeleopConfig,
    SingleArmViveHandTeleopWrapper,
)


class TaskConfig(TaskConfigBase):
    """Minimal water_plant config centered on simulated teleoperation capture."""

    proprio_keys = [
        "tcp_pose",
        "gripper_pose",
        "spray_ori_pose",
        "plant_ori_pose",
        "table_delta_height",
    ]
    teleop = SingleArmTeleopConfig(pose_scale=1.5)

    def get_environment(
        self,
        policy_mode: bool = False,
        render_mode: Literal["rgb_array", "human"] = "human",
        randomize: bool = False,
        **kwargs,
    ):
        teleop_source = kwargs.pop("teleop_source", "vive")
        hand = kwargs.get("hand", "allegro")
        hamer_config = kwargs.pop("hamer_config", None)
        hamer_config_path = kwargs.pop("hamer_config_path", None)
        hamer_overrides = kwargs.pop("hamer_overrides", None)
        env = PandaWaterPlantGymEnv(
            render_mode=render_mode,
            randomize=randomize,
            hz=30,
            **kwargs,
        )
        if policy_mode:
            env = SingleArmPolicyWrapper(env)
        else:
            if teleop_source == "hamer":
                if hand != "craft":
                    raise ValueError("HaMeR teleoperation currently requires hand='craft'.")
                teleop = hamer_config or load_hamer_teleop_config(
                    hamer_config_path,
                    hamer_overrides,
                )
                if not isinstance(teleop, HamerTeleopConfig):
                    raise TypeError(f"hamer_config must be HamerTeleopConfig, got {type(teleop)!r}.")
                env = SingleArmHamerTeleopWrapper(env, teleop)
            else:
                env = SingleArmViveHandTeleopWrapper(env, self.teleop)
        env = DexjocoObsAdapter(env, proprio_keys=self.proprio_keys)
        return env

    def process_demos(self, demo):
        return demo
