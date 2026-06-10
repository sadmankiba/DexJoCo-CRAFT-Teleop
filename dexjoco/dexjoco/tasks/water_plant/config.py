from typing import Literal

from ...sim.envs.panda_water_plant_env import PandaWaterPlantGymEnv
from ..config import TaskConfigBase
from ..obs_adapters import DexjocoObsAdapter
from ..policy_wrappers import SingleArmPolicyWrapper
from ..hamer_teleop import HamerTeleopConfig, SingleArmHamerTeleopWrapper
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
        hamer_kwargs = {
            "hamer_root": kwargs.pop("hamer_root", None),
            "hamer_camera": kwargs.pop("hamer_camera", "video"),
            "hamer_video_path": kwargs.pop("hamer_video_path", None),
            "hamer_device_index": kwargs.pop("hamer_device_index", 0),
            "hamer_width": kwargs.pop("hamer_width", 640),
            "hamer_height": kwargs.pop("hamer_height", 480),
            "hamer_fps": kwargs.pop("hamer_fps", 30),
            "hamer_realsense_serial": kwargs.pop("hamer_realsense_serial", None),
            "hamer_video_start_frame": kwargs.pop("hamer_video_start_frame", 0),
            "hamer_max_frames": kwargs.pop("hamer_max_frames", None),
            "hamer_image_scale": kwargs.pop("hamer_image_scale", 1.0),
            "hamer_score_thr": kwargs.pop("hamer_score_thr", 0.5),
            "hamer_batch_size": kwargs.pop("hamer_batch_size", 8),
            "hamer_selection": kwargs.pop("hamer_selection", "largest_area"),
            "hamer_position_mode": kwargs.pop("hamer_position_mode", "cam_t"),
            "hamer_orientation_mode": kwargs.pop("hamer_orientation_mode", "none"),
            "hamer_pose_scale": kwargs.pop("hamer_pose_scale", (1.5, 1.8, 0.03)),
            "hamer_axes": kwargs.pop("hamer_axes", (0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0)),
            "hamer_workspace_delta_low": kwargs.pop("hamer_workspace_delta_low", (-0.25, -0.25, -0.20)),
            "hamer_workspace_delta_high": kwargs.pop("hamer_workspace_delta_high", (0.25, 0.25, 0.25)),
            "hamer_filter_alpha": kwargs.pop("hamer_filter_alpha", 0.35),
            "hamer_filter_max_step": kwargs.pop("hamer_filter_max_step", 0.04),
            "hamer_craft_calibration_file": kwargs.pop("hamer_craft_calibration_file", None),
            "hamer_craft_smoothing_alpha": kwargs.pop("hamer_craft_smoothing_alpha", 0.5),
            "hamer_visualize_joints": kwargs.pop("hamer_visualize_joints", False),
            "hamer_auto_enable": kwargs.pop("hamer_auto_enable", False),
            "hamer_debug_log_interval": kwargs.pop("hamer_debug_log_interval", 0),
            "hamer_record_visuals": kwargs.pop("hamer_record_visuals", False),
        }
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
                teleop = HamerTeleopConfig(
                    hamer_root=hamer_kwargs["hamer_root"],
                    camera=hamer_kwargs["hamer_camera"],
                    video_path=hamer_kwargs["hamer_video_path"],
                    device_index=hamer_kwargs["hamer_device_index"],
                    width=hamer_kwargs["hamer_width"],
                    height=hamer_kwargs["hamer_height"],
                    fps=hamer_kwargs["hamer_fps"],
                    realsense_serial=hamer_kwargs["hamer_realsense_serial"],
                    video_start_frame=hamer_kwargs["hamer_video_start_frame"],
                    max_frames=hamer_kwargs["hamer_max_frames"],
                    image_scale=hamer_kwargs["hamer_image_scale"],
                    score_thr=hamer_kwargs["hamer_score_thr"],
                    batch_size=hamer_kwargs["hamer_batch_size"],
                    selection=hamer_kwargs["hamer_selection"],
                    position_mode=hamer_kwargs["hamer_position_mode"],
                    orientation_mode=hamer_kwargs["hamer_orientation_mode"],
                    pose_scale=hamer_kwargs["hamer_pose_scale"],
                    axes=hamer_kwargs["hamer_axes"],
                    workspace_delta_low=hamer_kwargs["hamer_workspace_delta_low"],
                    workspace_delta_high=hamer_kwargs["hamer_workspace_delta_high"],
                    filter_alpha=hamer_kwargs["hamer_filter_alpha"],
                    filter_max_step=hamer_kwargs["hamer_filter_max_step"],
                    craft_calibration_file=hamer_kwargs["hamer_craft_calibration_file"],
                    craft_smoothing_alpha=hamer_kwargs["hamer_craft_smoothing_alpha"],
                    visualize_joints=hamer_kwargs["hamer_visualize_joints"],
                    auto_enable=hamer_kwargs["hamer_auto_enable"],
                    debug_log_interval=hamer_kwargs["hamer_debug_log_interval"],
                    record_visuals=hamer_kwargs["hamer_record_visuals"],
                )
                env = SingleArmHamerTeleopWrapper(env, teleop)
            else:
                env = SingleArmViveHandTeleopWrapper(env, self.teleop)
        env = DexjocoObsAdapter(env, proprio_keys=self.proprio_keys)
        return env

    def process_demos(self, demo):
        return demo
