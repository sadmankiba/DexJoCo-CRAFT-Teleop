from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation as R

_HAMER_REPO = Path(__file__).resolve().parents[5] / "hand-hamer-vision-teleop"


@dataclass(frozen=True)
class HamerTeleopConfig:
    hamer_root: Optional[Union[str, Path]] = None
    camera: str = "video"
    video_path: Optional[Union[str, Path]] = None
    device_index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    realsense_serial: Optional[str] = None
    video_start_frame: int = 0
    max_frames: Optional[int] = None
    image_scale: float = 1.0
    score_thr: float = 0.5
    batch_size: int = 8
    selection: str = "largest_area"
    position_mode: str = "cam_t"
    orientation_mode: str = "global_orient"
    pose_scale: float = 1.5
    craft_calibration_file: Optional[Union[str, Path]] = None
    craft_smoothing_alpha: float = 0.5
    visualize_joints: bool = False
    auto_enable: bool = False


class SingleArmHamerTeleopWrapper(gym.ActionWrapper):
    """Drive a single-arm DexJoCo task from HaMeR video/camera predictions."""

    def __init__(self, env, config: HamerTeleopConfig):
        super().__init__(env)
        self.config = config
        self.intervened = bool(config.auto_enable)
        self.reset_trigger = False
        self._key_callback_window = None
        self._camera = None
        self._model = None
        self._model_cfg = None
        self._vitpose = None
        self._device = None
        self._adapter = None
        self._camera_config = None
        self._create_camera = None
        self._CameraConfig = None
        self._right_hand_bboxes_from_vitpose = None
        self._run_hamer_on_boxes = None
        self._setup_hamer_models = None
        self._current_measurement = None
        self._current_annotated_frame = None
        self._teleop_start_measurement = None
        self._teleop_start_world = None
        self._ee_start = None

        self._ensure_hamer_imports()
        self._ensure_models_loaded()
        self._start_camera()
        self._ensure_key_callback()

    def _ensure_hamer_imports(self):
        root = Path(self.config.hamer_root).expanduser() if self.config.hamer_root else _HAMER_REPO
        if not (root / "hamer").is_dir():
            raise FileNotFoundError(
                f"Could not find HaMeR checkout under {root}. Pass hamer_root explicitly."
            )
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))

        from camera_sources import CameraConfig, create_camera
        from hamer_craft_bridge import HamerCraftAdapter
        from live_hamer_utils import annotate_hamer_joints, right_hand_bboxes_from_vitpose, run_hamer_on_boxes, setup_hamer_models

        self._CameraConfig = CameraConfig
        self._create_camera = create_camera
        self._HamerCraftAdapter = HamerCraftAdapter
        self._annotate_hamer_joints = annotate_hamer_joints
        self._right_hand_bboxes_from_vitpose = right_hand_bboxes_from_vitpose
        self._run_hamer_on_boxes = run_hamer_on_boxes
        self._setup_hamer_models = setup_hamer_models

    def _ensure_models_loaded(self):
        if self._model is not None:
            return
        cwd = Path.cwd()
        try:
            # Some HaMeR helpers resolve relative assets from the repo root.
            import os

            os.chdir(self.config.hamer_root if self.config.hamer_root is not None else _HAMER_REPO)
            self._model, self._model_cfg, self._vitpose, _, self._device = self._setup_hamer_models(
                include_renderer=False
            )
        finally:
            import os

            os.chdir(cwd)
        self._adapter = self._HamerCraftAdapter(
            calibration_file=self.config.craft_calibration_file,
            smoothing_alpha=self.config.craft_smoothing_alpha,
        )

    def _start_camera(self):
        camera_config = self._CameraConfig(
            camera=self.config.camera,
            device_index=self.config.device_index,
            width=self.config.width,
            height=self.config.height,
            fps=self.config.fps,
            serial=self.config.realsense_serial,
            video_path=None if self.config.video_path is None else str(Path(self.config.video_path).expanduser()),
            video_start_frame=self.config.video_start_frame,
            max_frames=self.config.max_frames,
        )
        self._camera_config = camera_config
        self._camera = self._create_camera(camera_config)
        self._camera.start()

    def _ensure_key_callback(self):
        try:
            import glfw
        except Exception:
            return

        window = None
        for viewer_attr in ("_mj_viewer", "_viewer"):
            viewer = getattr(self.env, viewer_attr, None)
            if viewer is None:
                continue
            window = getattr(viewer, "window", None) or getattr(getattr(viewer, "viewer", None), "window", None)
            if window is not None:
                break
        if window is None or window is self._key_callback_window:
            return
        glfw.set_key_callback(window, self.glfw_on_key)
        self._key_callback_window = window

    def glfw_on_key(self, window, key, scancode, action, mods):
        del window, scancode, mods
        try:
            import glfw
        except Exception:
            return

        if action == glfw.PRESS and key == glfw.KEY_SEMICOLON:
            self.intervened = not self.intervened
            if self.intervened:
                print(f"HaMeR teleoperation will be enabled in 2.0s...")
                time.sleep(2.0)
                self._teleop_start_measurement = None
                self._teleop_start_world = None
                self._ee_start = None
            else:
                self._teleop_start_measurement = None
                self._teleop_start_world = None
                self._ee_start = None
            print(f"HaMeR teleoperation {'enabled' if self.intervened else 'disabled'}.")

        if action == glfw.PRESS and key == glfw.KEY_R:
            self.reset_trigger = True

    def _read_measurement(self):
        if self._camera is None:
            return None

        frame = self._camera.read_latest()
        if frame is None:
            return None

        img_cv2, bboxes, is_right, hand_keypoints = self._right_hand_bboxes_from_vitpose(
            self._vitpose,
            frame,
            scale=self.config.image_scale,
            score_thr=self.config.score_thr,
        )
        if not bboxes:
            self._current_annotated_frame = self._annotate_hamer_joints(
                img_cv2, [], hand_keypoints, bboxes, status="No hand detected"
            )
            return None

        collect_joints = self.config.position_mode == "wrist_joint" or self.config.visualize_joints
        hamer_results, _ = self._run_hamer_on_boxes(
            self._model,
            self._model_cfg,
            self._device,
            img_cv2,
            bboxes,
            is_right,
            batch_size=self.config.batch_size,
            collect_joints=collect_joints,
        )
        if not hamer_results:
            self._current_annotated_frame = self._annotate_hamer_joints(
                img_cv2, [], hand_keypoints, bboxes, status="No HaMeR result"
            )
            return None

        index = self._select_hand_index(bboxes)
        result = hamer_results[index]
        self._current_annotated_frame = self._annotate_hamer_joints(
            img_cv2, hamer_results, hand_keypoints, bboxes
        )
        craft_values = self._adapter.hamer_result_to_craft_values(result)
        return {
            "position": np.asarray(result["cam_t"], dtype=np.float64),
            "orientation": np.asarray(result.get("global_orient"), dtype=np.float64),
            "craft_values": craft_values,
            "confidence": 1.0,
            "frame": img_cv2,
            "result": result,
        }

    def _select_hand_index(self, bboxes):
        if self.config.selection == "first" or len(bboxes) <= 1:
            return 0
        if self.config.selection == "highest_confidence":
            return 0
        areas = []
        for bbox in bboxes:
            x1, y1, x2, y2 = bbox
            areas.append((x2 - x1) * (y2 - y1))
        return int(np.argmax(areas))

    def _measurement_to_transform(self, measurement):
        position = np.asarray(measurement["position"], dtype=np.float64)
        orientation = measurement.get("orientation")
        transform = np.eye(4, dtype=np.float64)
        transform[:3, 3] = position
        if orientation is not None and self.config.orientation_mode != "none":
            orientation = np.asarray(orientation, dtype=np.float64).reshape(-1)
            if orientation.size == 3:
                transform[:3, :3] = R.from_rotvec(orientation).as_matrix()
        return transform

    def _quaternion_from_matrix(self, matrix):
        quat_xyzw = R.from_matrix(matrix).as_quat()
        return np.asarray((quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]), dtype=np.float64)

    def _hold_pose_action(self):
        ee_pose = self.env.get_end_effector_pose_matrix()
        return np.concatenate([ee_pose[:3, 3], self._quaternion_from_matrix(ee_pose[:3, :3])], axis=0)

    def _teleop_pose_action(self, measurement):
        current_world = self._measurement_to_transform(measurement)
        if self._teleop_start_measurement is None:
            self._teleop_start_measurement = measurement
            self._teleop_start_world = current_world.copy()
            self._ee_start = self.env.get_end_effector_pose_matrix().copy()

        try:
            delta = np.linalg.inv(self._teleop_start_world) @ current_world
        except np.linalg.LinAlgError:
            return self._hold_pose_action()

        delta[:3, 3] *= float(self.config.pose_scale)
        target = self._ee_start @ delta
        return np.concatenate([target[:3, 3], self._quaternion_from_matrix(target[:3, :3])], axis=0)

    def _hand_action(self, measurement):
        if measurement is None or measurement.get("craft_values") is None:
            return np.zeros(15, dtype=np.float64)
        return np.asarray(measurement["craft_values"], dtype=np.float64)

    def action(self, action: np.ndarray):
        measurement = self._read_measurement()
        self._current_measurement = measurement

        if not self.intervened or measurement is None:
            pose_action = self._hold_pose_action()
            hand_action = np.zeros(15, dtype=np.float64)
        else:
            pose_action = self._teleop_pose_action(measurement)
            hand_action = self._hand_action(measurement)

        return np.concatenate([pose_action, hand_action], axis=0)

    def step(self, action):
        self._ensure_key_callback()
        teleop_action = self.action(action)
        obs, rew, done, truncated, info = self.env.step(teleop_action)
        info = dict(info)
        info["intervene_action"] = teleop_action
        if self.reset_trigger:
            info["manual_reset"] = True
            self.reset_trigger = False
        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._ensure_key_callback()
        self.intervened = bool(self.config.auto_enable)
        self.reset_trigger = False
        self._teleop_start_measurement = None
        self._teleop_start_world = None
        self._ee_start = None
        self._current_measurement = None
        return obs, info

    def close(self):
        try:
            if self._camera is not None:
                self._camera.stop()
        finally:
            self.env.close()
