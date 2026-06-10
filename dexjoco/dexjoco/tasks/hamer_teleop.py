from __future__ import annotations

import sys
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Mapping, Optional, Sequence, Union

import gymnasium as gym
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

_HAMER_REPO = Path(__file__).resolve().parents[5] / "hand-hamer-vision-teleop"
DEFAULT_HAMER_TELEOP_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "teleop" / "hamer_water_plant.yaml"
)


@dataclass(frozen=True)
class HamerTeleopConfig:
    hamer_root: Optional[Union[str, Path]]
    camera: str
    video_path: Optional[Union[str, Path]]
    device_index: int
    width: int
    height: int
    fps: int
    realsense_serial: Optional[str]
    video_start_frame: int
    max_frames: Optional[int]
    image_scale: float
    score_thr: float
    batch_size: int
    selection: str
    position_mode: str
    orientation_mode: str
    pose_scale: Union[float, Sequence[float]]
    axes: Sequence[float]
    workspace_delta_low: Optional[Sequence[float]]
    workspace_delta_high: Optional[Sequence[float]]
    filter_alpha: float
    filter_max_step: Optional[float]
    craft_calibration_file: Optional[Union[str, Path]]
    craft_smoothing_alpha: float
    visualize_joints: bool
    auto_enable: bool
    debug_log_interval: int
    record_visuals: bool


def load_hamer_teleop_config(
    config_path: Optional[Union[str, Path]] = None,
    overrides: Optional[Mapping[str, object]] = None,
) -> HamerTeleopConfig:
    path = (
        Path(config_path).expanduser()
        if config_path
        else DEFAULT_HAMER_TELEOP_CONFIG_PATH
    )
    if not path.is_absolute():
        path = Path.cwd() / path
    with path.open("r") as f:
        config_data = yaml.safe_load(f) or {}
    if not isinstance(config_data, dict):
        raise ValueError(f"HaMeR teleop config must be a mapping: {path}")

    field_names = {field.name for field in fields(HamerTeleopConfig)}
    unknown = sorted(set(config_data) - field_names)
    if unknown:
        raise ValueError(f"Unknown HaMeR teleop config keys in {path}: {unknown}")

    merged = dict(config_data)
    for key, value in (overrides or {}).items():
        if key not in field_names:
            raise ValueError(f"Unknown HaMeR teleop override {key!r}; expected one of {sorted(field_names)}")
        merged[key] = value

    missing = sorted(field_names - set(merged))
    if missing:
        raise ValueError(f"Missing HaMeR teleop config keys in {path}: {missing}")

    return HamerTeleopConfig(**merged)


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
        self._source_display = None
        self._current_measurement = None
        self._current_annotated_frame = None
        self._source_exhausted = False
        self._teleop_start_measurement = None
        self._ee_start = None
        self._hamer_start_rot = None
        self._filtered_target_pos = None
        self._step_count = 0

        self._position_scale = self._as_vec3(config.pose_scale, "pose_scale")
        self._axes = np.asarray(config.axes, dtype=np.float64).reshape(3, 3)
        self._workspace_delta_low = self._optional_vec3(config.workspace_delta_low)
        self._workspace_delta_high = self._optional_vec3(config.workspace_delta_high)

        self._ensure_hamer_imports()
        if config.visualize_joints:
            self._source_display = self._SafeDisplay()
        self._ensure_models_loaded()
        self._start_camera()
        self._ensure_key_callback()

    def _as_vec3(self, value, name: str) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim == 0:
            return np.repeat(float(arr), 3)
        arr = arr.reshape(-1)
        if arr.size != 3:
            raise ValueError(f"{name} must be a scalar or 3-vector, got {value!r}.")
        return arr

    def _optional_vec3(self, value) -> Optional[np.ndarray]:
        if value is None:
            return None
        return self._as_vec3(value, "optional vector")

    def _reset_teleop_calibration(self):
        self._teleop_start_measurement = None
        self._ee_start = None
        self._hamer_start_rot = None
        self._filtered_target_pos = None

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
        from live_hamer_utils import (
            SafeDisplay,
            annotate_hamer_joints,
            right_hand_bboxes_from_vitpose,
            run_hamer_on_boxes,
            setup_hamer_models,
        )

        self._CameraConfig = CameraConfig
        self._create_camera = create_camera
        self._HamerCraftAdapter = HamerCraftAdapter
        self._SafeDisplay = SafeDisplay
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
                self._reset_teleop_calibration()
            else:
                self._reset_teleop_calibration()
            print(f"HaMeR teleoperation {'enabled' if self.intervened else 'disabled'}.")

        if action == glfw.PRESS and key == glfw.KEY_R:
            self.reset_trigger = True

    def _publish_annotated_frame(self, frame):
        self._current_annotated_frame = frame
        if self._source_display is None:
            return
        self._source_display.show("HaMeR source", frame)
        key = self._source_display.wait_key(1)
        if key in (ord("q"), 27):
            self._source_exhausted = True
        elif key == ord("r"):
            self.reset_trigger = True

    def _read_measurement(self):
        self._current_annotated_frame = None
        if self._camera is None:
            return None

        frame = self._camera.read_latest()
        if frame is None:
            self._source_exhausted = bool(getattr(self._camera, "finished", False))
            return None
        self._source_exhausted = False
        wants_visual = self.config.visualize_joints or self.config.record_visuals

        img_cv2, bboxes, is_right, hand_keypoints = self._right_hand_bboxes_from_vitpose(
            self._vitpose,
            frame,
            scale=self.config.image_scale,
            score_thr=self.config.score_thr,
        )
        if not bboxes:
            if wants_visual:
                self._publish_annotated_frame(
                    self._annotate_hamer_joints(
                        img_cv2, [], hand_keypoints, bboxes, status="No hand detected"
                    )
                )
            return None

        collect_joints = (
            self.config.position_mode == "wrist_joint"
            or wants_visual
        )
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
            if wants_visual:
                self._publish_annotated_frame(
                    self._annotate_hamer_joints(
                        img_cv2, [], hand_keypoints, bboxes, status="No HaMeR result"
                    )
                )
            return None

        index = self._select_hand_index(bboxes)
        result = hamer_results[index]
        if wants_visual:
            self._publish_annotated_frame(
                self._annotate_hamer_joints(
                    img_cv2, hamer_results, hand_keypoints, bboxes
                )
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

    def _orientation_matrix(self, measurement):
        orientation = measurement.get("orientation")
        if orientation is None:
            return None
        orientation = np.asarray(orientation, dtype=np.float64)
        if orientation.shape == (3, 3):
            return orientation
        orientation = orientation.reshape(-1)
        if orientation.size == 3:
            return R.from_rotvec(orientation).as_matrix()
        return None

    def _quaternion_from_matrix(self, matrix):
        quat_xyzw = R.from_matrix(matrix).as_quat()
        return np.asarray((quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]), dtype=np.float64)

    def _hold_pose_action(self):
        ee_pose = self.env.get_end_effector_pose_matrix()
        return np.concatenate([ee_pose[:3, 3], self._quaternion_from_matrix(ee_pose[:3, :3])], axis=0)

    def _filter_target_position(self, target_pos: np.ndarray) -> np.ndarray:
        if self._filtered_target_pos is None:
            self._filtered_target_pos = target_pos.copy()
            return target_pos

        alpha = float(self.config.filter_alpha)
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"filter_alpha must be in (0, 1], got {alpha}.")

        filtered = self._filtered_target_pos + alpha * (target_pos - self._filtered_target_pos)
        max_step = self.config.filter_max_step
        if max_step is not None and max_step > 0:
            step = filtered - self._filtered_target_pos
            step_norm = float(np.linalg.norm(step))
            if step_norm > max_step:
                filtered = self._filtered_target_pos + step / step_norm * max_step

        self._filtered_target_pos = filtered.copy()
        return filtered

    def _target_orientation_matrix(self, measurement):
        ee_start_rot = self._ee_start[:3, :3]
        if self.config.orientation_mode == "none":
            return ee_start_rot

        current_rot = self._orientation_matrix(measurement)
        if current_rot is None:
            return ee_start_rot

        if self._hamer_start_rot is None:
            self._hamer_start_rot = current_rot.copy()

        delta_rot = self._hamer_start_rot.T @ current_rot
        mapped_delta_rot = self._axes @ delta_rot @ self._axes.T
        return ee_start_rot @ mapped_delta_rot

    def _teleop_pose_action(self, measurement):
        if self._teleop_start_measurement is None:
            self._teleop_start_measurement = measurement
            self._ee_start = self.env.get_end_effector_pose_matrix().copy()
            self._filtered_target_pos = self._ee_start[:3, 3].copy()
            self._hamer_start_rot = self._orientation_matrix(measurement)

        start_pos = np.asarray(self._teleop_start_measurement["position"], dtype=np.float64)
        current_pos = np.asarray(measurement["position"], dtype=np.float64)
        relative = (current_pos - start_pos) * self._position_scale
        delta_pos = self._axes @ relative
        if self._workspace_delta_low is not None:
            delta_pos = np.maximum(delta_pos, self._workspace_delta_low)
        if self._workspace_delta_high is not None:
            delta_pos = np.minimum(delta_pos, self._workspace_delta_high)

        target_pos = self._ee_start[:3, 3] + delta_pos
        target_pos = self._filter_target_position(target_pos)
        target_rot = self._target_orientation_matrix(measurement)

        if self.config.debug_log_interval > 0 and self._step_count % self.config.debug_log_interval == 0:
            print(
                "[HaMeR]",
                f"cam_t={np.round(current_pos, 4)}",
                f"relative={np.round(relative, 4)}",
                f"delta_pos={np.round(delta_pos, 4)}",
                f"target_pos={np.round(target_pos, 4)}",
            )

        return np.concatenate([target_pos, self._quaternion_from_matrix(target_rot)], axis=0)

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
        self._step_count += 1
        teleop_action = self.action(action)
        obs, rew, done, truncated, info = self.env.step(teleop_action)
        info = dict(info)
        info["intervene_action"] = teleop_action
        if self.config.record_visuals and self._current_annotated_frame is not None:
            info["hamer_annotated_frame"] = self._current_annotated_frame.copy()
        if self._source_exhausted:
            done = True
            truncated = True
            info["teleop_exhausted"] = True
            info["teleop_exhausted_reason"] = "hamer_source_finished"
        if self.reset_trigger:
            info["manual_reset"] = True
            self.reset_trigger = False
        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._ensure_key_callback()
        self.intervened = bool(self.config.auto_enable)
        self.reset_trigger = False
        self._reset_teleop_calibration()
        self._current_measurement = None
        self._current_annotated_frame = None
        self._source_exhausted = False
        self._step_count = 0
        return obs, info

    def close(self):
        try:
            if self._camera is not None:
                self._camera.stop()
            if self._source_display is not None:
                self._source_display.destroy()
        finally:
            self.env.close()
