"""Run manually generated actions in a single-arm DexJoCo environment."""

import argparse
import os
from collections.abc import Iterator
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio
import numpy as np
from scipy.spatial.transform import Rotation

from dexjoco.tasks.mappings import CONFIG_MAPPING
from dexjoco.tasks.sim_teleop import BimanualTeleopConfig


ARM_TRANSLATION_NAMES = ("arm_x", "arm_y", "arm_z")
ARM_ROTATION_NAMES = ("arm_roll", "arm_pitch", "arm_yaw")


def _parse_args() -> argparse.Namespace:
    single_arm_envs = sorted(
        name
        for name, config_cls in CONFIG_MAPPING.items()
        if not isinstance(config_cls().teleop, BimanualTeleopConfig)
    )

    parser = argparse.ArgumentParser(
        description=(
            "Apply random actions or sequential control sweeps through the "
            "single-arm DexJoCo policy action interface."
        )
    )
    parser.add_argument("--env", choices=single_arm_envs, default="water_plant")
    parser.add_argument(
        "--hand",
        choices=("allegro", "craft"),
        default="allegro",
        help="Hand model. CRAFT is currently supported by water_plant only.",
    )
    parser.add_argument("--mode", choices=("random", "sweep"), default="sweep")
    parser.add_argument(
        "--video-path",
        type=Path,
        default=None,
        help="Output MP4 path. Defaults to outputs/manual_<env>_<hand>_<mode>.mp4.",
    )
    parser.add_argument(
        "--camera",
        default="front",
        help="Observation camera to record. Falls back to the first available camera.",
    )
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--steps",
        type=int,
        default=300,
        help="Number of actions in random mode.",
    )
    parser.add_argument(
        "--steps-per-segment",
        type=int,
        default=10,
        help="Sweep interpolation steps for each initial/min/max segment.",
    )
    parser.add_argument(
        "--position-range",
        type=float,
        default=0.08,
        help="Maximum Cartesian offset in meters from the reset pose.",
    )
    parser.add_argument(
        "--rotation-range",
        type=float,
        default=0.35,
        help="Maximum per-axis rotation offset in radians from the reset pose.",
    )
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--randomize-dynamics", action="store_true")
    return parser.parse_args()


def _wxyz_to_rotation(quat: np.ndarray) -> Rotation:
    return Rotation.from_quat(np.roll(quat, -1))


def _rotation_to_wxyz(rotation: Rotation) -> np.ndarray:
    return np.roll(rotation.as_quat(), 1)


def _action_with_rotation_delta(
    initial_action: np.ndarray, rotation_delta: np.ndarray
) -> np.ndarray:
    action = initial_action.copy()
    initial_rotation = _wxyz_to_rotation(initial_action[3:7])
    target_rotation = Rotation.from_rotvec(rotation_delta) * initial_rotation
    action[3:7] = _rotation_to_wxyz(target_rotation)
    return action


def _hand_control_spec(env) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return hand-interface names and physical control limits."""
    raw_env = env.unwrapped
    if hasattr(raw_env, "manual_hand_control_spec"):
        return raw_env.manual_hand_control_spec()

    names = []
    ranges = []
    for actuator_id in raw_env._allegro_ctrl_ids:
        joint_id = int(raw_env.model.actuator_trnid[actuator_id, 0])
        names.append(raw_env.model.joint(joint_id).name)
        ranges.append(raw_env.model.jnt_range[joint_id].copy())
    ranges_array = np.asarray(ranges, dtype=np.float64)
    return names, ranges_array[:, 0], ranges_array[:, 1]


def random_actions(
    initial_action: np.ndarray,
    hand_low: np.ndarray,
    hand_high: np.ndarray,
    steps: int,
    position_range: float,
    rotation_range: float,
    rng: np.random.Generator,
) -> Iterator[np.ndarray]:
    """Yield independently sampled arm target and hand-interface actions."""
    position_low = initial_action[:3] - position_range
    position_high = initial_action[:3] + position_range

    for _ in range(steps):
        rotation_delta = rng.uniform(-rotation_range, rotation_range, size=3)
        action = _action_with_rotation_delta(initial_action, rotation_delta)
        action[:3] = rng.uniform(position_low, position_high)
        action[7:23] = rng.uniform(hand_low, hand_high)
        yield action


def _sweep_values(initial: float, low: float, high: float, steps: int) -> np.ndarray:
    return np.concatenate(
        (
            np.linspace(initial, low, steps + 1)[1:],
            np.linspace(low, high, steps + 1)[1:],
            np.linspace(high, initial, steps + 1)[1:],
        )
    )


def joint_sweep_actions(
    initial_action: np.ndarray,
    hand_names: list[str],
    hand_low: np.ndarray,
    hand_high: np.ndarray,
    steps_per_segment: int,
    position_range: float,
    rotation_range: float,
) -> Iterator[np.ndarray]:
    """Yield sweeps of Cartesian arm controls followed by every hand joint."""
    for axis, name in enumerate(ARM_TRANSLATION_NAMES):
        initial = float(initial_action[axis])
        low = initial - position_range
        high = initial + position_range
        print(f"Sweeping {name}: range=[{low:.4f}, {high:.4f}], initial={initial:.4f}")
        for value in _sweep_values(initial, low, high, steps_per_segment):
            action = initial_action.copy()
            action[axis] = value
            yield action

    for axis, name in enumerate(ARM_ROTATION_NAMES):
        low = -rotation_range
        high = rotation_range
        print(f"Sweeping {name}: range=[{low:.4f}, {high:.4f}], initial=0.0000")
        for value in _sweep_values(0.0, low, high, steps_per_segment):
            delta = np.zeros(3, dtype=np.float64)
            delta[axis] = value
            yield _action_with_rotation_delta(initial_action, delta)

    for hand_index, name in enumerate(hand_names):
        action_index = 7 + hand_index
        initial = float(initial_action[action_index])
        low = float(hand_low[hand_index])
        high = float(hand_high[hand_index])
        print(f"Sweeping {name}: range=[{low:.4f}, {high:.4f}], initial={initial:.4f}")
        for value in _sweep_values(initial, low, high, steps_per_segment):
            action = initial_action.copy()
            action[action_index] = value
            yield action


def _choose_camera(obs: dict, requested_camera: str) -> str:
    image_keys = [
        key
        for key, value in obs.items()
        if isinstance(value, np.ndarray) and value.ndim == 3
    ]
    if not image_keys:
        raise RuntimeError("The environment did not produce any camera observations.")
    if requested_camera in image_keys:
        return requested_camera
    camera = image_keys[0]
    print(
        f"Camera {requested_camera!r} is unavailable; recording {camera!r}. "
        f"Available cameras: {image_keys}"
    )
    return camera


def main() -> None:
    args = _parse_args()
    if args.hand == "craft" and args.env != "water_plant":
        raise ValueError("--hand craft is currently supported only with --env water_plant.")
    if args.steps <= 0 or args.steps_per_segment <= 0:
        raise ValueError("--steps and --steps-per-segment must be positive.")
    if args.position_range <= 0 or args.rotation_range <= 0:
        raise ValueError("--position-range and --rotation-range must be positive.")

    video_path = args.video_path or Path(
        f"outputs/manual_{args.env}_{args.hand}_{args.mode}.mp4"
    )
    video_path.parent.mkdir(parents=True, exist_ok=True)

    config = CONFIG_MAPPING[args.env]()
    environment_kwargs = dict(
        policy_mode=True,
        render_mode="rgb_array",
        randomize=args.randomize,
        seed=args.seed,
        randomize_dynamics=args.randomize_dynamics,
    )
    if args.env == "water_plant":
        environment_kwargs["hand"] = args.hand
    env = config.get_environment(**environment_kwargs)

    writer = None
    try:
        obs, _ = env.reset(seed=args.seed)
        camera = _choose_camera(obs, args.camera)
        initial_action = np.asarray(obs["state"][:23], dtype=np.float64).copy()
        hand_names, hand_low, hand_high = _hand_control_spec(env)

        print(f"Environment: {args.env}")
        print(f"Hand: {args.hand}")
        print(f"Mode: {args.mode}")
        print(
            "Action layout: target xyz (3), target quaternion wxyz (4), "
            "Allegro-compatible hand controls (16)"
        )
        print(
            "Panda arm controls are end-effector pose targets; direct Panda joint "
            "position control is not exposed by the task action interface."
        )
        print(f"Recording camera {camera!r} to {video_path}")

        rng = np.random.default_rng(args.seed)
        if args.mode == "random":
            actions = random_actions(
                initial_action=initial_action,
                hand_low=hand_low,
                hand_high=hand_high,
                steps=args.steps,
                position_range=args.position_range,
                rotation_range=args.rotation_range,
                rng=rng,
            )
        else:
            actions = joint_sweep_actions(
                initial_action=initial_action,
                hand_names=hand_names,
                hand_low=hand_low,
                hand_high=hand_high,
                steps_per_segment=args.steps_per_segment,
                position_range=args.position_range,
                rotation_range=args.rotation_range,
            )

        writer = imageio.get_writer(video_path, fps=args.fps)
        writer.append_data(obs[camera])
        frame_count = 1
        for action in actions:
            obs, _, terminated, truncated, _ = env.step(action)
            writer.append_data(obs[camera])
            frame_count += 1
            if terminated or truncated:
                print(
                    "Environment reported termination; continuing the manual "
                    "control sequence without resetting."
                )

        print(f"Saved {frame_count} frames to {video_path}")
    finally:
        if writer is not None:
            writer.close()
        env.close()


if __name__ == "__main__":
    main()
