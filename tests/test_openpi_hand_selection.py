from pathlib import Path

import pytest
import yaml

from dexjoco_openpi_client import eval_dexjoco_openpi
from dexjoco_openpi_client.dexjoco_openpi_env import DexJoCoOpenPIEnv


def _wrapper(env_name: str, hand: str) -> DexJoCoOpenPIEnv:
    return DexJoCoOpenPIEnv(
        env_name=env_name,
        camera_mapping={"base": "front"},
        seed=0,
        rand_full=False,
        randomize_dynamics=False,
        dual_arm=False,
        prompt="test",
        render_mode="rgb_array",
        hand=hand,
    )


@pytest.mark.parametrize(
    "env_name",
    (
        "water_plant",
        "fold_glasses",
        "click_mouse",
        "hammer_nail",
        "pinch_tongs",
        "pick_bucket",
    ),
)
def test_openpi_wrapper_starts_single_arm_task_with_craft(env_name):
    env = _wrapper(env_name, "craft")
    try:
        env.start()
        assert env.env.unwrapped.hand == "craft"
        env.reset()
        env.stay()
    finally:
        env.close()


def test_openpi_wrapper_keeps_water_plant_allegro_default():
    env = _wrapper("water_plant", "allegro")
    try:
        env.start()
        assert env.env.unwrapped.hand == "allegro"
    finally:
        env.close()


def test_evaluation_rejects_craft_for_dual_arm_tasks(tmp_path: Path):
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "env_name": "bimanual_hanoi",
                "camera_mapping": {"base": "front"},
                "robot_type": "dual_arm",
                "prompt": "test",
            }
        )
    )

    with pytest.raises(ValueError, match="single-arm tasks"):
        eval_dexjoco_openpi.main(config=config, hand="craft", episodes=0)
