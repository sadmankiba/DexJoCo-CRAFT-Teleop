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


def test_openpi_wrapper_starts_water_plant_with_craft():
    env = _wrapper("water_plant", "craft")
    try:
        env.start()
        assert env.env.unwrapped.hand == "craft"
    finally:
        env.close()


def test_openpi_wrapper_keeps_water_plant_allegro_default():
    env = _wrapper("water_plant", "allegro")
    try:
        env.start()
        assert env.env.unwrapped.hand == "allegro"
    finally:
        env.close()


def test_evaluation_rejects_craft_for_other_tasks(tmp_path: Path):
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "env_name": "click_mouse",
                "camera_mapping": {"base": "front"},
                "robot_type": "single_arm",
                "prompt": "test",
            }
        )
    )

    with pytest.raises(ValueError, match="supported only for water_plant"):
        eval_dexjoco_openpi.main(config=config, hand="craft", episodes=0)
