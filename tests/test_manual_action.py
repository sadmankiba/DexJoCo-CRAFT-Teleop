import numpy as np
import pytest

from dexjoco.sim.envs.hand_models import ALLEGRO_CTRL_HIGH, ALLEGRO_CTRL_LOW
from scripts.manual_action import (
    SCRIPTED_POSE_NAMES,
    scripted_pose_actions,
    scripted_pose_target,
)


@pytest.mark.parametrize("pose_name", SCRIPTED_POSE_NAMES)
def test_scripted_pose_targets_stay_in_allegro_control_ranges(pose_name):
    target = scripted_pose_target(pose_name)

    assert target.shape == (16,)
    assert np.all(target >= ALLEGRO_CTRL_LOW)
    assert np.all(target <= ALLEGRO_CTRL_HIGH)


def test_curl_pose_fully_flexes_all_digits():
    target = scripted_pose_target("curl")

    for digit_start in (0, 4, 8, 12):
        np.testing.assert_allclose(
            target[digit_start + 1 : digit_start + 4],
            ALLEGRO_CTRL_HIGH[digit_start + 1 : digit_start + 4],
        )


def test_victory_pose_keeps_index_middle_open_and_curls_ring():
    target = scripted_pose_target("victory")
    percent = (target - ALLEGRO_CTRL_LOW) / (ALLEGRO_CTRL_HIGH - ALLEGRO_CTRL_LOW)

    assert np.all(percent[1:4] < 0.15)
    assert np.all(percent[5:8] < 0.15)
    np.testing.assert_allclose(percent[9:12], 1.0)


def test_scripted_pose_actions_interpolate_hand_and_keep_arm_fixed():
    initial = np.arange(23, dtype=np.float64) / 100
    target = scripted_pose_target("beautiful")
    actions = list(
        scripted_pose_actions(
            initial,
            pose_name="beautiful",
            transition_steps=4,
            hold_steps=2,
        )
    )

    assert len(actions) == 6
    for action in actions:
        np.testing.assert_allclose(action[:7], initial[:7])
    np.testing.assert_allclose(actions[0][7:23], 0.75 * initial[7:23] + 0.25 * target)
    np.testing.assert_allclose(actions[-1][7:23], target)
    np.testing.assert_allclose(actions[-2], actions[-1])


def test_unknown_scripted_pose_is_rejected():
    with pytest.raises(ValueError, match="Unknown scripted pose"):
        scripted_pose_target("not-a-pose")
