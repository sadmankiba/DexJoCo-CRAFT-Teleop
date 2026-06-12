from pathlib import Path
import importlib.util

import mujoco
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_HAND_MODELS_PATH = REPO_ROOT / "dexjoco/dexjoco/sim/envs/hand_models.py"
_HAND_MODELS_SPEC = importlib.util.spec_from_file_location("hand_models_test_module", _HAND_MODELS_PATH)
_HAND_MODELS = importlib.util.module_from_spec(_HAND_MODELS_SPEC)
assert _HAND_MODELS_SPEC is not None and _HAND_MODELS_SPEC.loader is not None
_HAND_MODELS_SPEC.loader.exec_module(_HAND_MODELS)

ALLEGRO_ACTUATOR_NAMES = _HAND_MODELS.ALLEGRO_ACTUATOR_NAMES
ALLEGRO_CTRL_HIGH = _HAND_MODELS.ALLEGRO_CTRL_HIGH
ALLEGRO_CTRL_LOW = _HAND_MODELS.ALLEGRO_CTRL_LOW
ALLEGRO_CTRL_RANGE = _HAND_MODELS.ALLEGRO_CTRL_RANGE
ALLEGRO_HOME = _HAND_MODELS.ALLEGRO_HOME
CRAFT_ACTUATOR_NAMES = _HAND_MODELS.CRAFT_ACTUATOR_NAMES
CRAFT_ACTUATED_JOINT_INDICES = _HAND_MODELS.CRAFT_ACTUATED_JOINT_INDICES
CRAFT_ALLEGRO_THUMB_JOINTS = _HAND_MODELS.CRAFT_ALLEGRO_THUMB_JOINTS
CRAFT_COUPLED_MEDIAL_DISTAL_SCALE = _HAND_MODELS.CRAFT_COUPLED_MEDIAL_DISTAL_SCALE
CRAFT_CTRL_HIGH = _HAND_MODELS.CRAFT_CTRL_HIGH
CRAFT_CTRL_LOW = _HAND_MODELS.CRAFT_CTRL_LOW
CRAFT_CTRL_RANGE = _HAND_MODELS.CRAFT_CTRL_RANGE
CRAFT_DIGIT_OFFSETS = _HAND_MODELS.CRAFT_DIGIT_OFFSETS
CRAFT_DIGIT_QUATS = _HAND_MODELS.CRAFT_DIGIT_QUATS
CRAFT_JOINT_NAMES = _HAND_MODELS.CRAFT_JOINT_NAMES
CRAFT_MAPPING_CTRL_HIGH = _HAND_MODELS.CRAFT_MAPPING_CTRL_HIGH
CRAFT_MAPPING_CTRL_LOW = _HAND_MODELS.CRAFT_MAPPING_CTRL_LOW
CRAFT_MAPPING_CTRL_RANGE = _HAND_MODELS.CRAFT_MAPPING_CTRL_RANGE
CRAFT_THUMB_PROXIMAL_HIGH_SCALE = _HAND_MODELS.CRAFT_THUMB_PROXIMAL_HIGH_SCALE
CRAFT_VALUE_MAX = _HAND_MODELS.CRAFT_VALUE_MAX
SingleArmHand = _HAND_MODELS.SingleArmHand
allegro_to_craft = _HAND_MODELS.allegro_to_craft
compose_craft_hand_model = _HAND_MODELS.compose_craft_hand_model
craft_joint_positions = _HAND_MODELS.craft_joint_positions
craft_physical_targets = _HAND_MODELS.craft_physical_targets
craft_to_allegro = _HAND_MODELS.craft_to_allegro
hand_home = _HAND_MODELS.hand_home
ALLEGRO_XML = (
    REPO_ROOT / "dexjoco/dexjoco/sim/envs/xmls/panda_allegro_copy.xml"
)
CRAFT_XML = REPO_ROOT.parent / "CRAFT-hand-MJCF/craft_hand_robosuite.xml"
ARENA_XML = REPO_ROOT / "dexjoco/dexjoco/sim/envs/xmls/arena_arm_hand_plant.xml"


def _from_percent(low: np.ndarray, high: np.ndarray, percent: np.ndarray) -> np.ndarray:
    return low + percent * (high - low)


def _percent(values: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return (values - low) / (high - low)


@pytest.mark.parametrize(
    ("source", "expected"),
    (
        (ALLEGRO_CTRL_LOW, CRAFT_MAPPING_CTRL_LOW),
        (ALLEGRO_CTRL_HIGH, CRAFT_MAPPING_CTRL_HIGH),
        (
            0.5 * (ALLEGRO_CTRL_LOW + ALLEGRO_CTRL_HIGH),
            0.5 * (CRAFT_MAPPING_CTRL_LOW + CRAFT_MAPPING_CTRL_HIGH),
        ),
    ),
)
def test_allegro_to_craft_maps_equivalent_range_percentages(source, expected):
    np.testing.assert_allclose(allegro_to_craft(source), expected, atol=1e-12)


@pytest.mark.parametrize(
    ("source", "expected"),
    (
        (CRAFT_CTRL_LOW, ALLEGRO_CTRL_LOW),
        (CRAFT_CTRL_HIGH, ALLEGRO_CTRL_HIGH),
        (
            0.5 * (CRAFT_MAPPING_CTRL_LOW + CRAFT_MAPPING_CTRL_HIGH),
            0.5 * (ALLEGRO_CTRL_LOW + ALLEGRO_CTRL_HIGH),
        ),
    ),
)
def test_craft_to_allegro_maps_equivalent_range_percentages(source, expected):
    np.testing.assert_allclose(craft_to_allegro(source), expected, atol=1e-12)


def test_craft_mapping_limits_non_thumb_sideways_ranges_to_one_tenth():
    sideways = np.asarray((0, 3, 6, 9))
    unchanged = np.asarray(
        tuple(
            index
            for index in range(15)
            if index not in (*sideways, 2, 5, 8, 11, 12, 13, 14)
        )
    )

    np.testing.assert_allclose(
        CRAFT_MAPPING_CTRL_RANGE[sideways], CRAFT_CTRL_RANGE[sideways] * 0.1
    )
    np.testing.assert_allclose(
        CRAFT_MAPPING_CTRL_RANGE[unchanged], CRAFT_CTRL_RANGE[unchanged]
    )


def test_craft_mapping_limits_non_thumb_coupled_medial_distal_ranges_to_75_percent():
    coupled = np.asarray((2, 5, 8, 11))
    expected = CRAFT_CTRL_RANGE[coupled].copy()
    expected[:, 1] = expected[:, 0] + CRAFT_COUPLED_MEDIAL_DISTAL_SCALE * np.diff(
        expected, axis=1
    ).ravel()

    np.testing.assert_allclose(CRAFT_MAPPING_CTRL_RANGE[coupled], expected)
    np.testing.assert_allclose(CRAFT_MAPPING_CTRL_RANGE[14], CRAFT_CTRL_RANGE[14])


def test_craft_mapping_keeps_configured_thumb_ranges():
    expected = CRAFT_CTRL_RANGE[12:15].copy()
    expected[0, 0] = ALLEGRO_CTRL_LOW[12]
    expected[1, 1] = ALLEGRO_CTRL_HIGH[13] * CRAFT_THUMB_PROXIMAL_HIGH_SCALE

    np.testing.assert_allclose(CRAFT_MAPPING_CTRL_RANGE[12:15], expected)


def test_allegro_to_craft_uses_medial_for_coupled_joint_and_duplicates_ring():
    allegro_percent = np.zeros(16, dtype=np.float64)
    allegro_percent[8:12] = (0.2, 0.4, 0.25, 0.75)
    craft = allegro_to_craft(
        _from_percent(ALLEGRO_CTRL_LOW, ALLEGRO_CTRL_HIGH, allegro_percent)
    )
    craft_percent = _percent(craft, CRAFT_MAPPING_CTRL_LOW, CRAFT_MAPPING_CTRL_HIGH)

    np.testing.assert_allclose(craft_percent[6:9], (0.2, 0.4, 0.25))
    np.testing.assert_allclose(craft_percent[9:12], craft_percent[6:9])


def test_craft_to_allegro_averages_ring_pinky_and_duplicates_coupled():
    craft_percent = np.zeros(15, dtype=np.float64)
    craft_percent[6:9] = (0.2, 0.4, 0.6)
    craft_percent[9:12] = (0.8, 0.6, 0.2)
    allegro = craft_to_allegro(
        _from_percent(CRAFT_MAPPING_CTRL_LOW, CRAFT_MAPPING_CTRL_HIGH, craft_percent)
    )
    allegro_percent = _percent(allegro, ALLEGRO_CTRL_LOW, ALLEGRO_CTRL_HIGH)

    np.testing.assert_allclose(allegro_percent[8:12], (0.5, 0.5, 0.4, 0.4))


def test_thumb_controls_keep_base_and_proximal_order():
    allegro_percent = np.zeros(16, dtype=np.float64)
    allegro_percent[12:14] = (0.25, 0.75)
    craft = allegro_to_craft(
        _from_percent(ALLEGRO_CTRL_LOW, ALLEGRO_CTRL_HIGH, allegro_percent)
    )
    craft_percent = _percent(
        craft, CRAFT_MAPPING_CTRL_LOW, CRAFT_MAPPING_CTRL_HIGH
    )

    np.testing.assert_allclose(craft_percent[12:14], allegro_percent[12:14])


def test_craft_home_uses_allegro_compatible_thumb_home():
    craft_home = hand_home("craft")
    craft_actuated_home = craft_home[CRAFT_ACTUATED_JOINT_INDICES]
    policy_home = craft_to_allegro(craft_actuated_home)

    np.testing.assert_allclose(policy_home[12:14], ALLEGRO_HOME[12:14], atol=1e-12)
    for digit in range(5):
        joint_start = 4 * digit
        assert craft_home[joint_start + 3] == craft_home[joint_start + 2]


def test_craft_joint_positions_rejects_wrong_shape():
    with pytest.raises(ValueError):
        craft_joint_positions(np.zeros(16))


def test_composed_craft_thumb_uses_configured_axes_and_pivot():
    craft_model = compose_craft_hand_model(ARENA_XML)

    thumb_body = craft_model.body("craft_thumbmcp")
    np.testing.assert_allclose(
        craft_model.body_quat[thumb_body.id], CRAFT_DIGIT_QUATS["thumbmcp"]
    )
    for short_name, properties in CRAFT_ALLEGRO_THUMB_JOINTS.items():
        joint = craft_model.joint(f"craft_{short_name}")
        np.testing.assert_allclose(craft_model.jnt_axis[joint.id], properties["axis"])
        if "pos" in properties:
            np.testing.assert_allclose(craft_model.jnt_pos[joint.id], properties["pos"])


def test_thumb_mcp_positive_motion_moves_toward_palm_center_not_finger_roots():
    craft_model = compose_craft_hand_model(ARENA_XML)
    data = mujoco.MjData(craft_model)
    craft_home = hand_home("craft")
    for index, qpos_id in enumerate(CRAFT_ACTUATED_JOINT_INDICES):
        joint = craft_model.joint(CRAFT_JOINT_NAMES[index])
        data.qpos[joint.qposadr[0]] = craft_home[qpos_id]
    mujoco.mj_forward(craft_model, data)

    thumb_tip_joint = craft_model.joint("craft_thumb_4")
    thumb_tip_home = data.xanchor[thumb_tip_joint.id].copy()
    palm_center = data.site_xpos[craft_model.site("attachment_site").id].copy()
    finger_root_center = np.mean(
        [
            data.xanchor[craft_model.joint(f"craft_{name}_1").id]
            for name in ("index", "middle", "ring", "pinky")
        ],
        axis=0,
    )

    mcp_joint = craft_model.joint("craft_thumb_mcp")
    data.qpos[mcp_joint.qposadr[0]] += 0.15
    mujoco.mj_forward(craft_model, data)
    motion = data.xanchor[thumb_tip_joint.id] - thumb_tip_home
    motion /= np.linalg.norm(motion)
    toward_palm = palm_center - thumb_tip_home
    toward_palm /= np.linalg.norm(toward_palm)
    toward_fingers = finger_root_center - thumb_tip_home
    toward_fingers /= np.linalg.norm(toward_fingers)

    assert np.dot(motion, toward_palm) > 0.35
    assert np.dot(motion, toward_fingers) < 0.0


def test_composed_craft_uses_configured_digit_offsets():
    craft_model = compose_craft_hand_model(ARENA_XML)

    for short_name, offset in CRAFT_DIGIT_OFFSETS.items():
        body = craft_model.body(f"craft_{short_name}")
        np.testing.assert_allclose(craft_model.body_pos[body.id], offset)


def test_conversions_clip_values_outside_source_ranges():
    np.testing.assert_allclose(
        allegro_to_craft(ALLEGRO_CTRL_LOW - 1), CRAFT_MAPPING_CTRL_LOW
    )
    np.testing.assert_allclose(craft_to_allegro(CRAFT_CTRL_HIGH + 1), ALLEGRO_CTRL_HIGH)


def test_craft_to_allegro_clips_sideways_values_to_mapping_limits():
    craft = 0.5 * (CRAFT_MAPPING_CTRL_LOW + CRAFT_MAPPING_CTRL_HIGH)
    craft[[0, 6]] = CRAFT_CTRL_LOW[[0, 6]]
    craft[[3, 9]] = CRAFT_CTRL_HIGH[[3, 9]]
    allegro = craft_to_allegro(craft)
    allegro_percent = _percent(allegro, ALLEGRO_CTRL_LOW, ALLEGRO_CTRL_HIGH)

    np.testing.assert_allclose(allegro_percent[[0]], 0.0)
    np.testing.assert_allclose(allegro_percent[[4]], 1.0)
    # CRAFT ring and pinky are averaged for the single Allegro ring control.
    np.testing.assert_allclose(allegro_percent[[8]], 0.5)


@pytest.mark.parametrize(
    ("function", "values"),
    ((allegro_to_craft, np.zeros(15)), (craft_to_allegro, np.zeros(16))),
)
def test_conversions_reject_wrong_shapes(function, values):
    with pytest.raises(ValueError):
        function(values)


@pytest.mark.parametrize(
    ("xml_path", "names", "expected"),
    (
        (ALLEGRO_XML, ALLEGRO_ACTUATOR_NAMES, ALLEGRO_CTRL_RANGE),
        (
            CRAFT_XML,
            tuple(name.removeprefix("craft_") for name in CRAFT_ACTUATOR_NAMES),
            CRAFT_CTRL_RANGE,
        ),
    ),
)
def test_hardcoded_control_ranges_match_source_xml(xml_path, names, expected):
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    actuator_ids = [model.actuator(name).id for name in names]
    np.testing.assert_allclose(model.actuator_ctrlrange[actuator_ids], expected)


def test_single_arm_hand_exposes_craft_through_allegro_policy_interface():
    model = compose_craft_hand_model(ARENA_XML)
    data = mujoco.MjData(model)
    hand = SingleArmHand(model, "craft")

    hand.reset(data)
    expected_state = craft_to_allegro(allegro_to_craft(ALLEGRO_HOME))
    np.testing.assert_allclose(hand.policy_state(data), expected_state, atol=1e-6)

    hand.apply(data, ALLEGRO_CTRL_HIGH)
    np.testing.assert_allclose(data.ctrl[hand.ctrl_ids], CRAFT_MAPPING_CTRL_HIGH)


def test_single_arm_hand_supports_direct_craft_targets():
    model = compose_craft_hand_model(ARENA_XML)
    data = mujoco.MjData(model)
    hand = SingleArmHand(model, "craft")

    direct_targets = np.full(15, CRAFT_VALUE_MAX + 0.25)
    hand.apply_direct(data, direct_targets)
    np.testing.assert_allclose(data.ctrl[hand.ctrl_ids], CRAFT_CTRL_HIGH)

    hand.set_pose_direct(data, CRAFT_CTRL_LOW - 0.5)
    np.testing.assert_allclose(data.ctrl[hand.ctrl_ids], CRAFT_CTRL_LOW)
    np.testing.assert_allclose(data.qpos[hand.qpos_ids], craft_joint_positions(CRAFT_CTRL_LOW))


def test_craft_physical_targets_rejects_wrong_shape():
    with pytest.raises(ValueError):
        craft_physical_targets(np.zeros(16))
