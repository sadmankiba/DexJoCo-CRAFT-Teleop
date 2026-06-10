from pathlib import Path

import mujoco
import numpy as np
import pytest

from dexjoco.sim.envs.hand_models import (
    ALLEGRO_ACTUATOR_NAMES,
    ALLEGRO_CTRL_HIGH,
    ALLEGRO_CTRL_LOW,
    ALLEGRO_CTRL_RANGE,
    CRAFT_ACTUATOR_NAMES,
    CRAFT_CTRL_HIGH,
    CRAFT_CTRL_LOW,
    CRAFT_CTRL_RANGE,
    allegro_to_craft,
    craft_to_allegro,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
ALLEGRO_XML = (
    REPO_ROOT / "dexjoco/dexjoco/sim/envs/xmls/panda_allegro_copy.xml"
)
CRAFT_XML = REPO_ROOT.parent / "CRAFT-hand-MJCF/craft_hand_robosuite.xml"


def _from_percent(low: np.ndarray, high: np.ndarray, percent: np.ndarray) -> np.ndarray:
    return low + percent * (high - low)


def _percent(values: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return (values - low) / (high - low)


@pytest.mark.parametrize(
    ("source", "expected"),
    (
        (ALLEGRO_CTRL_LOW, CRAFT_CTRL_LOW),
        (ALLEGRO_CTRL_HIGH, CRAFT_CTRL_HIGH),
        (
            0.5 * (ALLEGRO_CTRL_LOW + ALLEGRO_CTRL_HIGH),
            0.5 * (CRAFT_CTRL_LOW + CRAFT_CTRL_HIGH),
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
            0.5 * (CRAFT_CTRL_LOW + CRAFT_CTRL_HIGH),
            0.5 * (ALLEGRO_CTRL_LOW + ALLEGRO_CTRL_HIGH),
        ),
    ),
)
def test_craft_to_allegro_maps_equivalent_range_percentages(source, expected):
    np.testing.assert_allclose(craft_to_allegro(source), expected, atol=1e-12)


def test_allegro_to_craft_uses_normalized_coupling_and_duplicates_ring():
    allegro_percent = np.zeros(16, dtype=np.float64)
    allegro_percent[8:12] = (0.2, 0.4, 0.25, 0.75)
    craft = allegro_to_craft(
        _from_percent(ALLEGRO_CTRL_LOW, ALLEGRO_CTRL_HIGH, allegro_percent)
    )
    craft_percent = _percent(craft, CRAFT_CTRL_LOW, CRAFT_CTRL_HIGH)

    np.testing.assert_allclose(craft_percent[6:9], (0.2, 0.4, 0.5))
    np.testing.assert_allclose(craft_percent[9:12], craft_percent[6:9])


def test_craft_to_allegro_averages_ring_pinky_and_duplicates_coupled():
    craft_percent = np.zeros(15, dtype=np.float64)
    craft_percent[6:9] = (0.2, 0.4, 0.6)
    craft_percent[9:12] = (0.8, 0.6, 0.2)
    allegro = craft_to_allegro(
        _from_percent(CRAFT_CTRL_LOW, CRAFT_CTRL_HIGH, craft_percent)
    )
    allegro_percent = _percent(allegro, ALLEGRO_CTRL_LOW, ALLEGRO_CTRL_HIGH)

    np.testing.assert_allclose(allegro_percent[8:12], (0.5, 0.5, 0.4, 0.4))


def test_conversions_clip_values_outside_source_ranges():
    np.testing.assert_allclose(allegro_to_craft(ALLEGRO_CTRL_LOW - 1), CRAFT_CTRL_LOW)
    np.testing.assert_allclose(craft_to_allegro(CRAFT_CTRL_HIGH + 1), ALLEGRO_CTRL_HIGH)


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
