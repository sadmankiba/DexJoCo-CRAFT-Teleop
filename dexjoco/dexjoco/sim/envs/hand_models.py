"""Hand model composition and Allegro-compatible CRAFT control mapping."""

from pathlib import Path
from typing import Literal

import mujoco
import numpy as np

HandType = Literal["allegro", "craft"]

ALLEGRO_JOINT_NAMES = (
    "ffj0",
    "ffj1",
    "ffj2",
    "ffj3",
    "mfj0",
    "mfj1",
    "mfj2",
    "mfj3",
    "rfj0",
    "rfj1",
    "rfj2",
    "rfj3",
    "thj0",
    "thj1",
    "thj2",
    "thj3",
)
ALLEGRO_ACTUATOR_NAMES = (
    "ffa0",
    "ffa1",
    "ffa2",
    "ffa3",
    "mfa0",
    "mfa1",
    "mfa2",
    "mfa3",
    "rfa0",
    "rfa1",
    "rfa2",
    "rfa3",
    "tha0",
    "tha1",
    "tha2",
    "tha3",
)
ALLEGRO_HOME = np.asarray(
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.263, 0, 0, 0),
    dtype=np.float64,
)

CRAFT_PREFIX = "craft_"
CRAFT_ACTUATOR_NAMES = tuple(
    CRAFT_PREFIX + name
    for name in (
        "index_1",
        "index_2",
        "index_3",
        "middle_1",
        "middle_2",
        "middle_3",
        "ring_1",
        "ring_2",
        "ring_3",
        "pinky_1",
        "pinky_2",
        "pinky_3",
        "thumb_mcp",
        "thumb_2",
        "thumb_3",
    )
)
CRAFT_JOINT_NAMES = tuple(
    CRAFT_PREFIX + name
    for name in (
        "index_1",
        "index_2",
        "index_3",
        "index_4",
        "middle_1",
        "middle_2",
        "middle_3",
        "middle_4",
        "ring_1",
        "ring_2",
        "ring_3",
        "ring_4",
        "pinky_1",
        "pinky_2",
        "pinky_3",
        "pinky_4",
        "thumb_mcp",
        "thumb_2",
        "thumb_3",
        "thumb_4",
    )
)

_CRAFT_REPO = Path(__file__).resolve().parents[5] / "CRAFT-hand-MJCF"
_CRAFT_XML = _CRAFT_REPO / "craft_hand_robosuite.xml"


def allegro_to_craft(allegro: np.ndarray) -> np.ndarray:
    """Map 16 Allegro joint targets to CRAFT's 15 actuator targets."""
    allegro = np.asarray(allegro, dtype=np.float64)
    if allegro.shape != (16,):
        raise ValueError(f"Expected 16 Allegro targets, got shape {allegro.shape}.")

    def digit(values: np.ndarray) -> tuple[float, float, float]:
        return float(values[0]), float(values[1]), float(np.mean(values[2:4]))

    index = digit(allegro[0:4])
    middle = digit(allegro[4:8])
    ring = digit(allegro[8:12])
    thumb = digit(allegro[12:16])
    return np.asarray((*index, *middle, *ring, *ring, *thumb), dtype=np.float64)


def craft_to_allegro(craft: np.ndarray) -> np.ndarray:
    """Expose CRAFT state through DexJoCo's existing 16-value hand interface."""
    craft = np.asarray(craft, dtype=np.float64)
    if craft.shape != (15,):
        raise ValueError(f"Expected 15 CRAFT targets, got shape {craft.shape}.")

    def digit(values: np.ndarray) -> tuple[float, float, float, float]:
        return float(values[0]), float(values[1]), float(values[2]), float(values[2])

    ring = 0.5 * (craft[6:9] + craft[9:12])
    return np.asarray(
        (
            *digit(craft[0:3]),
            *digit(craft[3:6]),
            *digit(ring),
            *digit(craft[12:15]),
        ),
        dtype=np.float64,
    )


def compose_water_plant_craft_model(arena_xml: Path) -> mujoco.MjModel:
    """Replace the included Allegro subtree with external CRAFT MJCF."""
    if not _CRAFT_XML.is_file():
        raise FileNotFoundError(
            f"CRAFT model not found at {_CRAFT_XML}. Keep CRAFT-hand-MJCF next to dexjoco."
        )

    scene = mujoco.MjSpec.from_file(str(arena_xml))
    for name in ALLEGRO_ACTUATOR_NAMES:
        scene.delete(scene.actuator(name))
    for sensor in list(scene.sensors):
        if sensor.name.startswith("allegro_right/"):
            scene.delete(sensor)
    for exclude in list(scene.excludes):
        if exclude.bodyname1.startswith("allegro_"):
            scene.delete(exclude)
    scene.delete(scene.body("allegro_attachment"))

    craft = mujoco.MjSpec.from_file(str(_CRAFT_XML))
    scene.attach(craft, site="attachment_site", prefix=CRAFT_PREFIX)
    return scene.compile()


def hand_actuator_names(hand: HandType) -> tuple[str, ...]:
    return ALLEGRO_ACTUATOR_NAMES if hand == "allegro" else CRAFT_ACTUATOR_NAMES


def hand_joint_names(hand: HandType) -> tuple[str, ...]:
    return ALLEGRO_JOINT_NAMES if hand == "allegro" else CRAFT_JOINT_NAMES


def hand_home(hand: HandType) -> np.ndarray:
    return ALLEGRO_HOME.copy() if hand == "allegro" else np.zeros(20, dtype=np.float64)


def hand_targets(hand: HandType, allegro_targets: np.ndarray) -> np.ndarray:
    return allegro_targets if hand == "allegro" else allegro_to_craft(allegro_targets)


def allegro_compatible_state(hand: HandType, hand_state: np.ndarray) -> np.ndarray:
    return hand_state if hand == "allegro" else craft_to_allegro(hand_state)
