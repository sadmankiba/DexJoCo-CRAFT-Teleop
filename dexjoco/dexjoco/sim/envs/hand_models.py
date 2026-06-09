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

# Solved from corresponding neutral-pose finger-link mesh centers. This places
# CRAFT's finger length and spread axes in the same attachment-site frame as
# the original Allegro hand.
CRAFT_MOUNT_POS = np.asarray((-0.01324133, -0.01188763, -0.05111532))
CRAFT_MOUNT_QUAT = np.asarray(
    (0.50200836, -0.49846561, -0.49800248, 0.50151089)
)
CRAFT_DIGIT_OFFSETS = {
    "index1": (-0.028115, 0.0, -0.002555),
    "middle1": (-0.000132, 0.0, 0.005007),
    "ring1": (0.028247, 0.0, -0.002452),
    "pinky1": (0.056425, 0.0, -0.009911),
    "thumbmcp": (-0.033758, 0.014369, -0.027598),
}
CRAFT_DIGIT_QUATS = {
    "thumbmcp": (0.851774, -0.300750, 0.428040, 0.028494),
}
CRAFT_MOVING_BODY_NAMES = tuple(
    f"{digit}{link}"
    for digit in ("index", "middle", "ring", "pinky")
    for link in (1, 2, 3, 4)
) + ("thumbmcp", "thumb2", "thumb3", "thumb4")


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
    thumb_values = allegro[12:16].copy()
    thumb_values[0] -= ALLEGRO_HOME[12]
    thumb = digit(thumb_values)
    return np.asarray((*index, *middle, *ring, *ring, *thumb), dtype=np.float64)


def craft_to_allegro(craft: np.ndarray) -> np.ndarray:
    """Expose CRAFT state through DexJoCo's existing 16-value hand interface."""
    craft = np.asarray(craft, dtype=np.float64)
    if craft.shape != (15,):
        raise ValueError(f"Expected 15 CRAFT targets, got shape {craft.shape}.")

    def digit(values: np.ndarray) -> tuple[float, float, float, float]:
        return float(values[0]), float(values[1]), float(values[2]), float(values[2])

    ring = 0.5 * (craft[6:9] + craft[9:12])
    allegro = np.asarray(
        (
            *digit(craft[0:3]),
            *digit(craft[3:6]),
            *digit(ring),
            *digit(craft[12:15]),
        ),
        dtype=np.float64,
    )
    allegro[12] += ALLEGRO_HOME[12]
    return allegro


def compose_water_plant_craft_model(arena_xml: Path) -> mujoco.MjModel:
    """Compose an Allegro-palm / CRAFT-finger hybrid at the Panda wrist."""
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
    for name in ("ff_base", "mf_base", "rf_base", "th_base"):
        scene.delete(scene.body(name))

    craft = mujoco.MjSpec.from_file(str(_CRAFT_XML))
    craft_base = craft.body("base")
    craft_base.pos = CRAFT_MOUNT_POS
    craft_base.quat = CRAFT_MOUNT_QUAT
    for geom in list(craft.body("palm").geoms):
        craft.delete(geom)
    craft.delete(craft.body("eef"))
    for body_name, offset in CRAFT_DIGIT_OFFSETS.items():
        craft.body(body_name).pos = offset
    for body_name, quat in CRAFT_DIGIT_QUATS.items():
        craft.body(body_name).quat = quat
    scene.attach(craft, site="attachment_site", prefix=CRAFT_PREFIX)
    for body_name in CRAFT_MOVING_BODY_NAMES:
        exclude = scene.add_exclude()
        exclude.bodyname1 = "allegro_palm"
        exclude.bodyname2 = CRAFT_PREFIX + body_name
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
