import numpy as np

from dexjoco.data.control_value_overlay import ControlValueOverlay


def test_control_overlay_supports_openpi_single_arm_action():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    action = np.linspace(-0.5, 1.5, 22)

    out = ControlValueOverlay("craft").apply(frame, action)

    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    assert out.sum() > 0


def test_control_overlay_supports_dexjoco_single_arm_action_layout():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    action = np.linspace(-0.5, 1.5, 23)

    out = ControlValueOverlay("craft", hand_starts=(7,)).apply(frame, action)

    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    assert out.sum() > 0


def test_control_overlay_supports_openpi_dual_arm_action():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    action = np.linspace(-0.5, 1.5, 44)

    out = ControlValueOverlay("allegro", dual_arm=True).apply(frame, action)

    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    assert out.sum() > 0
