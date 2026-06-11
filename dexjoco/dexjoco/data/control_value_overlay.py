"""Video overlays for Allegro-compatible hand control values."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from dexjoco.sim.envs.hand_models import (
    ALLEGRO_CTRL_HIGH,
    ALLEGRO_CTRL_LOW,
    CRAFT_CTRL_HIGH,
    CRAFT_CTRL_LOW,
    HandType,
    allegro_to_craft,
)

FINGER_LABELS_4 = ("Index", "Middle", "Ring", "Thumb")
FINGER_LABELS_5 = ("Index", "Middle", "Ring", "Pinky", "Thumb")
ALLEGRO_ROW_LABELS = ("side", "forward", "middle", "distal")
CRAFT_ROW_LABELS = ("side", "forward", "mid/dis")
FRONT_OVERLAY_CAMERA_NAMES = ("front", "random_camera")


def front_overlay_camera_names(camera_mapping: dict[str, str]) -> set[str]:
    names = set()
    base_camera = camera_mapping.get("base")
    if base_camera in FRONT_OVERLAY_CAMERA_NAMES:
        names.add(base_camera)
    if not names:
        names.update(
            name for name in camera_mapping.values() if name in FRONT_OVERLAY_CAMERA_NAMES
        )
    return names


def control_percent(values: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return np.clip((values - low) / (high - low), 0.0, 1.0) * 100.0


def as_uint8_rgb(frame: np.ndarray) -> np.ndarray:
    out = np.asarray(frame)
    if out.ndim == 4 and out.shape[0] == 1:
        out = out[0]
    if out.ndim == 2:
        out = np.repeat(out[..., None], 3, axis=2)
    if out.ndim == 3 and out.shape[2] == 1:
        out = np.repeat(out, 3, axis=2)
    if out.dtype != np.uint8:
        if np.issubdtype(out.dtype, np.floating):
            scale = 255.0 if np.nanmax(out) <= 1.0 else 1.0
            out = np.clip(out * scale, 0.0, 255.0).astype(np.uint8)
        else:
            out = np.clip(out, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(out.copy())


def allegro_grid_from_action(action: np.ndarray, start: int) -> np.ndarray | None:
    if action is None:
        return None
    action = np.asarray(action, dtype=np.float64).reshape(-1)
    if action.size < start + 16:
        return None
    return action[start : start + 16].reshape(4, 4).T


def craft_grid_from_allegro_grid(allegro_grid: np.ndarray) -> np.ndarray:
    allegro_targets = allegro_grid.T.reshape(16)
    return allegro_to_craft(allegro_targets).reshape(5, 3).T


def _format_control_cell(value: float, percent: float) -> str:
    return f"{value:+.1f} {percent:.0f}%"


class ControlValueOverlay:
    """Draw compact Allegro and CRAFT hand-control tables on an RGB frame."""

    def __init__(
        self,
        hand: HandType,
        *,
        dual_arm: bool = False,
        hand_starts: Sequence[int] | None = None,
    ):
        self.hand = hand
        self.dual_arm = dual_arm
        if hand == "craft" and dual_arm:
            raise ValueError(
                "CRAFT control overlay is supported only for single-arm tasks."
            )
        if hand_starts is None:
            hand_starts = (6, 28) if dual_arm else (6,)
        self.hand_starts = tuple(hand_starts)

    def apply(self, frame: np.ndarray, action: np.ndarray | None) -> np.ndarray:
        frame = as_uint8_rgb(frame)
        sections = self._sections(action)
        if not sections:
            return frame
        return self._draw_sections(frame, sections)

    def _sections(self, action: np.ndarray | None):
        if action is None:
            return []
        if self.dual_arm:
            titles = ("Right Allegro", "Left Allegro")
            return [
                section
                for title, start in zip(titles, self.hand_starts, strict=False)
                if (section := self._allegro_section(title, action, start)) is not None
            ]

        start = self.hand_starts[0]
        allegro = self._allegro_section(
            "Allegro pred" if self.hand == "craft" else "Allegro",
            action,
            start,
        )
        if self.hand != "craft" or allegro is None:
            return [allegro] if allegro is not None else []

        allegro_grid = allegro_grid_from_action(action, start)
        if allegro_grid is None:
            return [allegro]
        craft_grid = craft_grid_from_allegro_grid(allegro_grid)
        craft_percent = control_percent(
            craft_grid,
            CRAFT_CTRL_LOW.reshape(5, 3).T,
            CRAFT_CTRL_HIGH.reshape(5, 3).T,
        )
        return [
            allegro,
            (
                "CRAFT mapped",
                FINGER_LABELS_5,
                CRAFT_ROW_LABELS,
                craft_grid,
                craft_percent,
            ),
        ]

    def _allegro_section(self, title: str, action: np.ndarray, start: int):
        allegro_grid = allegro_grid_from_action(action, start)
        if allegro_grid is None:
            return None
        labels = FINGER_LABELS_4
        grid = allegro_grid
        low = ALLEGRO_CTRL_LOW.reshape(4, 4).T
        high = ALLEGRO_CTRL_HIGH.reshape(4, 4).T
        if self.hand == "craft" and not self.dual_arm:
            labels = FINGER_LABELS_5
            grid = np.concatenate([grid[:, :3], grid[:, 2:3], grid[:, 3:4]], axis=1)
            low = np.concatenate([low[:, :3], low[:, 2:3], low[:, 3:4]], axis=1)
            high = np.concatenate([high[:, :3], high[:, 2:3], high[:, 3:4]], axis=1)
        return (
            title,
            labels,
            ALLEGRO_ROW_LABELS,
            grid,
            control_percent(grid, low, high),
        )

    def _draw_sections(self, frame: np.ndarray, sections) -> np.ndarray:
        height, width = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.30 if width < 720 else 0.36
        title_scale = font_scale + 0.03
        thickness = 1
        row_height = max(13, int(round(34 * font_scale)))
        title_height = row_height + 2
        section_gap = 3
        top_pad = 5
        bottom_pad = 5
        band_height = top_pad + bottom_pad + section_gap * max(0, len(sections) - 1)
        for _, _, row_labels, _, _ in sections:
            band_height += title_height + row_height * (1 + len(row_labels))
        band_height = min(height, band_height)
        y0 = height - band_height

        overlay = frame.copy()
        overlay[y0:height, :] = (8, 11, 16)
        frame = cv2.addWeighted(overlay, 0.76, frame, 0.24, 0)

        x_pad = 5
        label_col = 34 if width < 720 else 46
        cursor_y = y0 + top_pad
        line_color = (85, 95, 105)
        title_color = (185, 225, 255)
        header_color = (235, 238, 240)
        text_color = (224, 232, 235)

        for title, finger_labels, row_labels, values, percents in sections:
            cv2.putText(
                frame,
                title,
                (x_pad, cursor_y + row_height - 3),
                font,
                title_scale,
                title_color,
                thickness,
                cv2.LINE_AA,
            )
            cursor_y += title_height

            usable_width = max(1, width - x_pad * 2 - label_col)
            col_width = max(1, usable_width // len(finger_labels))
            header_y = cursor_y + row_height - 3
            for col_idx, label in enumerate(finger_labels):
                x = x_pad + label_col + col_idx * col_width + 2
                cv2.putText(
                    frame,
                    label,
                    (x, header_y),
                    font,
                    font_scale,
                    header_color,
                    thickness,
                    cv2.LINE_AA,
                )
            cursor_y += row_height

            for row_idx, row_label in enumerate(row_labels):
                y = cursor_y + row_height - 3
                cv2.putText(
                    frame,
                    row_label,
                    (x_pad, y),
                    font,
                    font_scale,
                    header_color,
                    thickness,
                    cv2.LINE_AA,
                )
                for col_idx in range(len(finger_labels)):
                    x = x_pad + label_col + col_idx * col_width + 2
                    text = _format_control_cell(
                        values[row_idx, col_idx],
                        percents[row_idx, col_idx],
                    )
                    cv2.putText(
                        frame,
                        text,
                        (x, y),
                        font,
                        font_scale,
                        text_color,
                        thickness,
                        cv2.LINE_AA,
                    )
                cursor_y += row_height

            cv2.line(
                frame,
                (x_pad, cursor_y),
                (width - x_pad, cursor_y),
                line_color,
                1,
            )
            cursor_y += section_gap

        return frame
