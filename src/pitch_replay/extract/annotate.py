"""Copy a BGR source frame and annotate measured image-space objects in RGB."""

import cv2
import numpy as np
import pandas as pd
from ..colours import display_colours
from .. import stats


def annotate_frame(
    image_bgr: np.ndarray,
    boxes: pd.DataFrame,
    roles: dict[int, str],
    colours: dict[str, str],
    labels: str | bool = True,
    speeds: dict[int, float] | None = None,
    sprint_mps: float | None = None,
) -> np.ndarray:
    if sprint_mps is None:
        sprint_mps = stats.SPRINT_THRESHOLD_MPS
    mode = "id" if labels is True else "off" if labels is False else labels
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    colours = display_colours(colours)
    unit = min(image.shape[1] / 1920, image.shape[0] / 1080)
    stroke = max(1, round(2 * unit))
    outline = max(stroke + 2, round(4 * unit))
    dark = (10, 17, 22)
    for r in boxes.itertuples():
        role = roles.get(int(r.track_id), "unknown")
        hex_colour = colours.get(role, "#9AA7B2")
        colour = tuple(int(hex_colour[i : i + 2], 16) for i in (1, 3, 5))
        x, y = round((r.x1 + r.x2) / 2), round(r.y2)
        if role == "unknown":
            radius = max(4, round(8 * unit))
            cv2.rectangle(
                image,
                (x - radius, y - radius),
                (x + radius, y + radius),
                dark,
                outline,
                cv2.LINE_AA,
            )
            cv2.rectangle(
                image,
                (x - radius, y - radius),
                (x + radius, y + radius),
                colour,
                stroke,
                cv2.LINE_AA,
            )
        elif role == "ball":
            tip = (x, round(r.y1) - 3)
            marker = max(6, round(12 * unit))
            cv2.drawMarker(
                image,
                (x, tip[1] - marker),
                dark,
                cv2.MARKER_TRIANGLE_DOWN,
                marker,
                outline,
                cv2.LINE_AA,
            )
            cv2.drawMarker(
                image,
                (x, tip[1] - marker),
                colour,
                cv2.MARKER_TRIANGLE_DOWN,
                marker,
                stroke,
                cv2.LINE_AA,
            )
        else:
            axes = (
                max(6, round((r.x2 - r.x1) * 0.65)),
                max(2, round((r.x2 - r.x1) * 0.2)),
            )
            cv2.ellipse(image, (x, y), axes, 0, 0, 360, dark, outline, cv2.LINE_AA)
            cv2.ellipse(image, (x, y), axes, 0, 0, 360, colour, stroke, cv2.LINE_AA)
            if mode != "off":
                text = str(int(r.track_id))
                xy = (x, round(r.y1) - 5)
                if mode == "speed":
                    speed = (speeds or {}).get(int(r.track_id), float("nan"))
                    if role not in ("home", "away") or not np.isfinite(speed):
                        continue
                    text = f"{speed * 3.6:.0f} km/h"
                    colour = (255, 203, 105) if speed >= sprint_mps else (169, 232, 245)
                _label(
                    image, text, xy, max(0.4, 0.6 * unit), colour, dark, stroke, outline
                )
    return image


def _label(image, text, xy, size, colour, dark, stroke, outline):
    if text.endswith(" km/h"):
        number = text.split(" ", 1)[0]
        width = cv2.getTextSize(number, cv2.FONT_HERSHEY_SIMPLEX, size, stroke)[0][0]
        # Keep the semantic text available to annotation consumers; render units smaller.
        for ink, thickness in ((dark, outline), (colour, stroke)):
            cv2.putText(
                image,
                number,
                xy,
                cv2.FONT_HERSHEY_SIMPLEX,
                size,
                ink,
                thickness,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                " km/h",
                (xy[0] + width, xy[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                size * 0.7,
                ink,
                thickness,
                cv2.LINE_AA,
            )
    else:
        for ink, thickness in ((dark, outline), (colour, stroke)):
            cv2.putText(
                image,
                text,
                xy,
                cv2.FONT_HERSHEY_SIMPLEX,
                size,
                ink,
                thickness,
                cv2.LINE_AA,
            )
