"""Metre landmarks: top = far side (negative y); bottom = near side (+y).

Left/right are diagram directions, never teams or camera-dependent attack directions.
Box corner suffixes describe the diagram, including the goal-line corners.
Regulation markings retain their dimensions when pitch length/width changes.
Futsal tables use futsal markings (3 m centre circle, 6 m arc penalty areas,
6 m and 10 m spots, 3 m goals) and different landmark names where shapes differ.
"""

import math

from ..pitch import FUTSAL_AREA_RADIUS, FUTSAL_POST_Y, pitch_spec


def landmarks(
    length: float | None = None, width: float | None = None, kind: str = "football"
) -> dict[str, tuple[float, float]]:
    spec = pitch_spec(kind)
    length = spec.default_length if length is None else length
    width = spec.default_width if width is None else width
    spec.check_size(length, width)
    if kind == "futsal":
        return _futsal(length, width)
    p = {
        "centre_spot": (0.0, 0.0),
        "halfway_far": (0.0, -width / 2),
        "halfway_near": (0.0, width / 2),
        "halfway_top": (0.0, -width / 2),
        "halfway_bottom": (0.0, width / 2),
    }
    for name, pt in [
        ("top", (0.0, -9.15)),
        ("bottom", (0.0, 9.15)),
        ("left", (-9.15, 0.0)),
        ("right", (9.15, 0.0)),
    ]:
        p["centre_circle_" + name] = pt
    arc_y = math.sqrt(9.15**2 - 5.5**2)
    for side, sign in [("left", -1), ("right", 1)]:
        goal = sign * length / 2
        for name, y in [
            ("far", -width / 2),
            ("near", width / 2),
            ("top", -width / 2),
            ("bottom", width / 2),
        ]:
            p[f"{side}_corner_{name}"] = (goal, y)
        p[f"{side}_penalty_spot"] = (goal - sign * 11, 0.0)
        for area, depth, half in [
            ("penalty_area", 16.5, 20.16),
            ("goal_area", 5.5, 9.16),
        ]:
            x0, x1 = sorted((goal, goal - sign * depth))
            for horiz, x in [("left", x0), ("right", x1)]:
                for vert, y in [("top", -half), ("bottom", half)]:
                    p[f"{side}_{area}_{vert}_{horiz}"] = (x, y)
        for name, y in [("far", -arc_y), ("near", arc_y)]:
            p[f"{side}_penalty_arc_{name}"] = (goal - sign * 16.5, y)
    return p


def _futsal(length, width):
    r = pitch_spec("futsal").centre_radius
    p = {
        "centre_spot": (0.0, 0.0),
        "halfway_far": (0.0, -width / 2),
        "halfway_near": (0.0, width / 2),
        "halfway_top": (0.0, -width / 2),
        "halfway_bottom": (0.0, width / 2),
        "centre_circle_top": (0.0, -r),
        "centre_circle_bottom": (0.0, r),
        "centre_circle_left": (-r, 0.0),
        "centre_circle_right": (r, 0.0),
    }
    post, radius = FUTSAL_POST_Y, FUTSAL_AREA_RADIUS
    for side, sign in [("left", -1), ("right", 1)]:
        goal = sign * length / 2
        for name, y in [
            ("far", -width / 2),
            ("near", width / 2),
            ("top", -width / 2),
            ("bottom", width / 2),
        ]:
            p[f"{side}_corner_{name}"] = (goal, y)
        for vert, sy in [("top", -1), ("bottom", 1)]:
            # Where each 6 m arc meets the goal line, the foot of each post,
            # and the ends of the straight 3.16 m line in front of the goal.
            p[f"{side}_penalty_area_goal_{vert}"] = (goal, sy * (post + radius))
            p[f"{side}_goal_post_{vert}"] = (goal, sy * post)
            p[f"{side}_penalty_area_line_{vert}"] = (goal - sign * radius, sy * post)
        p[f"{side}_penalty_spot"] = (goal - sign * 6.0, 0.0)
        p[f"{side}_second_penalty_spot"] = (goal - sign * 10.0, 0.0)
    return p


LANDMARKS = landmarks()
