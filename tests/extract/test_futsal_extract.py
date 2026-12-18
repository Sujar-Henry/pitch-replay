import json

import cv2
import numpy as np
import pandas as pd
import pytest

from pitch_replay.extract.calibrate_ui import CalibrationSession, template_lines
from pitch_replay.extract.calibration import (
    Calibration,
    Keyframe,
    KeyframeFlowMapper,
    learn_surface,
    load_calibration,
    save_calibration,
    surface_mask,
)
from pitch_replay.extract.homography import unproject
from pitch_replay.extract.pitch_model import landmarks
from pitch_replay.extract.teams import assign_roles
from pitch_replay.extract.video import VideoInfo

FUTSAL = landmarks(kind="futsal")
# Pitch -> image: 10 px per metre, court centred in a 640 x 360 frame.
TO_IMAGE = np.array([[10.0, 0, 320], [0, 10.0, 180], [0, 0, 1]])
H = np.linalg.inv(TO_IMAGE)
NAMES = [
    "left_corner_far",
    "right_corner_far",
    "left_corner_near",
    "right_corner_near",
    "centre_spot",
    "left_penalty_spot",
]


def futsal_calibration(frames=(0,)):
    points = dict(zip(NAMES, map(tuple, unproject(H, [FUTSAL[n] for n in NAMES]))))
    return Calibration(
        "synthetic", 10, 40, 20, [Keyframe(f, dict(points)) for f in frames], "futsal"
    )


def test_futsal_landmarks_follow_futsal_laws():
    assert FUTSAL["left_penalty_spot"] == (-14.0, 0.0)
    assert FUTSAL["right_second_penalty_spot"] == (10.0, 0.0)
    assert FUTSAL["centre_circle_right"] == (3.0, 0.0)
    assert FUTSAL["left_penalty_area_goal_top"] == (-20.0, -7.58)
    assert FUTSAL["right_penalty_area_line_bottom"] == (14.0, 1.58)
    assert "left_goal_area_top_left" not in FUTSAL
    with pytest.raises(ValueError, match="futsal"):
        landmarks(20, 20, "futsal")


def test_futsal_calibration_round_trip_and_old_files(tmp_path):
    c = futsal_calibration()
    path = tmp_path / "cal.json"
    save_calibration(c, path)
    assert load_calibration(path) == c
    data = json.loads(path.read_text())
    data.update(pitch_length=105, pitch_width=68)
    del data["pitch"]
    data["keyframes"][0]["points"] = {"centre_spot": (1, 2)}
    path.write_text(json.dumps(data))
    assert load_calibration(path).pitch == "football"


def test_futsal_mapper_uses_tighter_error_limit():
    assert KeyframeFlowMapper(futsal_calibration()).max_error_m == 1.5


def test_futsal_session_offers_only_futsal_landmarks(tmp_path):
    info = VideoInfo(tmp_path / "v.mp4", 25, 101, 640, 360)
    session = CalibrationSession(info, pitch="futsal")
    assert session.calibration.pitch_length == 40
    session.select_landmark("left_second_penalty_spot")
    with pytest.raises(ValueError, match="unknown landmark"):
        session.select_landmark("left_goal_area_top_left")
    for n in NAMES[:4]:
        session.select_landmark(n)
        session.place(*unproject(H, [FUTSAL[n]])[0])
    assert session.status()[0]["state"] == "fitted"
    with pytest.raises(ValueError, match="futsal, not football"):
        CalibrationSession(info, existing=session.to_calibration(), pitch="football")


def test_futsal_template_arcs_meet_goal_line():
    lines = template_lines(40, 20, "futsal")
    area = np.asarray(lines[-1])
    assert np.allclose(area[0], (20, -7.58)) and np.allclose(area[-1], (20, 7.58))
    assert np.isclose(area[:, 0].min(), 14)


def test_surface_is_learned_from_the_calibrated_court():
    wood, wall = (90, 160, 205), (200, 120, 30)  # BGR
    image = np.full((360, 640, 3), wall, np.uint8)
    cv2.rectangle(image, (120, 80), (520, 280), wood, -1)
    cv2.line(image, (320, 80), (320, 280), (20, 20, 20), 2)
    surface = learn_surface([(image, H)], 40, 20)
    mask = surface_mask(image, surface)
    assert mask[180, 200] and mask[100, 500]
    assert not mask[20, 20] and not mask[340, 600]
    assert learn_surface([], 40, 20) is None


def test_futsal_referee_band_is_configurable():
    lab = cv2.cvtColor(
        np.array([[[230, 57, 70], [42, 111, 219], [255, 140, 0]]], np.float32) / 255,
        cv2.COLOR_RGB2LAB,
    )[0]
    rows, pos = [], []
    # Several fragments per player keep the outlier from dragging a kit centre.
    for i in range(1, 17):
        rows.append((i, *lab[0 if i < 9 else 1]))
        pos.append((0, i, -6 if i < 9 else 6, 0))
    rows.append((17, *lab[2]))
    pos.append((0, 17, 0.5, 0))
    colours = pd.DataFrame(rows, columns=["track_id", "L", "a", "b"])
    positions = pd.DataFrame(pos, columns=["frame", "track_id", "x", "y"])
    roles, _ = assign_roles(colours, positions, 40, 20, referee_goal_m=9)
    assert roles.set_index("track_id").role[17] == "referee"
    roles, _ = assign_roles(colours, positions, 40, 20)
    assert roles.set_index("track_id").role[17] != "referee"
