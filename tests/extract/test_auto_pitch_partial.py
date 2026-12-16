"""Regression tests for partial-pitch-view smoothing in KeypointModelMapper.

A low camera that sees only part of the pitch projects most smoothing grid
points off-frame or behind the horizon; refitting on those points used to
raise CalibrationError (degenerate homography horizon).
"""
import numpy as np
import pytest
from types import SimpleNamespace

from pitch_replay.extract.auto_pitch import KeypointModelMapper
from pitch_replay.extract.homography import unproject
from pitch_replay.extract.pitch_model import LANDMARKS
from pitch_replay.extract.video import VideoReader
from pitch_replay.tracking import Segment
from synthetic_broadcast import make_broadcast
from pitch_replay.synthetic import synthetic_clip

# yawed camera: C=(0, 45, 6) looking downfield (yaw 75deg from -y, pitch 8deg
# down) -> sees a strip near the left goal; grid points on the far side of the
# camera plane unproject behind the camera.
C = np.array([0.0, 45.0, 6.0])
_YAW, _PITCH = np.deg2rad(75.0), np.deg2rad(8.0)
_F = np.array([-np.sin(_YAW) * np.cos(_PITCH), -np.cos(_YAW) * np.cos(_PITCH), -np.sin(_PITCH)])
_D = np.cross(np.array([1.0, 0.0, 0.0]), _F)
K = np.array([[900.0, 0, 960], [0, 900.0, 540], [0, 0, 1.0]])

VISIBLE = [
    "left_corner_near",
    "left_corner_far",
    "left_penalty_area_bottom_left",
    "left_penalty_area_top_left",
    "left_goal_area_bottom_left",
    "left_penalty_spot",
    "halfway_near",
    "halfway_far",
]


def _pixels():
    out = []
    for name in VISIBLE:
        d = np.array([*LANDMARKS[name], 0.0], float) - C
        p = np.array([d @ np.array([1.0, 0.0, 0.0]), d @ _D, d @ _F])
        assert p[2] > 0, name
        q = K @ p
        out.append(q[:2] / q[2])
    return np.array(out)


def test_smoothing_survives_partial_pitch_view(tmp_path, monkeypatch):
    path = tmp_path / "narrow.mp4"
    hs, _ = make_broadcast(synthetic_clip(0.5, 10), path, pan=False)
    xy = _pixels()

    class Fake:
        def predict(self, *a, **kw):
            return [
                SimpleNamespace(
                    keypoints=SimpleNamespace(xy=np.array([xy]), conf=np.ones((1, len(xy))))
                )
            ]

    monkeypatch.setattr(
        "pitch_replay.extract.auto_pitch.import_ultralytics", lambda: lambda _: Fake()
    )
    mapper = KeypointModelMapper("x", device="cpu", keypoint_names=VISIBLE)
    with VideoReader(path) as r:
        maps = mapper.map_frames(r, [Segment(0, 4, True)])
    assert all(m.usable for m in maps)
    # the fitted H still maps the visible landmarks to their pixels
    world = np.array([LANDMARKS[n] for n in VISIBLE], float)
    np.testing.assert_allclose(unproject(maps[0].H, world), xy, atol=2.0)
