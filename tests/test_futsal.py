import json
from dataclasses import replace

import numpy as np
import pytest

from pitch_replay import stats
from pitch_replay.pitch import pitch_spec
from pitch_replay.renderer import Renderer, RenderOptions
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import Clip, TrackingFormatError, load_clip, save_clip


def futsal_clip(seconds=4.0):
    clip = synthetic_clip(seconds)
    frames = clip.frames.copy()
    frames["x"] = (frames.x * 40 / 105).astype("float32")
    frames["y"] = (frames.y * 20 / 68).astype("float32")
    meta = replace(clip.meta, pitch_length=40.0, pitch_width=20.0, pitch="futsal")
    return Clip(meta, frames)


def test_unknown_pitch_kind_is_rejected():
    with pytest.raises(ValueError, match="football, futsal"):
        pitch_spec("rugby")
    clip = synthetic_clip(1)
    with pytest.raises(TrackingFormatError, match="pitch"):
        Clip(replace(clip.meta, pitch="rugby"), clip.frames)


def test_futsal_penalty_area_is_two_arcs_and_a_line():
    spec = pitch_spec("futsal")
    assert spec.in_penalty_area(6.0, 0.0)
    assert spec.in_penalty_area(6.0, 1.58)
    assert not spec.in_penalty_area(6.1, 0.0)
    # On the arc around the post: 6 m from (0, 1.58).
    assert spec.in_penalty_area(0.5, 7.4)
    assert not spec.in_penalty_area(5.0, 6.0)
    assert not spec.in_penalty_area(-0.1, 0.0)
    football = pitch_spec("football")
    assert football.in_penalty_area(16.5, 20.16)
    assert not football.in_penalty_area(16.6, 0.0)


def test_clip_pitch_round_trips_and_old_files_default_to_football(tmp_path):
    clip = futsal_clip(1)
    save_clip(clip, tmp_path / "futsal")
    assert load_clip(tmp_path / "futsal").meta.pitch == "futsal"
    save_clip(synthetic_clip(1), tmp_path / "old")
    path = tmp_path / "old" / "match.json"
    data = json.loads(path.read_text())
    del data["pitch"]
    path.write_text(json.dumps(data))
    assert load_clip(tmp_path / "old").meta.pitch == "football"


def test_futsal_sprint_threshold_and_football_constant(monkeypatch):
    assert stats.sprint_threshold(futsal_clip(1).meta) == 5.0
    football = synthetic_clip(1).meta
    monkeypatch.setattr(stats, "SPRINT_THRESHOLD_MPS", 4.0)
    assert stats.sprint_threshold(football) == 4.0


def test_futsal_keeper_exclusion_uses_six_metre_area():
    meta = futsal_clip(1).meta
    keeper, defender = (-19.0, 0.0), (-12.0, 2.0)
    points = np.array([keeper, defender, (-5.0, 0.0), (0.0, 3.0)], np.float32)
    assert len(stats._keeper_excluded(points, 1, meta)) == 3
    # Outside the futsal area (but inside a football one) the deepest player stays.
    points[0] = (-12.5, 0.0)
    points[1] = (-8.0, 2.0)
    assert len(stats._keeper_excluded(points, 1, meta)) == 4


def test_futsal_pitch_renders_its_own_markings():
    opts = RenderOptions(width=800, height=450, hud=False, labels=False)
    clip = futsal_clip(1)
    futsal = Renderer(Clip(clip.meta, clip.frames.iloc[:0]))
    image = futsal.frame_image(0, opts)
    assert image.shape == (450, 800, 3)
    # The 3 m centre circle is drawn; a 9.15 m one would cross the x axis far out.
    cx, cy, scale, _ = futsal._geometry(opts)
    row = image[round(cy)]
    near = row[round(cx + 3 * scale) - 2 : round(cx + 3 * scale) + 3].max()
    far = row[round(cx + 9.15 * scale) - 2 : round(cx + 9.15 * scale) + 3].max()
    assert near > far + 40
