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


def _court(data, n):
    from test_tracking import meta, rows

    m = replace(meta(n), pitch_length=40.0, pitch_width=20.0, pitch="futsal")
    return Clip(m, rows(data))


def _row(f, x, y=0.0, track=1, role="home"):
    return (f, f / 25, track, role, x, y, True, 1.0)


def _holds(spells, ball_offset=0.5):
    """Owner spells as (first, last, track, role, x): ball at the owner's feet."""
    data = []
    for first, last, track, role, x in spells:
        for f in range(first, last + 1):
            data += [
                _row(f, x, track=track, role=role),
                _row(f, x + ball_offset, track=0, role="ball"),
            ]
    return data


def test_futsal_possession_needs_close_control():
    near = _court(_holds([(0, 9, 1, "home", 0.0)], 1.0), 10)
    far = _court(_holds([(0, 9, 1, "home", 0.0)], 2.0), 10)
    assert stats.possession(near).owner_track_id.iloc[0] == 1
    assert stats.possession(far).owner_track_id.isna().all()
    # Football keeps its 2.5 m radius.
    football = Clip(
        replace(far.meta, pitch="football", pitch_length=105.0, pitch_width=68.0),
        far.frames,
    )
    assert stats.possession(football).owner_track_id.iloc[0] == 1


def test_futsal_flicker_is_neither_possession_nor_pass():
    # Track 2 has the ball for 3 frames (0.12 s), shorter than the 0.3 s hold.
    data = _holds(
        [(0, 19, 1, "home", 0.0), (20, 22, 2, "home", 5.0), (23, 42, 1, "home", 0.0)]
    )
    clip = _court(data, 43)
    owners = stats.possession(clip)
    assert set(owners.owner_track_id.dropna()) == {1}
    assert stats.pass_count(clip) == {"home": 0, "away": 0}
    football = Clip(
        replace(clip.meta, pitch="football", pitch_length=105.0, pitch_width=68.0),
        clip.frames,
    )
    assert stats.pass_count(football) == {"home": 2, "away": 0}


def test_futsal_pass_needs_the_ball_to_travel():
    side_by_side = _court(
        _holds([(0, 9, 1, "home", 0.0), (10, 19, 2, "home", 1.0)], 0.2), 20
    )
    apart = _court(_holds([(0, 9, 1, "home", 0.0), (10, 19, 2, "home", 5.0)], 0.2), 20)
    assert stats.pass_count(side_by_side) == {"home": 0, "away": 0}
    assert stats.pass_count(apart) == {"home": 1, "away": 0}
    _, passes = stats.cumulative_team_stats(apart)
    assert passes[-1].tolist() == [1, 0] and passes[9].tolist() == [0, 0]
    assert stats.summary(apart)["pass_count"] == {"home": 1, "away": 0}


def test_futsal_ball_flying_past_a_player_is_not_owned():
    # 20 m/s ball crosses a standing player.
    data = [_row(f, 0.0, track=2, role="away") for f in range(20)]
    data += [_row(f, -8.0 + 0.8 * f, track=0, role="ball") for f in range(20)]
    assert stats.possession(_court(data, 20)).owner_track_id.isna().all()


def test_futsal_speed_cap_and_identity_switch_are_not_sprints():
    # 10 m/s raw steps: discarded on a futsal court, kept on a football pitch.
    run = [_row(f, 0.4 * f) for f in range(5)]
    assert stats.track_kinematics(_court(run, 5)).speed_mps.dropna().empty
    football = Clip(
        replace(
            _court(run, 5).meta, pitch="football", pitch_length=105.0, pitch_width=68.0
        ),
        _court(run, 5).frames,
    )
    assert stats.track_kinematics(football).speed_mps.dropna().size == 4
    # A walking player whose track jumps 3 m over 5 frames (another person).
    walk = [_row(f, 0.04 * f + (3.0 * min(max(f - 30, 0), 5) / 5)) for f in range(60)]
    smooth = stats.smoothed_speed(_court(walk, 60)).set_index("frame").speed_mps
    assert smooth.loc[20:45].isna().any()
    assert smooth.dropna().max() < 2.0
    assert smooth.loc[:15].dropna().size > 0
