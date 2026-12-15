import numpy as np
import pandas as pd
import pytest
from pitch_replay.extract.cleanup import stitch_tracks, clean_tracks
from pitch_replay.tracking import Segment


def pos(rows):
    return pd.DataFrame(rows, columns=["frame", "track_id", "x", "y", "segment_id"])


def roles(*values):
    return pd.DataFrame(values, columns=["track_id", "role"])


def test_stitch_joins_fragment():
    p = pos([(0, 1, 0, 0, 0), (1, 1, 0.1, 0, 0), (3, 2, 0.3, 0, 0), (4, 2, 0.4, 0, 0)])
    assert stitch_tracks(p, roles((1, "home"), (2, "home")), 10).track_id.nunique() == 1


def test_stitch_never_joins_overlapping_tracks():
    p = pos([(0, 1, 0, 0, 0), (2, 1, 0.2, 0, 0), (1, 2, 0.1, 0, 0), (3, 2, 0.3, 0, 0)])
    assert stitch_tracks(p, roles((1, "home"), (2, "home")), 10).track_id.nunique() == 2


def test_stitch_respects_role_and_segment():
    p = pos([(0, 1, 0, 0, 0), (1, 2, 0.1, 0, 0), (2, 3, 0.2, 0, 1)])
    assert (
        stitch_tracks(
            p, roles((1, "home"), (2, "away"), (3, "away")), 10
        ).track_id.nunique()
        == 3
    )


def test_jump_removed():
    p = pos([(f, 1, x, 0, 0) for f, x in enumerate([0, 0.1, 50, 0.3, 0.4])])
    out = clean_tracks(p, 10, [Segment(0, 4, True)], smooth_s=0, carry_s=0)
    assert out.frame.tolist() == [0, 1, 3, 4]


def test_smoothing_reduces_jitter_keeps_mean():
    p = pos([(f, 1, 0.04 * (-1) ** f, 0, 0) for f in range(100)])
    out = clean_tracks(p, 25, [Segment(0, 99, True)])
    assert out.x.std() < p.x.std() / 2 and abs(out.x.mean() - p.x.mean()) < 0.005


def test_carry_forward_is_unobserved_and_bounded():
    out = clean_tracks(
        pos([(f, 1, f * 0.1, 0, 0) for f in range(4)]),
        10,
        [Segment(0, 39, True)],
        smooth_s=0,
    )
    carried = out.loc[~out.observed]
    assert carried.frame.tolist() == list(range(4, 24))
    np.testing.assert_allclose(carried.x, 0.3)
    assert carried.confidence.eq(0).all()


def test_no_carry_across_segments():
    out = clean_tracks(
        pos([(f, 1, 0, 0, 0) for f in range(4)]),
        10,
        [Segment(0, 3, True), Segment(4, 7, False), Segment(8, 10, True)],
    )
    assert out.frame.max() == 3


def test_first_bad_projection_does_not_poison_following_track():
    p = pos([(0, 1, 15, 0, 0)] + [(f, 1, 0.05 * f, 0, 0) for f in range(1, 100)])
    out = clean_tracks(p, 25, [Segment(0, 99, True)], smooth_s=0, carry_s=0)
    assert out.frame.tolist() == list(range(1, 100))


def test_short_tracks_dropped_and_carry_requires_observed_duration():
    p = pos([(f, 1, 0.01 * f, 0, 0) for f in [0, 1, 2]] + [(0, 2, 0, 0, 0)])
    out = clean_tracks(p, 25, [Segment(0, 99, True)])
    assert out.track_id.unique().tolist() == [1] and out.observed.all()


def test_gap_jump_is_capped_and_observed_rows_stay_observed():
    p = pos(
        [(f, 1, 0, 0, 0) for f in range(11)]
        + [(f, 1, 3, 0, 0) for f in range(12, 30)]
    )
    out = clean_tracks(p, 25, [Segment(0, 39, True)], smooth_s=0, carry_s=0)
    assert out.x.iloc[10] == 0
    assert out.loc[out.frame == 12, "x"].iloc[0] == pytest.approx(0.72)
    frame = out.frame.to_numpy()
    xy = out[["x", "y"]].to_numpy(dtype=float)
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    assert (steps <= 9 / 25 * np.diff(frame) + 1e-9).all()
    assert out.x.iloc[-1] == pytest.approx(3)
    assert out.observed.all()


def test_normal_track_not_capped():
    p = pos([(f, 1, 0.1 * f, 0, 0) for f in range(40)])
    out = clean_tracks(p, 25, [Segment(0, 99, True)], smooth_s=0, carry_s=0)
    np.testing.assert_allclose(out.x, p.x)
    np.testing.assert_allclose(out.y, p.y)


def test_zero_step_speed_freezes_track():
    p = pos([(f, 1, 0.1 * f, 0, 0) for f in range(10)])
    out = clean_tracks(
        p, 25, [Segment(0, 99, True)], smooth_s=0, carry_s=0, step_max_speed=0
    )
    np.testing.assert_allclose(out.x, 0)
