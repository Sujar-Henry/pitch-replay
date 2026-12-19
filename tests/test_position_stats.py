import json
import time
import numpy as np
import pandas as pd
import pytest
from pitch_replay import stats
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import Clip, Segment
from test_stats import point
from test_tracking import meta, rows


def layout(view=None, direction="right", extras=()):
    m = meta(1)
    m.home_attacks = direction
    data = [
        point(0, x, y, i + 1 + j * 10, role)
        for j, (role, sign) in enumerate([("home", -1), ("away", 1)])
        for i, (x, y) in enumerate(
            [(sign * 10, -5), (sign * 20, -5), (sign * 10, 5), (sign * 20, 5)]
        )
    ]
    return Clip(m, rows(data + list(extras)), view=view)


def test_constant_smoothed_speed_and_window_integrity():
    c = Clip(meta(60), rows([point(f, f * 0.2) for f in range(60)]))
    speed = stats.smoothed_speed(c).set_index("frame").speed_mps
    np.testing.assert_allclose(speed.loc[8:51], 5, atol=1e-5)
    assert speed.loc[:7].isna().all() and speed.loc[52:].isna().all()
    for change in ("gap", "unobserved", "unusable"):
        df = c.frames.copy()
        m = meta(60)
        if change == "gap":
            df = df[df.frame != 25]
        if change == "unobserved":
            df.loc[df.frame == 25, "observed"] = False
        if change == "unusable":
            m.segments = [Segment(25, 25, False)]
        k = stats.smoothed_speed(Clip(m, df)).set_index("frame").speed_mps
        assert k.reindex(range(17, 34)).isna().all()


def test_smoothed_jitter_cap_and_roles():
    c = Clip(meta(60), rows([point(f, 0.3 * (-1) ** f) for f in range(60)]))
    assert stats.track_kinematics(c).speed_mps.dropna().empty  # raw 15 m/s capped
    assert stats.smoothed_speed(c).speed_mps.dropna().max() < 0.01
    c = Clip(meta(60), rows([point(f, f * 0.6) for f in range(60)]))
    assert stats.smoothed_speed(c).speed_mps.isna().all()
    c = Clip(
        meta(60),
        rows(
            [
                point(f, f * 0.2, role=role, track=i)
                for i, role in enumerate(["home", "away", "unknown", "referee", "ball"])
                for f in range(60)
            ]
        ),
    )
    assert set(stats.smoothed_speed(c).track_id) == {0, 1}


def sprint_clip(duration):
    # The measured centred-speed run itself is duration seconds (edges excluded).
    n = round(duration * 25) + 16
    return Clip(meta(n), rows([point(f, f * 8 / 25) for f in range(n)]))


def test_sprints_maximal_runs_and_short_run():
    s = stats.sprints(sprint_clip(1.2))
    assert len(s) == 1
    assert tuple(s.iloc[0][["track_id", "start_frame", "end_frame"]]) == (1, 8, 37)
    assert s.top_speed_mps.iloc[0] == pytest.approx(8, abs=1e-5)
    assert stats.sprints(sprint_clip(0.6)).empty


def test_shape_rectangle_and_keeper_rule():
    c = layout()
    shape = stats.team_shape(c, 0, "home")
    assert shape == {
        "n": 4,
        "width_m": 10.0,
        "length_m": 10.0,
        "area_m2": 100.0,
        "centroid": (-15.0, 0.0),
    }
    for x, y, excluded in [
        (-50, 0, True),
        (-50, 25, False),
        (-25, 0, False),
        (-22, 0, False),
    ]:
        c = layout(extras=[point(0, x, y, 99)])
        assert stats.team_shape(c, 0, "home")["n"] == (4 if excluded else 5)
    # Own goal for a team attacking left is +x.
    c = layout(direction="left", extras=[point(0, 50, 0, 99)])
    assert stats.team_shape(c, 0, "home")["n"] == 4


def test_line_known_unknown_and_camera_edge():
    assert stats.defensive_line(layout(), 0, "home") == {"x": -20.0, "height_m": 32.5}
    c = layout(direction=None)
    df = c.frames.copy()
    df.loc[df.role == "away", "x"] *= -1
    assert stats.defensive_line(Clip(c.meta, df), 0, "home") is None
    for left, expected in [(-21, False), (-30, True)]:
        view = pd.DataFrame(
            {"frame": [0], "polygon": [[left, -34, 52.5, -34, 52.5, 34, left, 34]]}
        )
        assert (stats.defensive_line(layout(view), 0, "home") is not None) == expected
    assert (
        stats.defensive_line(
            layout(pd.DataFrame(columns=["frame", "polygon"])), 0, "home"
        )
        is None
    )


def test_control_mirror_ties_visibility_and_minimum():
    c = layout()
    grid, share = stats.space_control(c, 0)
    assert grid.dtype == np.int8 and grid.shape == (68, 105)
    assert (grid[:, :52] == 0).all() and (grid[:, 53:] == 1).all()
    assert (grid[:, 52] == -1).all()
    # Ties count as visible cells in the denominator, so each share is 52/105.
    assert share == pytest.approx({"home": 52 / 105, "away": 52 / 105})
    grid, share = stats.space_control(c, 0, cell_m=2)
    assert share == pytest.approx({"home": 0.5, "away": 0.5})
    c = layout(
        pd.DataFrame(
            {"frame": [0], "polygon": [[-52.5, -34, 0, -34, 0, 34, -52.5, 34]]}
        )
    )
    grid, share = stats.space_control(c, 0, 2)
    assert (grid[:, 26:] == -1).all()
    assert share == {"home": 1.0, "away": 0.0}
    assert (
        stats.space_control(layout(pd.DataFrame(columns=["frame", "polygon"])), 0)
        is None
    )
    df = layout().frames
    for missing in (
        df.loc[df.track_id.isin([1, 2, 11, 12])],
        df.assign(observed=df.role.eq("home")),
    ):
        assert stats.space_control(Clip(c.meta, missing), 0) is None


def test_ineligible_rows_do_not_change_position_stats():
    c = layout()
    polluted = layout(
        extras=[
            point(0, 50, 30, 99, role="unknown"),
            point(0, -50, 0, 100, observed=False),
            point(0, -50, 0, 101, role="referee"),
            point(0, -50, 0, 102, role="ball"),
        ]
    )
    assert stats.team_shape(c, 0, "home") == stats.team_shape(polluted, 0, "home")
    assert stats.defensive_line(c, 0, "home") == stats.defensive_line(
        polluted, 0, "home"
    )
    np.testing.assert_array_equal(
        stats.space_control(c, 0)[0], stats.space_control(polluted, 0)[0]
    )
    c.meta.segments = [Segment(0, 0, False)]
    c = Clip(c.meta, c.frames)
    assert stats.team_shape(c, 0, "home") is None and stats.space_control(c, 0) is None
    assert stats.defensive_line(c, 0, "home") is None


def test_position_series_summary_and_budget():
    c = layout()
    series = stats.position_series(c)
    assert len(series) == 1 and series.home_area.iloc[0] == 100
    s = stats.summary(c)
    assert s["teams"]["home"]["mean_width_m"] == 10
    assert s["teams"]["home"]["frames_measured"] == 1
    assert s["attack_directions"] == {"home": 1, "away": -1, "source": "metadata"}
    assert s["tracks"]["1"]["sprints"] == 0
    assert s["tracks"]["1"]["top_speed_smoothed_mps"] is None
    json.dumps(s, allow_nan=False)
    c = synthetic_clip(30)
    start = time.perf_counter()
    stats.position_series(c)
    assert time.perf_counter() - start < 2


@pytest.mark.parametrize(
    "deepest,next_x,expected_n", [(-50, -47, 4), (-50, -48, 5), (-55, -40, 5)]
)
def test_keeper_requires_pitch_side_of_goal_and_three_metre_gap(
    deepest, next_x, expected_n
):
    m = meta(1)
    m.home_attacks = "right"
    c = Clip(
        m,
        rows(
            [
                point(0, x, y, i + 1)
                for i, (x, y) in enumerate(
                    [(deepest, 0), (next_x, -5), (-30, -5), (-30, 5), (-20, 5)]
                )
            ]
        ),
    )
    assert stats.team_shape(c, 0, "home")["n"] == expected_n


def test_line_requires_full_width_rear_margin():
    points = [(8, -28), (20, -20), (25, 10), (30, 20)]
    m = meta(1)
    m.home_attacks = "right"
    data = rows([point(0, x, y, i + 1) for i, (x, y) in enumerate(points)])
    for polygon, expected in [
        ([0, -34, 52.5, -34, 52.5, 34, 25, 34], None),
        ([0, -34, 52.5, -34, 52.5, 34, 0, 34], {"x": 8.0, "height_m": 60.5}),
    ]:
        c = Clip(m, data, view=pd.DataFrame({"frame": [0], "polygon": [polygon]}))
        assert stats.defensive_line(c, 0, "home") == expected
    # The same guard applies when attacking left.
    m.home_attacks = "left"
    c = Clip(
        m,
        data.assign(x=-data.x),
        view=pd.DataFrame(
            {"frame": [0], "polygon": [[0, -34, -52.5, -34, -52.5, 34, -25, 34]]}
        ),
    )
    assert stats.defensive_line(c, 0, "home") is None


def test_extraction_without_coverage_has_no_spatial_measurements():
    c = layout()
    c.meta.source_video = "synthetic-camera.mp4"
    assert c.visible_polygon(0) is None
    assert stats.space_control(c, 0) is None
    assert stats.defensive_line(c, 0, "home") is None
    s = stats.position_series(c)
    assert (
        s[
            [
                "home_space",
                "away_space",
                "home_line",
                "away_line",
                "home_line_x",
                "away_line_x",
            ]
        ]
        .isna()
        .all()
        .all()
    )


def test_direction_inference_rejects_flips_and_ambiguous_windows():
    for second_offset in (20, 1):
        data = [
            point(f, sign * (10 if f < 250 else second_offset), i, i + 1 + j * 10, role)
            for f in range(500)
            for j, (role, sign) in enumerate([("home", -1), ("away", 1)])
            for i in range(4)
        ]
        df = rows(data)
        if second_offset == 20:
            df.loc[df.frame >= 250, "x"] *= -1
        assert stats.attack_directions(Clip(meta(500), df)) is None


def test_sprint_nan_gap_merges_but_measured_dip_splits():
    c = sprint_clip(6)
    df = c.frames.copy()
    df.loc[df.frame == 75, "observed"] = False
    result = stats.sprints(Clip(c.meta, df))
    assert (
        len(result) == 1
        and result.start_frame.iloc[0] == 8
        and result.end_frame.iloc[0] == 157
    )
    df = c.frames.copy()
    # The player stops for 0.24 s: a measured dip below the threshold. (A
    # teleport would not do: windows with an impossible jump are unmeasured.)
    stop = df.frame >= 75
    df.loc[stop, "x"] = np.maximum(df.loc[stop, "x"] - 6 * 8 / 25, 75 * 8 / 25)
    assert len(stats.sprints(Clip(c.meta, df))) == 2
    # NaN time must not count toward the minimum measured duration.
    df.loc[(df.frame >= 25) & (df.frame <= 140), "observed"] = False
    assert stats.sprints(Clip(c.meta, df)).empty


def test_summary_counts_each_measurement_independently():
    c = layout(pd.DataFrame(columns=["frame", "polygon"]))
    summary = stats.summary(c)["teams"]["home"]
    assert summary["frames_measured"] == 1
    assert summary.get("line_frames") == 0
    assert summary.get("space_frames") == 0
    summary = stats.summary(layout())["teams"]["home"]
    assert summary["line_frames"] == summary["space_frames"] == 1
