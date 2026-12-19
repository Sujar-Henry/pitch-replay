"""Measurements from observed tracks in usable frames only."""

import math

import numpy as np
import pandas as pd

from .pitch import pitch_spec
from .tracking import Clip, MatchMeta

SPRINT_THRESHOLD_MPS = 7.0
JUMP_SPAN_S = 0.2


def sprint_threshold(meta: MatchMeta) -> float:
    """Football uses SPRINT_THRESHOLD_MPS; other pitch kinds use their spec."""
    if meta.pitch == "football":
        return SPRINT_THRESHOLD_MPS
    return pitch_spec(meta.pitch).sprint_threshold_mps


def _usable_rows(clip: Clip) -> pd.DataFrame:
    usable = np.fromiter((clip.usable(f) for f in range(clip.meta.n_frames)), bool)
    df = clip.frames
    return df.loc[df.observed & usable[df.frame.to_numpy()]]


def max_player_speed(meta: MatchMeta) -> float:
    """Fastest believable player step; faster ones are glitches, not running."""
    return pitch_spec(meta.pitch).max_player_speed_mps


def track_kinematics(clip: Clip, max_speed: float | None = None) -> pd.DataFrame:
    if max_speed is None:
        max_speed = max_player_speed(clip.meta)
    df = (
        clip.frames.loc[clip.frames.role != "ball"]
        .sort_values(["track_id", "frame"])
        .copy()
    )
    groups = df.groupby("track_id", sort=False)
    dx, dy = groups.x.diff(), groups.y.diff()
    distance = np.hypot(dx, dy)
    usable = df.frame.map(clip.usable)
    eligible = df.observed & usable
    previous_eligible = eligible.groupby(df.track_id).shift(fill_value=False)
    valid = groups.frame.diff().eq(1) & eligible & previous_eligible
    speed = distance * clip.meta.fps
    valid &= speed.le(max_speed)
    result = df[["frame", "track_id"]].copy()
    result["speed_mps"] = speed.where(valid)
    result["cum_distance_m"] = distance.where(valid, 0).groupby(df.track_id).cumsum()
    return result.sort_values(["frame", "track_id"]).reset_index(drop=True)


def _ball_speeds(balls: pd.DataFrame, fps: float) -> pd.Series:
    """Centred ball speed per frame; NaN where a neighbouring frame is missing."""
    balls = balls.set_index("frame").sort_index()
    xy = balls[["x", "y"]]
    before = xy.reindex(balls.index - 1).to_numpy()
    after = xy.reindex(balls.index + 1).to_numpy()
    here = xy.to_numpy()
    centred = np.hypot(*(after - before).T) * fps / 2
    forward = np.hypot(*(after - here).T) * fps
    backward = np.hypot(*(here - before).T) * fps
    speed = np.where(
        np.isfinite(centred), centred, np.where(np.isfinite(forward), forward, backward)
    )
    return pd.Series(speed, index=balls.index)


POSSESSION_LOST_S = 1.0


def _sticky(nearest: pd.DataFrame, hold: int, fps: float) -> pd.DataFrame:
    """Keep the owner until a challenger is nearest across ``hold`` frames.

    ``nearest`` holds one row per frame with a player near the ball. A
    challenger takes over once its unbroken run of nearest frames spans
    ``hold`` frames, backdated to the run's start; until then its frames go to
    the current owner. Frames are counted in time, not rows, because the ball
    is not detected in every frame. After ``POSSESSION_LOST_S`` without anyone
    near the ball there is no current owner, and an unconfirmed challenger's
    frames stay unowned. The position columns keep where the assigned owner
    last had the ball itself, so passes measure real ball travel.
    """
    if hold <= 1 or nearest.empty:
        return nearest
    rows = nearest.sort_values("frame")
    frames = rows.frame.to_numpy()
    tracks = rows.track_id.to_numpy()
    xy = rows[["x", "y"]].to_numpy(dtype=float)
    owner = np.full(len(rows), -1, dtype=np.int64)  # index of the owner's row
    current, last_frame, streak = -1, None, []
    for i, f in enumerate(frames):
        if last_frame is not None and f - last_frame > POSSESSION_LOST_S * fps:
            current, streak = -1, []
        last_frame = f
        if current >= 0 and tracks[i] == tracks[current]:
            current, streak = i, []
            owner[i] = i
            continue
        if not streak or tracks[streak[0]] != tracks[i]:
            streak = []
        streak.append(i)
        if f - frames[streak[0]] + 1 >= hold:
            for j in streak:
                owner[j] = j
            current, streak = i, []
        else:
            owner[i] = current
    keep = owner >= 0
    picked = rows.iloc[owner[keep]]
    return pd.DataFrame(
        {
            "frame": frames[keep],
            "track_id": picked.track_id.to_numpy(),
            "role": picked.role.to_numpy(),
            "x": xy[owner[keep], 0],
            "y": xy[owner[keep], 1],
        }
    )


def _owners(
    clip: Clip, radius_m: float | None = None, min_hold_s: float | None = None
) -> pd.DataFrame:
    """Per-frame owner with the owner's position; pitch-kind filters applied.

    Only a ball that is slow enough to be under control is owned, and the owner
    changes only when another player has been nearest for ``min_hold_s`` (see
    ``_sticky``), so a ball flickering between nearby players changes nothing.
    """
    spec = pitch_spec(clip.meta.pitch)
    radius_m = spec.possession_radius_m if radius_m is None else radius_m
    min_hold_s = spec.min_possession_s if min_hold_s is None else min_hold_s
    if not (math.isfinite(radius_m) and radius_m > 0):
        raise ValueError("possession radius must be positive")
    if not (math.isfinite(min_hold_s) and min_hold_s >= 0):
        raise ValueError("minimum possession time must not be negative")
    result = pd.DataFrame({"frame": np.arange(clip.meta.n_frames, dtype="int32")})
    df = _usable_rows(clip)
    balls = df.loc[df.role == "ball", ["frame", "x", "y"]].drop_duplicates("frame")
    if math.isfinite(spec.max_controlled_ball_mps) and len(balls):
        speed = _ball_speeds(balls, clip.meta.fps)
        fast = speed.index[speed > spec.max_controlled_ball_mps]
        balls = balls.loc[~balls.frame.isin(fast)]
    players = df.loc[df.role.isin(["home", "away"])]
    near = players.merge(balls, on="frame", suffixes=("", "_ball"))
    near["distance"] = np.hypot(near.x - near.x_ball, near.y - near.y_ball)
    owners = (
        near.loc[near.distance <= radius_m]
        .sort_values(["distance", "track_id"])
        .drop_duplicates("frame")
        .sort_values("frame")
    )
    owners = _sticky(owners, round(min_hold_s * clip.meta.fps), clip.meta.fps)
    owners = owners.set_index("frame")
    result["owner_track_id"] = result.frame.map(owners.track_id).astype("Int32")
    result["owner_role"] = result.frame.map(owners.role).astype("string")
    result["owner_x"] = result.frame.map(owners.x).astype(float)
    result["owner_y"] = result.frame.map(owners.y).astype(float)
    return result


def possession(
    clip: Clip, radius_m: float | None = None, min_hold_s: float | None = None
) -> pd.DataFrame:
    """Per-frame owner; thresholds default to the clip's pitch kind."""
    return _owners(clip, radius_m, min_hold_s)[
        ["frame", "owner_track_id", "owner_role"]
    ]


def _share(owners: pd.DataFrame) -> dict[str, float]:
    counts = owners.owner_role.value_counts()
    total = int(counts.sum())
    return {
        role: float(counts.get(role, 0) / total) if total else 0.0
        for role in ("home", "away")
    }


def possession_share(clip: Clip) -> dict[str, float]:
    return _share(possession(clip))


def _pass_events(owners: pd.DataFrame, min_distance_m: float = 0.0) -> np.ndarray:
    """A pass is a same-team change of owner across at least ``min_distance_m``.

    The distance is from where the passer last had the ball to where the
    receiver first has it, so two teammates side by side do not trade passes.
    """
    events = np.zeros((len(owners), 2), dtype=np.int64)
    known = owners.dropna(subset=["owner_track_id", "owner_role"])
    previous = known.shift()
    changed = known.owner_track_id.ne(previous.owner_track_id).fillna(False).to_numpy(
        dtype=bool
    ) & known.owner_role.eq(previous.owner_role).fillna(False).to_numpy(dtype=bool)
    if min_distance_m > 0 and {"owner_x", "owner_y"} <= set(known.columns):
        moved = np.hypot(
            known.owner_x - previous.owner_x, known.owner_y - previous.owner_y
        )
        # Unknown positions keep the historical rule rather than hiding a pass.
        changed &= ~(moved < min_distance_m).to_numpy(dtype=bool)
    for column, role in enumerate(("home", "away")):
        events[known.index, column] = changed & known.owner_role.eq(role).to_numpy(
            dtype=bool
        )
    return events


def _min_pass_distance(clip: Clip) -> float:
    return pitch_spec(clip.meta.pitch).min_pass_distance_m


def _passes(owners: pd.DataFrame, min_distance_m: float = 0.0) -> dict[str, int]:
    totals = _pass_events(owners, min_distance_m).sum(axis=0)
    return {role: int(totals[i]) for i, role in enumerate(("home", "away"))}


def cumulative_team_stats(clip: Clip) -> tuple[np.ndarray, np.ndarray]:
    """Inclusive running possession shares and pass counts; columns home, away."""
    owners = _owners(clip)
    counts = np.column_stack(
        [
            owners.owner_role.eq(role).fillna(False).to_numpy(dtype=bool)
            for role in ("home", "away")
        ]
    ).cumsum(axis=0)
    total = counts.sum(axis=1, keepdims=True)
    shares = np.divide(
        counts, total, out=np.zeros(counts.shape, dtype=float), where=total != 0
    )
    return shares, _pass_events(owners, _min_pass_distance(clip)).cumsum(axis=0)


def pass_count(clip: Clip) -> dict[str, int]:
    return _passes(_owners(clip), _min_pass_distance(clip))


def heatmap(clip: Clip, role: str, cell_m: float = 1.0) -> np.ndarray:
    if not math.isfinite(cell_m) or cell_m <= 0:
        raise ValueError("cell_m must be positive")
    df = _usable_rows(clip)
    df = df.loc[df.role == role]
    length, width = clip.meta.pitch_length, clip.meta.pitch_width
    xedges = (
        np.minimum(np.arange(math.ceil(length / cell_m) + 1) * cell_m, length)
        - length / 2
    )
    yedges = (
        np.minimum(np.arange(math.ceil(width / cell_m) + 1) * cell_m, width) - width / 2
    )
    return np.histogram2d(df.y, df.x, bins=(yedges, xedges))[0].astype("int64")


def team_hull(clip: Clip, frame: int, role: str) -> np.ndarray:
    empty = np.empty((0, 2), dtype=float)
    if not clip.usable(frame):
        return empty
    df = clip.at(frame)
    points = sorted(
        set(map(tuple, df.loc[df.observed & df.role.eq(role), ["x", "y"]].to_numpy()))
    )
    if len(points) < 3:
        return empty

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def half(sequence):
        hull = []
        for p in sequence:
            while len(hull) >= 2 and cross(hull[-2], hull[-1], p) <= 0:
                hull.pop()
            hull.append(p)
        return hull

    hull = half(points)[:-1] + half(reversed(points))[:-1]
    return np.array(hull, dtype=float) if len(hull) >= 3 else empty


def summary(clip: Clip) -> dict:
    owners = _owners(clip)
    kinetics = track_kinematics(clip)
    observed = _usable_rows(clip).groupby("track_id").size()
    roles = clip.frames.drop_duplicates("track_id").set_index("track_id").role
    smooth = smoothed_speed(clip).groupby("track_id").speed_mps.max()
    sprint_counts = sprints(clip).groupby("track_id").size()
    tracks = {}
    for track, group in kinetics.groupby("track_id", sort=True):
        speeds = group.speed_mps.dropna()
        tracks[str(track)] = {
            "role": str(roles.loc[track]),
            "distance_m": float(group.cum_distance_m.max()),
            "top_speed_mps": float(speeds.max()) if len(speeds) else None,
            "mean_speed_mps": float(speeds.mean()) if len(speeds) else None,
            "observed_frames": int(observed.get(track, 0)),
            "top_speed_smoothed_mps": float(smooth[track])
            if track in smooth and pd.notna(smooth[track])
            else None,
            "sprints": int(sprint_counts.get(track, 0)),
        }
    series = position_series(clip)
    teams = {}
    for role in ("home", "away"):
        teams[role] = {}
        for column, label in [
            ("width", "width_m"),
            ("length", "length_m"),
            ("area", "area_m2"),
            ("line", "line_height_m"),
            ("space", "space_share"),
        ]:
            values = series[f"{role}_{column}"].dropna()
            teams[role][f"mean_{label}"] = float(values.mean()) if len(values) else None
        teams[role]["frames_measured"] = int(series[f"{role}_width"].notna().sum())
        teams[role]["line_frames"] = int(series[f"{role}_line"].notna().sum())
        teams[role]["space_frames"] = int(series[f"{role}_space"].notna().sum())
    directions = attack_directions(clip)
    direction_info = {
        **(directions or {}),
        "source": "metadata"
        if clip.meta.home_attacks
        else "inferred"
        if directions
        else None,
    }
    return {
        "possession_share": _share(owners),
        "pass_count": _passes(owners, _min_pass_distance(clip)),
        "tracks": tracks,
        "teams": teams,
        "attack_directions": direction_info,
    }


def attack_directions(clip: Clip) -> dict[str, int] | None:
    if clip.meta.home_attacks is not None:
        sign = 1 if clip.meta.home_attacks == "right" else -1
        return {"home": sign, "away": -sign}
    df = _usable_rows(clip)
    df = df.loc[df.role.isin(["home", "away"])]
    means = df.groupby(["frame", "role"]).x.agg(["mean", "count"])
    valid = means["mean"].where(means["count"] >= 4).unstack("role")
    if not {"home", "away"} <= set(valid.columns):
        return None
    differences = (valid.home - valid.away).dropna()
    if differences.empty or abs(differences.median()) < 3:
        return None
    sign = 1 if differences.median() < 0 else -1
    windows = differences.groupby(np.floor(differences.index / (10 * clip.meta.fps)))
    for _, window in windows:
        if len(window) >= 25:
            median = window.median()
            if abs(median) < 3 or (1 if median < 0 else -1) != sign:
                return None
    return {"home": sign, "away": -sign}


def smoothed_speed(
    clip: Clip, window_s: float = 0.6, max_speed: float | None = None
) -> pd.DataFrame:
    """Centred displacement speed, requiring every sample in the window.

    A window that contains a single impossible step (an identity switch or a
    projection glitch) is not measured: averaging would turn the jump into a
    believable but false sprint.
    """
    if max_speed is None:
        max_speed = max_player_speed(clip.meta)
    if (
        not math.isfinite(window_s)
        or window_s <= 0
        or not math.isfinite(max_speed)
        or max_speed <= 0
    ):
        raise ValueError("window and max speed must be positive")
    k = max(1, round(window_s * clip.meta.fps / 2))
    df = clip.frames.loc[clip.frames.role.isin(["home", "away"])].sort_values(
        ["track_id", "frame"]
    )
    parts = []
    for _, group in df.groupby("track_id", sort=False):
        frames = group.frame.to_numpy()
        xy = group[["x", "y"]].to_numpy(dtype=float)
        eligible = group.observed.to_numpy() & clip._usable[frames]
        speeds = np.full(len(group), np.nan)
        if len(group) > 2 * k:
            count = np.concatenate(([0], np.cumsum(~eligible)))
            # Net displacement over a short span: jitter cancels out, while an
            # identity switch (even one the tracker spread over a few frames)
            # moves the point further than any player can run.
            j = min(2 * k, max(1, round(JUMP_SPAN_S * clip.meta.fps)))
            short = (
                np.linalg.norm(xy[j:] - xy[:-j], axis=1) * clip.meta.fps / j > max_speed
            )
            # Any window sharing a step with a jump is unmeasured, not only
            # windows that contain all of it.
            tainted = np.convolve(short, np.ones(j))[: len(xy) - 1] > 0
            jumps = np.concatenate(([0], np.cumsum(tainted)))
            valid = (
                (frames[2 * k :] - frames[: -2 * k] == 2 * k)
                & (count[2 * k + 1 :] - count[: -2 * k - 1] == 0)
                & (jumps[2 * k :] - jumps[: -2 * k] == 0)
            )
            values = (
                np.linalg.norm(xy[2 * k :] - xy[: -2 * k], axis=1)
                * clip.meta.fps
                / (2 * k)
            )
            speeds[k:-k] = np.where(valid & (values <= max_speed), values, np.nan)
        part = group[["frame", "track_id"]].copy()
        part["speed_mps"] = speeds
        parts.append(part)
    if not parts:
        return pd.DataFrame(
            {
                "frame": pd.Series(dtype="int32"),
                "track_id": pd.Series(dtype="int32"),
                "speed_mps": pd.Series(dtype=float),
            }
        )
    return pd.concat(parts).sort_values(["frame", "track_id"]).reset_index(drop=True)


def sprints(
    clip: Clip, threshold_mps: float | None = None, min_duration_s: float = 1.0
) -> pd.DataFrame:
    """Merge unknown gaps; only measured speeds count toward sprint duration."""
    if threshold_mps is None:
        threshold_mps = sprint_threshold(clip.meta)
    if (
        not math.isfinite(threshold_mps)
        or threshold_mps <= 0
        or not math.isfinite(min_duration_s)
        or min_duration_s <= 0
    ):
        raise ValueError("sprint threshold and duration must be positive")
    data = smoothed_speed(clip)
    rows = []
    for track, group in data.groupby("track_id", sort=False):
        group = group.sort_values("frame")
        runs = (group.speed_mps.notna() & (group.speed_mps < threshold_mps)).cumsum()
        high = group.loc[group.speed_mps >= threshold_mps]
        for _, run in high.groupby(runs.loc[high.index]):
            if len(run) / clip.meta.fps >= min_duration_s:
                rows.append(
                    (
                        int(track),
                        int(run.frame.iloc[0]),
                        int(run.frame.iloc[-1]),
                        float(run.speed_mps.max()),
                    )
                )
    return pd.DataFrame(
        rows, columns=["track_id", "start_frame", "end_frame", "top_speed_mps"]
    )


def _position_points(clip):
    """Index immutable Clip rows once, avoiding pandas work in the frame loop."""
    if not hasattr(clip, "_position_points"):
        df = _usable_rows(clip)
        df = df.loc[df.role.isin(["home", "away"])]
        clip._position_points = {
            (int(f), str(role)): g[["x", "y"]].to_numpy(dtype=np.float32)
            for (f, role), g in df.groupby(["frame", "role"], sort=False)
        }
    return clip._position_points


def _keeper_excluded(points, sign, meta):
    if sign is None or len(points) < 2:
        return points
    depth = sign * points[:, 0]
    order = np.argsort(depth)
    i, j = order[:2]
    if (
        pitch_spec(meta.pitch).in_penalty_area(
            float(depth[i] + meta.pitch_length / 2), float(points[i, 1])
        )
        and depth[j] - depth[i] >= 3
    ):
        return np.delete(points, i, axis=0)
    return points


def _hull(points):
    points = sorted(set(map(tuple, points)))
    if len(points) < 3:
        return np.empty((0, 2))

    def half(sequence):
        result = []
        for p in sequence:
            while len(result) >= 2:
                a, b = result[-2:]
                if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 0:
                    break
                result.pop()
            result.append(p)
        return result

    return np.asarray(half(points)[:-1] + half(reversed(points))[:-1])


def _shape(points):
    if len(points) < 4:
        return None
    hull = _hull(points)
    area = (
        abs(
            np.sum(
                hull[:, 0] * np.roll(hull[:, 1], -1)
                - hull[:, 1] * np.roll(hull[:, 0], -1)
            )
        )
        / 2
        if len(hull) >= 3
        else 0.0
    )
    return {
        "n": len(points),
        "width_m": float(np.ptp(points[:, 1])),
        "length_m": float(np.ptp(points[:, 0])),
        "area_m2": float(area),
        "centroid": tuple(map(float, points.mean(axis=0))),
    }


def _team_points(clip, frame, role, directions):
    points = _position_points(clip).get((frame, role), np.empty((0, 2)))
    return _keeper_excluded(
        points, directions.get(role) if directions else None, clip.meta
    )


def team_shape(clip: Clip, frame: int, role: str) -> dict | None:
    if role not in ("home", "away") or not clip.usable(frame):
        return None
    return _shape(_team_points(clip, frame, role, attack_directions(clip)))


def team_shape_hull(clip: Clip, frame: int, role: str) -> np.ndarray:
    """Outline of exactly the players included in the shape measurement."""
    if role not in ("home", "away") or not clip.usable(frame):
        return np.empty((0, 2))
    points = _team_points(clip, frame, role, attack_directions(clip))
    return _hull(points) if len(points) >= 4 else np.empty((0, 2))


def _inside(polygon, points):
    """Convex polygon inclusion, including its boundary, for arbitrary winding."""
    result_positive = np.ones(len(points), dtype=bool)
    result_negative = result_positive.copy()
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        cross = (b[0] - a[0]) * (points[:, 1] - a[1]) - (b[1] - a[1]) * (
            points[:, 0] - a[0]
        )
        result_positive &= cross >= -1e-6
        result_negative &= cross <= 1e-6
    return result_positive | result_negative


def _line(clip, frame, points, sign):
    if sign is None or len(points) < 4:
        return None
    x = points[np.argmin(sign * points[:, 0]), 0]
    polygon = clip.visible_polygon(frame)
    edge = clip.meta.pitch_width / 2 - 0.5
    if (
        polygon is None
        or not _inside(
            polygon, np.array([[x - sign * 5, -edge], [x - sign * 5, edge]])
        ).all()
    ):
        return None
    return {"x": float(x), "height_m": float(sign * x + clip.meta.pitch_length / 2)}


def defensive_line(clip: Clip, frame: int, role: str) -> dict | None:
    directions = attack_directions(clip)
    if not directions or role not in directions or not clip.usable(frame):
        return None
    return _line(
        clip, frame, _team_points(clip, frame, role, directions), directions[role]
    )


def _control(clip, frame, cell_m, points):
    if not clip.usable(frame) or any(len(p) < 3 for p in points):
        return None
    polygon = clip.visible_polygon(frame)
    if polygon is None:
        return None
    nx, ny = (
        round(clip.meta.pitch_length / cell_m),
        round(clip.meta.pitch_width / cell_m),
    )
    if nx < 1 or ny < 1:
        raise ValueError("cell size exceeds pitch dimensions")
    xs = ((np.arange(nx, dtype=np.float32) + 0.5) / nx - 0.5) * clip.meta.pitch_length
    ys = ((np.arange(ny, dtype=np.float32) + 0.5) / ny - 0.5) * clip.meta.pitch_width
    distances = [
        np.min(
            (xs[None, :, None] - p[:, 0]) ** 2 + (ys[:, None, None] - p[:, 1]) ** 2,
            axis=2,
        )
        for p in points
    ]
    grid = np.where(
        distances[0] < distances[1], 0, np.where(distances[1] < distances[0], 1, -1)
    ).astype("int8")
    if clip.view is None:
        visible = np.ones(grid.shape, dtype=bool)
    else:
        xx, yy = np.meshgrid(xs, ys)
        visible = _inside(polygon, np.column_stack((xx.ravel(), yy.ravel()))).reshape(
            ny, nx
        )
    grid[~visible] = -1
    count = int(visible.sum())
    if count == 0:
        return None
    return grid, {
        role: float(np.count_nonzero(grid == i) / count)
        for i, role in enumerate(("home", "away"))
    }


def space_control(
    clip: Clip, frame: int, cell_m: float = 1.0
) -> tuple[np.ndarray, dict[str, float]] | None:
    if not math.isfinite(cell_m) or cell_m <= 0:
        raise ValueError("cell_m must be positive")
    data = _position_points(clip)
    return _control(
        clip,
        frame,
        cell_m,
        [data.get((frame, r), np.empty((0, 2))) for r in ("home", "away")],
    )


def position_series(clip: Clip) -> pd.DataFrame:
    """Current-frame measurements. Cached for an immutable clip and direction."""
    key = clip.meta.home_attacks
    if getattr(clip, "_position_series_key", object()) == key:
        return clip._position_series
    directions = attack_directions(clip)
    columns = [
        f"{r}_{name}"
        for r in ("home", "away")
        for name in ("width", "length", "area", "line", "n", "line_x")
    ]
    columns += ["home_space", "away_space"]
    values = np.full((clip.meta.n_frames, len(columns)), np.nan)
    data = _position_points(clip)
    for frame in range(clip.meta.n_frames):
        if not clip.usable(frame):
            continue
        for i, role in enumerate(("home", "away")):
            points = _team_points(clip, frame, role, directions)
            shape = _shape(points)
            if shape is not None:
                values[frame, i * 6 : i * 6 + 3] = (
                    shape["width_m"],
                    shape["length_m"],
                    shape["area_m2"],
                )
                values[frame, i * 6 + 4] = shape["n"]
            line = _line(clip, frame, points, directions[role] if directions else None)
            if line is not None:
                values[frame, i * 6 + 3] = line["height_m"]
                values[frame, i * 6 + 5] = line["x"]
        control = _control(
            clip,
            frame,
            1.0,
            [data.get((frame, r), np.empty((0, 2))) for r in ("home", "away")],
        )
        if control is not None:
            values[frame, -2:] = control[1]["home"], control[1]["away"]
    clip._position_series = pd.DataFrame(values, columns=columns)
    clip._position_series_key = key
    return clip._position_series
