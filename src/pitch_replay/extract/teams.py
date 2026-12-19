"""Torso CIELAB colours and conservative per-track team/role assignment."""

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from ..tracking import DEFAULT_TEAM_COLOURS
from .calibration import surface_mask
from .video import VideoReader

NEUTRAL_MAX_SATURATION = 40
# Identity switches: one colour sample at least every SAMPLE_EVERY_FRAMES; a
# track splits where its samples form two runs of SWITCH_MIN_SAMPLES or more,
# SWITCH_PURITY of each nearer its own median, medians SWITCH_DELTA_E apart.
SAMPLE_EVERY_FRAMES = 10
SWITCH_MIN_SAMPLES = 4
SWITCH_PURITY = 0.8
SWITCH_DELTA_E = 20.0
CONTACT_GAP = 0.5
CONTACT_OVERLAP = 0.5
CONTACT_PAD_FRAMES = 10
# Colour groups: up to MAX_KITS clusters, merged while closer than
# KIT_MERGE_DELTA_E (lighting splits one kit into shades). The two heaviest
# groups, by observed frames, are the teams when far enough apart and the
# lighter has at least MIN_SECOND_TEAM_SHARE of the heavier's frames.
MAX_KITS = 5
KIT_MERGE_DELTA_E = 15.0
MIN_TEAM_SEPARATION = 10.0
MIN_SECOND_TEAM_SHARE = 0.25
# The Laws require officials to wear colours that stand out from both teams;
# coaches and bench staff do not, so a kit closer than this to a team is not
# the referees'.
MIN_REFEREE_CONTRAST = 25.0


def colour_samples(
    tracks: pd.DataFrame,
    reader: VideoReader,
    samples_per_track: int = 12,
    surface=None,
    every_frames: int = SAMPLE_EVERY_FRAMES,
) -> pd.DataFrame:
    """Median torso CIELAB of each sampled box: one row per (track, frame).

    Each track is sampled at least ``samples_per_track`` times and at least
    once every ``every_frames`` frames, so a change of person inside a long
    track leaves several samples on each side.
    """
    requests = {}
    for tid, g in tracks.groupby("track_id"):
        count = min(len(g), max(samples_per_track, -(-len(g) // every_frames)))
        for i in np.unique(np.linspace(0, len(g) - 1, count).astype(int)):
            row = g.iloc[i]
            requests.setdefault(int(row.frame), []).append((int(tid), row))
    samples = []
    for f, image in reader:
        rows = requests.get(f)
        if rows is None:
            continue
        h, w = image.shape[:2]
        for tid, r in rows:
            bw, bh = r.x2 - r.x1, r.y2 - r.y1
            x1, x2 = max(0, int(r.x1 + 0.2 * bw)), min(w, int(np.ceil(r.x2 - 0.2 * bw)))
            y1, y2 = (
                max(0, int(r.y1 + 0.18 * bh)),
                min(h, int(np.ceil(r.y1 + 0.55 * bh))),
            )
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            keep = surface_mask(crop, surface) == 0
            if surface is not None:
                # A learned floor range spans its own glare and white paint, so
                # it also covers white and grey shirts. Unsaturated pixels are
                # kit (white, grey, black), never wood or court paint.
                saturation = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[..., 1]
                keep |= saturation < NEUTRAL_MAX_SATURATION
            if keep.sum() < 2:
                continue
            lab = cv2.cvtColor(crop.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
            samples.append((tid, f, *np.median(lab[keep], axis=0)))
    return pd.DataFrame(samples, columns=["track_id", "frame", "L", "a", "b"])


def track_colours(
    tracks: pd.DataFrame,
    reader: VideoReader,
    samples_per_track: int = 12,
    surface=None,
) -> pd.DataFrame:
    """Median torso CIELAB per track."""
    samples = colour_samples(tracks, reader, samples_per_track, surface)
    return median_colours(samples, ["track_id"])


def median_colours(samples: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    if samples.empty:
        return pd.DataFrame(columns=[*keys, "L", "a", "b"])
    return samples.groupby(keys, as_index=False)[["L", "a", "b"]].median()


def identity_switches(
    samples: pd.DataFrame,
    min_samples: int = SWITCH_MIN_SAMPLES,
    delta_e: float = SWITCH_DELTA_E,
    boxes: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Frames where a track's kit changes for good: the tracker swapped people.

    A track splits where its colour samples fall into two runs, each nearer its
    own median than the other's (at least ``SWITCH_PURITY`` of samples), with
    medians at least ``delta_e`` apart and ``min_samples`` samples per side.
    Gradual lighting drift does not form two such runs. Each part is checked
    again, so a track can switch more than once.

    With image-track ``boxes`` (frame, track_id, x1, y1, x2, y2), a change only
    counts if the box touched another person's box between the samples either
    side of it: the tracker swaps people when they meet. A lone player who walks
    behind a railing or net also changes colour, but nobody is there to swap with.
    """
    contact = _contacts(boxes) if boxes is not None else None
    rows = []
    for tid, g in samples.sort_values("frame").groupby("track_id"):
        frames = g.frame.to_numpy()
        lab = g[["L", "a", "b"]].to_numpy(dtype=float)
        for frame, before, after in _change_points(frames, lab, min_samples, delta_e):
            if contact is not None and not _touched(contact, int(tid), before, after):
                continue
            rows.append((int(tid), int(frame)))
    return pd.DataFrame(rows, columns=["track_id", "frame"])


def _contacts(boxes: pd.DataFrame) -> dict:
    """Frames where each track's box touches another box: track -> sorted frames.

    Two boxes touch when they overlap in height by at least half the shorter
    box and the gap between them is under half the narrower width.
    """
    touched: dict[int, list[int]] = {}
    for f, g in boxes.groupby("frame"):
        if len(g) < 2:
            continue
        x1, y1, x2, y2 = (g[c].to_numpy(dtype=float) for c in ("x1", "y1", "x2", "y2"))
        w, h = x2 - x1, y2 - y1
        gap = np.maximum(x1[:, None], x1[None, :]) - np.minimum(
            x2[:, None], x2[None, :]
        )
        overlap = np.minimum(y2[:, None], y2[None, :]) - np.maximum(
            y1[:, None], y1[None, :]
        )
        near = (gap < CONTACT_GAP * np.minimum(w[:, None], w[None, :])) & (
            overlap >= CONTACT_OVERLAP * np.minimum(h[:, None], h[None, :])
        )
        np.fill_diagonal(near, False)
        for tid in g.track_id.to_numpy()[near.any(axis=1)]:
            touched.setdefault(int(tid), []).append(int(f))
    return {tid: np.asarray(frames) for tid, frames in touched.items()}


def _touched(contact: dict, tid: int, before: int, after: int) -> bool:
    frames = contact.get(tid)
    if frames is None:
        return False
    i = np.searchsorted(frames, before - CONTACT_PAD_FRAMES)
    return i < len(frames) and frames[i] <= after + CONTACT_PAD_FRAMES


def _change_points(frames, lab, min_samples, delta_e):
    best = None
    for k in range(min_samples, len(lab) - min_samples + 1):
        left, right = np.median(lab[:k], axis=0), np.median(lab[k:], axis=0)
        gap = float(np.linalg.norm(left - right))
        if gap < delta_e:
            continue
        own_left = np.linalg.norm(lab[:k] - left, axis=1) < np.linalg.norm(
            lab[:k] - right, axis=1
        )
        own_right = np.linalg.norm(lab[k:] - right, axis=1) < np.linalg.norm(
            lab[k:] - left, axis=1
        )
        if min(own_left.mean(), own_right.mean()) < SWITCH_PURITY:
            continue
        score = (int(own_left.sum() + own_right.sum()), gap)
        if best is None or score > best[0]:
            best = (score, k)
    if best is None:
        return []
    k = best[1]
    before, after = int(frames[k - 1]), int(frames[k])
    return (
        _change_points(frames[:k], lab[:k], min_samples, delta_e)
        + [((before + after + 1) // 2, before, after)]
        + _change_points(frames[k:], lab[k:], min_samples, delta_e)
    )


def split_parts(
    rows: pd.DataFrame, switches: pd.DataFrame, id_column: str = "track_id"
) -> np.ndarray:
    """Part number of each row: how many of its track's switches precede it."""
    part = np.zeros(len(rows), dtype=np.int64)
    if switches.empty or rows.empty:
        return part
    ids = rows[id_column].to_numpy()
    frames = rows.frame.to_numpy()
    for tid, g in switches.groupby("track_id"):
        mask = ids == tid
        part[mask] = np.searchsorted(np.sort(g.frame.to_numpy()), frames[mask], "right")
    return part


def _hex(lab):
    rgb = cv2.cvtColor(np.array([[lab]], np.float32), cv2.COLOR_LAB2RGB)[0, 0]
    return "#" + "".join(
        f"{v:02X}" for v in np.clip(np.rint(rgb * 255), 0, 255).astype(int)
    )


def assign_roles(
    colours: pd.DataFrame,
    positions: pd.DataFrame,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    referee_goal_m: float = 25.0,
) -> tuple[pd.DataFrame, dict]:
    defaults = {
        "home_colour": DEFAULT_TEAM_COLOURS["home"],
        "away_colour": DEFAULT_TEAM_COLOURS["away"],
    }
    med = positions.groupby("track_id")[["x", "y"]].median()
    outside = (positions.x.abs() > pitch_length / 2) | (
        positions.y.abs() > pitch_width / 2
    )
    fraction = outside.groupby(positions.track_id).mean()
    allowed = med.index[
        (med.x.abs() <= pitch_length / 2 + 0.5)
        & (med.y.abs() <= pitch_width / 2 + 0.5)
        & (fraction <= 0.5)
    ]
    c = (
        colours.loc[colours.track_id.isin(allowed)]
        .dropna(subset=["L", "a", "b"])
        .drop_duplicates("track_id")
    )
    result = pd.DataFrame({"track_id": allowed, "role": "unknown"})
    if len(allowed) < 6 or len(c) < 6:
        return result, defaults
    features = c[["L", "a", "b"]].to_numpy()
    # Avoid a convergence warning when both kits have the same colour.
    if len(np.unique(features, axis=0)) < 2:
        return result, defaults
    weights = pd.Series(
        positions.track_id.value_counts().reindex(c.track_id).fillna(1).to_numpy(),
        index=c.track_id,
        dtype=float,
    )
    group, centres, mass = _kit_groups(features, weights.to_numpy())
    order = sorted(mass, key=lambda g: (-mass[g], g))
    # A referee, keeper or bench kit is not evidence of a second team.
    if (
        len(order) < 2
        or mass[order[1]] < MIN_SECOND_TEAM_SHARE * mass[order[0]]
        or np.linalg.norm(centres[order[0]] - centres[order[1]]) < MIN_TEAM_SEPARATION
    ):
        return result, defaults
    group = pd.Series(group, index=c.track_id)
    team_of = {order[0]: 0, order[1]: 1}
    labels = group[group.isin(team_of)].map(team_of)
    # Prefer explicit timestamps; the pipeline supplies t. Otherwise fps may be in attrs.
    if "t" in positions:
        early = positions.loc[positions.t < positions.t.min() + 1]
    elif "fps" in positions.attrs:
        early = positions.loc[
            positions.frame < positions.frame.min() + positions.attrs["fps"]
        ]
    else:
        early = positions.loc[positions.frame.eq(positions.frame.min())]
    early = early.loc[early.track_id.isin(labels.index)]
    team_x = (
        early.assign(cluster=early.track_id.map(labels)).groupby("cluster").x.mean()
    )
    side_x = (
        positions.loc[positions.track_id.isin(labels.index)]
        .assign(cluster=lambda d: d.track_id.map(labels))
        .groupby("cluster")
        .x.mean()
    )
    if len(team_x) < 2:
        team_x = side_x
    home = int(team_x.idxmin())

    def side(x):
        # Same side as the team's mean formation, regardless of kit colour.
        cluster = min(side_x.index, key=lambda k: abs(side_x[k] - x))
        return "home" if cluster == home else "away"

    assigned = {
        int(t): "home" if label == home else "away" for t, label in labels.items()
    }
    # Off the two team kits: a track near a goal line is a keeper; the rest of
    # the heaviest other kit that contrasts with both teams are the referees
    # (two in futsal); any other kit (coaches, bench, delegates) stays unknown.
    others = group.index[~group.isin(team_of)]
    keeper = pd.Series(
        pitch_length / 2 - med.loc[others, "x"].abs() <= referee_goal_m,
        index=others,
        dtype=bool,
    )
    officials = others[~keeper.to_numpy()]
    contrast = {
        g: min(np.linalg.norm(centres[g] - centres[t]) for t in team_of)
        for g in centres
    }
    officials = officials[
        [contrast[g] >= MIN_REFEREE_CONTRAST for g in group[officials]]
    ]
    referee_kit = (
        weights[officials].groupby(group[officials]).sum().idxmax()
        if len(officials)
        else None
    )
    for tid in others:
        if keeper[tid]:
            assigned[int(tid)] = side(med.loc[tid, "x"])
        else:
            assigned[int(tid)] = "referee" if group[tid] == referee_kit else "unknown"
    classes = (
        positions.groupby("track_id").cls.agg(lambda v: v.mode().iloc[0])
        if "cls" in positions
        else pd.Series(dtype=str)
    )
    for tid in group.index:
        cls = classes.get(tid, "person")
        if cls == "referee":
            assigned[int(tid)] = "referee"
        elif cls == "goalkeeper":
            assigned[int(tid)] = side(med.loc[tid, "x"])
    result["role"] = result.track_id.map(assigned).fillna("unknown")
    return result, {
        "home_colour": _hex(centres[order[home]]),
        "away_colour": _hex(centres[order[1 - home]]),
    }


def _kit_groups(
    features: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, dict[int, np.ndarray], dict[int, float]]:
    """Weighted colour clusters, merged while two centres are one kit's shades."""
    k = min(MAX_KITS, len(np.unique(features, axis=0)))
    km = KMeans(n_clusters=k, random_state=0, n_init=10).fit(
        features, sample_weight=weights
    )
    labels = km.labels_.copy()
    centres, mass = {}, {}
    for g in np.unique(labels):
        w = weights[labels == g]
        centres[int(g)] = features[labels == g].T @ w / w.sum()
        mass[int(g)] = float(w.sum())
    while len(centres) > 1:
        keys = sorted(centres)
        d, a, b = min(
            (float(np.linalg.norm(centres[a] - centres[b])), a, b)
            for i, a in enumerate(keys)
            for b in keys[i + 1 :]
        )
        if d >= KIT_MERGE_DELTA_E:
            break
        centres[a] = (centres[a] * mass[a] + centres[b] * mass[b]) / (mass[a] + mass[b])
        mass[a] += mass.pop(b)
        del centres[b]
        labels[labels == b] = a
    return labels, centres, mass
