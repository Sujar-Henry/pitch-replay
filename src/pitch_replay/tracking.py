"""The versioned on-disk contract between tracking producers and consumers."""

from dataclasses import asdict, dataclass, field
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .pitch import PITCH_KINDS

ROLES = ("home", "away", "referee", "ball", "unknown")
FORMAT_VERSION = 1
DEFAULT_TEAM_COLOURS = {"home": "#E63946", "away": "#2A6FDB"}
FRAME_COLUMNS = {
    "frame": "int32",
    "t": "float64",
    "track_id": "int32",
    "role": "string",
    "x": "float32",
    "y": "float32",
    "observed": "bool",
    "confidence": "float32",
}


class TrackingFormatError(ValueError):
    """A clip does not conform to the tracking contract."""


def cache_dir() -> Path:
    """One cache root for raw downloads and converted clips, independent of cwd."""
    override = os.environ.get("PITCH_REPLAY_CACHE")
    return (
        Path(override).expanduser().resolve()
        if override
        else Path.home() / ".cache" / "pitch-replay"
    )


def frame_range(
    n_frames: int | None, fps: float, start_s: float = 0.0, end_s: float | None = None
) -> tuple[int, int | None]:
    """Start-inclusive, end-exclusive frame bounds; None means no known end."""
    if (
        not math.isfinite(start_s)
        or start_s < 0
        or (end_s is not None and (not math.isfinite(end_s) or end_s < start_s))
    ):
        raise ValueError("invalid time window")
    first = math.ceil(start_s * fps - 1e-7)
    stop = math.ceil(end_s * fps - 1e-7) if end_s is not None else n_frames
    if n_frames is not None:
        first = min(first, n_frames)
        stop = min(stop, n_frames)
    return first, stop


@dataclass(frozen=True)
class Segment:
    start_frame: int
    end_frame: int
    usable: bool
    reason: str | None = None


@dataclass(frozen=True)
class TeamMeta:
    name: str
    colour: str


@dataclass
class MatchMeta:
    fps: float
    home: TeamMeta
    away: TeamMeta
    source: str
    n_frames: int
    segments: list[Segment]
    pitch_length: float = 105.0
    pitch_width: float = 68.0
    format_version: int = FORMAT_VERSION
    source_video: str | None = None
    video_start_s: float = 0.0
    home_attacks: str | None = None
    pitch: str = "football"


def validate_frames(frames: pd.DataFrame, meta: MatchMeta) -> pd.DataFrame:
    if meta.home_attacks not in (None, "left", "right"):
        raise TrackingFormatError("home_attacks must be left, right or null")
    if meta.format_version != FORMAT_VERSION:
        raise TrackingFormatError(f"unsupported format_version: {meta.format_version}")
    if meta.pitch not in PITCH_KINDS:
        raise TrackingFormatError("pitch must be " + " or ".join(PITCH_KINDS))
    if not np.isfinite(meta.fps) or meta.fps <= 0 or meta.n_frames < 0:
        raise TrackingFormatError("fps must be positive and n_frames nonnegative")
    if not all(np.isfinite(v) and v > 0 for v in (meta.pitch_length, meta.pitch_width)):
        raise TrackingFormatError("pitch dimensions must be positive")
    for segment in meta.segments:
        if segment.reason not in (None, "shot", "mapping"):
            raise TrackingFormatError("segment reason must be shot, mapping or null")
        if not (0 <= segment.start_frame <= segment.end_frame < meta.n_frames):
            raise TrackingFormatError(
                "segment bounds must satisfy 0 <= start <= end < n_frames"
            )
    for team in (meta.home, meta.away):
        if not isinstance(team.colour, str) or not re.fullmatch(
            r"#[0-9A-Fa-f]{6}", team.colour
        ):
            raise TrackingFormatError("team colour must be #RRGGBB")
    missing = set(FRAME_COLUMNS) - set(frames.columns)
    if missing:
        raise TrackingFormatError(f"missing columns: {', '.join(sorted(missing))}")
    for column in ("frame", "track_id"):
        try:
            values = pd.to_numeric(frames[column], errors="raise")
            valid = (
                values.notna().all()
                and values.between(-(2**31), 2**31 - 1).all()
                and values.mod(1).eq(0).all()
            )
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            raise TrackingFormatError(f"{column} must contain non-null int32 integers")
    if frames.observed.isna().any() or not frames.observed.isin([True, False]).all():
        raise TrackingFormatError(
            "observed must contain boolean values (or 0/1), with no nulls"
        )
    try:
        result = frames.loc[:, list(FRAME_COLUMNS)].astype(FRAME_COLUMNS).copy()
    except (ValueError, TypeError, OverflowError) as exc:
        raise TrackingFormatError(f"invalid column values: {exc}") from exc
    if not result.role.isin(ROLES).all():
        raise TrackingFormatError("role must be one of " + ", ".join(ROLES))
    if not np.isfinite(result[["x", "y"]].to_numpy()).all():
        raise TrackingFormatError("x and y must be finite")
    if result.duplicated(["frame", "track_id"]).any():
        raise TrackingFormatError("duplicate (frame, track_id)")
    if not result.frame.between(0, meta.n_frames - 1).all():
        raise TrackingFormatError("frame outside clip bounds")
    return result.sort_values(["frame", "track_id"]).reset_index(drop=True)


def validate_view(view: pd.DataFrame, meta: MatchMeta) -> pd.DataFrame:
    """Validate a convex camera footprint; winding may be clockwise or reverse."""
    if not {"frame", "polygon"} <= set(view.columns):
        raise TrackingFormatError("view requires frame and polygon columns")
    result = view[["frame", "polygon"]].copy()
    try:
        f = pd.to_numeric(result.frame, errors="raise")
        if (
            f.isna().any()
            or not f.mod(1).eq(0).all()
            or not f.between(0, meta.n_frames - 1).all()
            or f.duplicated().any()
        ):
            raise ValueError("view frame outside bounds or duplicate")
        result["frame"] = f.astype("int32")
        polygons = []
        for values in result.polygon:
            a = np.asarray(values, dtype=float)
            if a.ndim != 1 or len(a) % 2 or not 6 <= len(a) <= 16:
                raise ValueError("polygon needs 3 to 8 vertices")
            a = a.reshape(-1, 2)
            if (
                not np.isfinite(a).all()
                or (
                    np.abs(a)
                    > [meta.pitch_length / 2 + 0.01, meta.pitch_width / 2 + 0.01]
                ).any()
            ):
                raise ValueError("polygon coordinates outside pitch or nonfinite")
            # Every other vertex must lie on the same side of every edge.
            e = np.roll(a, -1, axis=0) - a
            d = a[None, :, :] - a[:, None, :]
            cross = e[:, None, 0] * d[:, :, 1] - e[:, None, 1] * d[:, :, 0]
            area = np.sum(
                a[:, 0] * np.roll(a[:, 1], -1) - a[:, 1] * np.roll(a[:, 0], -1)
            )
            if (
                abs(area) < 1e-8
                or len(np.unique(a, axis=0)) != len(a)
                or not ((cross >= -1e-7).all() or (cross <= 1e-7).all())
            ):
                raise ValueError("polygon must be convex and nondegenerate")
            polygons.append(a.astype("float32").ravel())
        result["polygon"] = polygons
    except (TypeError, ValueError, OverflowError) as exc:
        raise TrackingFormatError(f"invalid view polygon/frame: {exc}") from exc
    return result.sort_values("frame").reset_index(drop=True)


@dataclass(eq=False)
class Clip:
    """Validated clip. Treat frames as immutable; build a new Clip after edits."""

    meta: MatchMeta
    frames: pd.DataFrame
    view: pd.DataFrame | None = None
    _folder: Path | None = field(default=None, init=False, repr=False)
    _index: dict = field(init=False, repr=False)
    _empty: pd.DataFrame = field(init=False, repr=False)
    _usable: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.frames = validate_frames(self.frames, self.meta)
        if self.view is not None:
            self.view = validate_view(self.view, self.meta)
        self._view_index = (
            {} if self.view is None else dict(zip(self.view.frame, self.view.polygon))
        )
        self._index = {}
        for key, indices in self.frames.groupby("frame", sort=False).indices.items():
            self._index[int(key)] = slice(int(indices[0]), int(indices[-1]) + 1)
        self._empty = self.frames.iloc[:0]
        self._usable = np.ones(self.meta.n_frames, dtype=bool)
        for segment in self.meta.segments:
            if not segment.usable:
                self._usable[max(0, segment.start_frame) : segment.end_frame + 1] = (
                    False
                )

    @property
    def duration(self) -> float:
        return self.meta.n_frames / self.meta.fps

    def at(self, frame: int) -> pd.DataFrame:
        index = self._index.get(frame)
        return self._empty if index is None else self.frames.iloc[index]

    def visible_polygon(self, frame: int) -> np.ndarray | None:
        if not 0 <= frame < self.meta.n_frames:
            return None
        if self.view is None:
            if self.meta.source_video is not None:
                return None
            l, w = self.meta.pitch_length / 2, self.meta.pitch_width / 2
            return np.array([[-l, -w], [l, -w], [l, w], [-l, w]])
        polygon = self._view_index.get(frame)
        return None if polygon is None else np.asarray(polygon).reshape(-1, 2)

    def usable(self, frame: int) -> bool:
        return 0 <= frame < self.meta.n_frames and bool(self._usable[frame])


def save_clip(clip: Clip, folder: Path) -> None:
    folder = Path(folder)
    frames = validate_frames(clip.frames, clip.meta)
    view = None if clip.view is None else validate_view(clip.view, clip.meta)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "match.json").write_text(json.dumps(asdict(clip.meta), indent=2) + "\n")
    frames.to_parquet(folder / "frames.parquet", index=False)
    if view is None:
        (folder / "view.parquet").unlink(missing_ok=True)
    else:
        view.to_parquet(folder / "view.parquet", index=False)
    clip._folder = folder.resolve()


def load_clip(folder: Path) -> Clip:
    folder = Path(folder)
    try:
        data = json.loads((folder / "match.json").read_text())
        if not isinstance(data, dict):
            raise TrackingFormatError("match.json must contain a metadata object")
        if data.get("format_version") != FORMAT_VERSION:
            raise TrackingFormatError(
                f"unsupported format_version: {data.get('format_version')}"
            )
        data["home"] = TeamMeta(**data["home"])
        data["away"] = TeamMeta(**data["away"])
        data["segments"] = [Segment(**s) for s in data["segments"]]
        clip = Clip(
            MatchMeta(**data),
            pd.read_parquet(folder / "frames.parquet"),
            pd.read_parquet(folder / "view.parquet")
            if (folder / "view.parquet").exists()
            else None,
        )
        clip._folder = folder.resolve()
        return clip
    except TrackingFormatError:
        raise
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise TrackingFormatError(f"invalid clip: {exc}") from exc
