"""Assisted calibration and bidirectional surface-feature camera propagation.

Football keeps the fixed green-grass HSV range. Futsal courts vary (wood,
blue or orange resin), so their surface colour is learned from pixels inside
the calibrated pitch on confirmed keyframes.
"""

from dataclasses import dataclass, asdict
import json
from pathlib import Path
from typing import Protocol
import cv2
import numpy as np
from ..pitch import pitch_spec
from ..tracking import Segment
from .video import VideoReader
from .homography import (
    CalibrationError,
    fit_homography,
    project,
    unproject,
    visible_polygon,
)
from .pitch_model import landmarks


@dataclass
class Keyframe:
    frame: int
    points: dict[str, tuple[float, float]]
    confirmed: list[str] | None = None  # None: legacy file, all supplied points clicked

    def confirmed_points(self):
        return (
            self.points
            if self.confirmed is None
            else {n: p for n, p in self.points.items() if n in self.confirmed}
        )


@dataclass
class Calibration:
    video: str
    fps: float
    pitch_length: float
    pitch_width: float
    keyframes: list[Keyframe]
    pitch: str = "football"


def save_calibration(c: Calibration, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"format_version": 1, **asdict(c)}, indent=2) + "\n")


def load_calibration(path: Path) -> Calibration:
    try:
        data = json.loads(Path(path).read_text())
        if data.pop("format_version") != 1:
            raise ValueError("unsupported format_version")
        data["keyframes"] = [
            Keyframe(
                k["frame"],
                {n: tuple(p) for n, p in k["points"].items()},
                k.get("confirmed"),
            )
            for k in data["keyframes"]
        ]
        c = Calibration(**data)
        # Incomplete click sessions are valid files; extraction validates their fits.
        table = landmarks(c.pitch_length, c.pitch_width, c.pitch)
        for k in c.keyframes:
            for name, point in k.points.items():
                if (
                    name not in table
                    or np.asarray(point).shape != (2,)
                    or not np.isfinite(point).all()
                ):
                    raise CalibrationError(
                        f"keyframe {k.frame}: invalid landmark {name}"
                    )
        return c
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise CalibrationError(f"Invalid calibration {path}: {exc}") from exc


def validate_calibration(c):
    if not np.isfinite(c.fps) or c.fps <= 0:
        raise CalibrationError("calibration fps must be positive")
    table = landmarks(c.pitch_length, c.pitch_width, c.pitch)
    if not c.keyframes:
        raise CalibrationError("calibration has no keyframes")
    fitted = {}
    for k in c.keyframes:
        try:
            if not isinstance(k.frame, int) or k.frame < 0 or k.frame in fitted:
                raise CalibrationError("frame must be a unique nonnegative integer")
            unknown = set(k.points) - table.keys()
            if unknown:
                raise CalibrationError(
                    "unknown landmark: " + ", ".join(sorted(unknown))
                )
            points = k.confirmed_points()
            if len(points) < 4:
                raise CalibrationError("at least four confirmed landmarks required")
            fitted[k.frame] = fit_homography(
                list(points.values()), [table[n] for n in points]
            )
        except (ValueError, TypeError) as exc:
            raise CalibrationError(f"keyframe {k.frame}: {exc}") from exc
    return fitted


@dataclass
class FrameMapping:
    H: np.ndarray | None
    error_m: float
    usable: bool
    segment_id: int | None = None


class PitchMapper(Protocol):
    def map_frames(
        self, reader: VideoReader, segments: list[Segment]
    ) -> list[FrameMapping]: ...


def pitch_grid(length=105.0, width=68.0):
    return np.array(
        [
            (x, y)
            for x in np.linspace(-length * 0.45, length * 0.45, 6)
            for y in np.linspace(-width * 0.45, width * 0.45, 4)
        ],
        np.float32,
    )


GRASS_HSV = ((25, 35, 25), (95, 255, 255))


def grass_mask(image):
    return surface_mask(image)


def surface_mask(image, surface=None):
    """Playing-surface pixels; ``surface`` is a learned (low, high) HSV range."""
    lo, hi = GRASS_HSV if surface is None else surface
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))


def learn_surface(samples, length, width):
    """Robust HSV range of the pitch area in (image, H image->pitch) samples.

    Players and painted lines of other sports are a minority of the pitch
    area, so per-channel 5th-95th percentiles, slightly widened, describe the
    floor. Returns None when no sample shows enough of the pitch.
    """
    pixels = []
    for image, H in samples:
        h, w = image.shape[:2]
        # Clip the pitch polygon to the image in pitch space, so a corner behind
        # the camera cannot invert the projected polygon.
        polygon = visible_polygon(H, w, h, length, width)
        if polygon is None:
            continue
        image_polygon = unproject(H, polygon)
        if not np.isfinite(image_polygon).all():
            continue
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.round(image_polygon).astype(np.int32)], 255)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        chosen = hsv[mask > 0]
        if len(chosen) > 20000:
            chosen = chosen[:: len(chosen) // 20000]
        pixels.append(chosen)
    if not pixels or sum(map(len, pixels)) < 500:
        return None
    data = np.concatenate(pixels).astype(float)
    lo = np.percentile(data, 5, axis=0) - (4, 25, 35)
    hi = np.percentile(data, 95, axis=0) + (4, 25, 35)
    lo = np.clip(lo, 0, (179, 255, 255)).round().astype(int)
    hi = np.clip(hi, 0, (179, 255, 255)).round().astype(int)
    return (tuple(map(int, lo)), tuple(map(int, hi)))


def camera_motion(previous, current, boxes=None, surface=None):
    """Pixels in previous -> pixels in current; None if tracking is untrustworthy."""
    scale = min(1.0, 960 / previous.shape[1])
    a = cv2.resize(previous, None, fx=scale, fy=scale) if scale != 1 else previous
    b = cv2.resize(current, (a.shape[1], a.shape[0]))
    mask = surface_mask(a, surface)
    # Include line edges embedded in the grass while excluding stands/graphics.
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    if boxes is not None:
        for box in boxes:
            x1, y1, x2, y2 = (np.asarray(box) * scale).astype(int)
            cv2.rectangle(
                mask, (max(0, x1 - 4), max(0, y1 - 4)), (x2 + 4, y2 + 4), 0, -1
            )
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    pts = cv2.goodFeaturesToTrack(ga, 800, 0.005, 7, mask=mask)
    if pts is None or len(pts) < 8:
        return None
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(
        ga, gb, pts, None, winSize=(25, 25), maxLevel=3
    )
    if nxt is None:
        return None
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(
        gb, ga, nxt, None, winSize=(25, 25), maxLevel=3
    )
    if back is None:
        return None
    good = (
        ok.ravel().astype(bool)
        & ok2.ravel().astype(bool)
        & (np.linalg.norm(back - pts, axis=2).ravel() < 1.5)
    )
    if good.sum() < 8:
        return None
    A, inliers = cv2.findHomography(
        pts[good] / scale, nxt[good] / scale, cv2.RANSAC, 3 / scale
    )
    if (
        A is None
        or inliers.sum() < 8
        or not np.isfinite(A).all()
        or abs(np.linalg.det(A)) < 1e-9
    ):
        return None
    return A / A[2, 2]


class KeyframeFlowMapper:
    def __init__(
        self,
        calibration: Calibration,
        max_gap_s: float = 8.0,
        max_extrapolate_s: float = 3.0,
        max_error_m: float | None = None,
        surface=None,
    ):
        if max_error_m is None:
            max_error_m = pitch_spec(calibration.pitch).max_calibration_error_m
        self.calibration = calibration
        self.surface = surface
        self.max_gap_s, self.max_extrapolate_s, self.max_error_m = (
            max_gap_s,
            max_extrapolate_s,
            max_error_m,
        )
        self._fits = validate_calibration(calibration)
        for frame, fit in self._fits.items():
            if not np.isnan(fit.residual_m) and (
                not np.isfinite(fit.residual_m) or fit.residual_m > max_error_m
            ):
                raise CalibrationError(
                    f"keyframe {frame}: leave-one-out error {fit.residual_m:.3f} m exceeds {max_error_m:g} m"
                )
        self.boxes = None  # pipeline may supply people boxes for the feature mask

    def learn_surface(self, video_path, max_samples: int = 8):
        """Learn a non-grass surface colour from fitted keyframes (source frames)."""
        if self.calibration.pitch == "football" or self.surface is not None:
            return self.surface
        from .video import VideoReader

        frames = sorted(self._fits)
        step = max(1, len(frames) // max_samples)
        samples = []
        with VideoReader(video_path) as reader:
            for frame in frames[::step][:max_samples]:
                if 0 <= frame < reader.info.n_frames:
                    samples.append((reader.read(frame), self._fits[frame].H))
        self.surface = learn_surface(
            samples, self.calibration.pitch_length, self.calibration.pitch_width
        )
        return self.surface

    def map_frames(
        self, reader: VideoReader, segments: list[Segment]
    ) -> list[FrameMapping]:
        n, fps = reader.info.n_frames, reader.info.fps
        if not np.isclose(fps, self.calibration.fps, rtol=0.001):
            raise CalibrationError(
                f"calibration fps {self.calibration.fps:g} does not match video fps {fps:g}"
            )
        result = [FrameMapping(None, float("inf"), False) for _ in range(n)]
        for sid, s in enumerate(segments):
            anchors = sorted(f for f in self._fits if s.start_frame <= f <= s.end_frame)
            if not s.usable or not anchors:
                continue
            motion = {}
            previous = reader.read(s.start_frame)
            for f in range(s.start_frame + 1, s.end_frame + 1):
                current = reader.read(f)
                boxes = (
                    None
                    if self.boxes is None
                    else self.boxes.loc[
                        self.boxes.frame.eq(f - 1), ["x1", "y1", "x2", "y2"]
                    ].to_numpy()
                )
                motion[f] = (
                    camera_motion(previous, current, boxes)
                    if self.surface is None
                    else camera_motion(previous, current, boxes, self.surface)
                )
                previous = current
            for f in range(s.start_frame, s.end_frame + 1):
                if f in self._fits:
                    fit = self._fits[f]
                    result[f] = FrameMapping(fit.H, fit.residual_m, True, sid)
                    continue
                left = max((k for k in anchors if k < f), default=None)
                right = min((k for k in anchors if k > f), default=None)
                if (
                    left is not None
                    and right is not None
                    and (right - left) / fps > self.max_gap_s
                ):
                    continue
                nearest = min(anchors, key=lambda k: abs(f - k))
                if (left is None or right is None) and abs(
                    f - nearest
                ) / fps > self.max_extrapolate_s:
                    continue
                candidates = {}
                for anchor in (left, right):
                    if anchor is None:
                        continue
                    H = self._fits[anchor].H.copy()
                    for edge in (
                        range(anchor + 1, f + 1) if anchor < f else range(anchor, f, -1)
                    ):
                        A = motion[edge]
                        if A is None:
                            break
                        H = H @ (np.linalg.inv(A) if anchor < f else A)
                    else:
                        candidates[anchor] = H / H[2, 2]
                both = left is not None and right is not None
                t = (f - left) / (right - left) if both else None
                # A failed/distant opposite chain must not erase a nearby trusted
                # anchor's estimate. Its uncertainty is unknown, never zero.
                near = (
                    both
                    and min(t, 1 - t) <= 0.15
                    and abs(f - nearest) / fps <= self.max_extrapolate_s
                )
                if not both or len(candidates) < 2:
                    if nearest in candidates and (not both or near):
                        result[f] = FrameMapping(
                            candidates[nearest], float("nan"), True, sid
                        )
                    continue
                a, b = candidates[left], candidates[right]
                # Compare the SAME visible image pixels. Full-pitch samples can
                # be far outside a broadcast image and magnify irrelevant drift.
                xs, ys = np.meshgrid(
                    np.linspace(0, reader.info.width - 1, 12),
                    np.linspace(0, reader.info.height - 1, 9),
                )
                pixels = np.column_stack((xs.ravel(), ys.ravel()))
                pa, pb = project(a, pixels), project(b, pixels)
                length, width = (
                    self.calibration.pitch_length,
                    self.calibration.pitch_width,
                )
                ok = (
                    np.isfinite(pa).all(axis=1)
                    & np.isfinite(pb).all(axis=1)
                    & (np.abs(pa[:, 0]) <= length / 2)
                    & (np.abs(pa[:, 1]) <= width / 2)
                    & (np.abs(pb[:, 0]) <= length / 2)
                    & (np.abs(pb[:, 1]) <= width / 2)
                )
                if ok.sum() < 4:
                    continue
                closure = float(np.median(np.linalg.norm(pa[ok] - pb[ok], axis=1)))
                residuals = [self._fits[k].residual_m for k in (left, right)]
                flow_error = closure * 4 * t * (1 - t)
                error = (
                    flow_error + max(residuals)
                    if np.isfinite(residuals).all()
                    else float("nan")
                )
                # Unknown click uncertainty never disables a known flow gate.
                if (
                    not np.isfinite(flow_error)
                    or flow_error > self.max_error_m
                    or (np.isfinite(error) and error > self.max_error_m)
                ):
                    if near:
                        result[f] = FrameMapping(
                            candidates[nearest], float("nan"), True, sid
                        )
                    continue
                # Blend in pitch coordinates over the visible area, avoiding
                # extrapolation of either fit to unseen parts of the field.
                blended, _ = cv2.findHomography(
                    pixels[ok], (1 - t) * pa[ok] + t * pb[ok], 0
                )
                if blended is not None and np.isfinite(blended).all():
                    result[f] = FrameMapping(blended / blended[2, 2], error, True, sid)
        return result
