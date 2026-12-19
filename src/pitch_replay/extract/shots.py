"""Histogram cuts and conservative surface-based wide-shot classification."""

import cv2
import numpy as np
from ..tracking import Segment
from .video import VideoReader
from .calibration import surface_mask, camera_motion


def find_segments(
    reader: VideoReader,
    cut_threshold: float = 0.5,
    min_grass: float = 0.35,
    min_len_s: float = 1.0,
    surface=None,
) -> list[Segment]:
    """``surface`` is a learned HSV range; None means green grass."""
    boundaries, grass, previous = [0], [], None
    previous_image = previous_edges = None
    for f, image in reader:
        small = cv2.resize(image, (240, 135))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        # Adjacent HSV bins must overlap: compression can move a flat pitch
        # across a bin boundary without any camera cut.
        hist = cv2.GaussianBlur(hist, (3, 3), 0.9)
        cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
        edges = cv2.Canny(small, 60, 140) > 0
        cut = False
        if previous is not None:
            colour_cut = (
                cv2.compareHist(previous, hist, cv2.HISTCMP_BHATTACHARYYA)
                > cut_threshold
            )
            kernel = np.ones((3, 3), np.uint8)
            count = int(edges.sum() + previous_edges.sum())
            matched = (
                edges & (cv2.dilate(previous_edges.astype("uint8"), kernel) > 0)
            ).sum() + (
                previous_edges & (cv2.dilate(edges.astype("uint8"), kernel) > 0)
            ).sum()
            structural = 1 - matched / max(1, count) if count else 0.0
            cut = colour_cut or structural > 0.65
            if not cut and structural > 0.35:
                motion = camera_motion(previous_image, small, surface=surface)
                cut = motion is None
                if motion is not None:
                    zoom = abs(np.linalg.det(motion[:2, :2]))
                    cut = zoom > 1.8 or zoom < 1 / 1.8
            if cut:
                boundaries.append(f)
        previous_image, previous_edges = small, edges
        previous = hist
        grass.append(float(np.mean(surface_mask(small, surface) > 0)))
    boundaries.append(reader.info.n_frames)
    return [
        Segment(
            a,
            b - 1,
            bool(
                np.median(grass[a:b]) >= min_grass
                and (b - a) / reader.info.fps >= min_len_s
            ),
        )
        for a, b in zip(boundaries, boundaries[1:])
        if a < b
    ]
