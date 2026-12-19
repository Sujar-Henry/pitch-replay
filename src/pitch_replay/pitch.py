"""Regulation markings and sport-specific thresholds for each supported pitch kind.

Everything that depends on whether a clip is 11-a-side football or futsal reads
its numbers from a ``PitchSpec`` instead of hard-coding football markings.
Coordinates follow the tracking contract: metres, origin at the centre spot.
"""

import math
from dataclasses import dataclass

PITCH_KINDS = ("football", "futsal")


@dataclass(frozen=True)
class PitchSpec:
    kind: str
    default_length: float
    default_width: float
    min_length: float
    min_width: float
    centre_radius: float
    penalty_spot_m: float
    second_penalty_spot_m: float | None
    goal_half_width: float
    sprint_threshold_mps: float
    referee_goal_distance_m: float
    max_calibration_error_m: float
    # Statistics filters. The defaults keep football's historical behaviour.
    possession_radius_m: float = 2.5
    min_possession_s: float = 0.0
    min_pass_distance_m: float = 0.0
    max_controlled_ball_mps: float = math.inf
    max_player_speed_mps: float = 12.0

    def check_size(self, length: float, width: float) -> None:
        if (
            not math.isfinite(length + width)
            or length < self.min_length
            or width < self.min_width
        ):
            raise ValueError(f"pitch too small for {self.kind} regulation markings")

    def spot_distances(self) -> tuple[float, ...]:
        """Marked spots, as distances from the goal line along the centre line."""
        return tuple(d for d in (self.penalty_spot_m, self.second_penalty_spot_m) if d)

    def in_penalty_area(self, depth: float, y: float) -> bool:
        """Whether a point ``depth`` metres in front of its goal line is in the area."""
        if depth < 0:
            return False
        if self.kind == "futsal":
            # Two 6 m quarter circles centred on the outside of each post,
            # joined by a straight line parallel to the goal line.
            post = FUTSAL_POST_Y
            if abs(y) <= post:
                return depth <= FUTSAL_AREA_RADIUS
            return math.hypot(depth, abs(y) - post) <= FUTSAL_AREA_RADIUS
        return depth <= 16.5 and abs(y) <= 20.16


# FIFA Futsal Laws: 3 m between the inside of the posts, 8 cm posts, 6 m arcs.
FUTSAL_POST_Y = 1.5 + 0.08
FUTSAL_AREA_RADIUS = 6.0

SPECS = {
    "football": PitchSpec(
        kind="football",
        default_length=105.0,
        default_width=68.0,
        min_length=40.0,
        min_width=41.0,
        centre_radius=9.15,
        penalty_spot_m=11.0,
        second_penalty_spot_m=None,
        goal_half_width=3.66,
        sprint_threshold_mps=7.0,
        referee_goal_distance_m=25.0,
        max_calibration_error_m=3.0,
    ),
    # Futsal: 40 x 20 m default (Laws allow 25-42 x 16-25 m). Sprint uses the
    # common futsal time-motion threshold of 18 km/h; the referee band scales the
    # football rule (outliers well clear of either penalty area) to the court.
    "futsal": PitchSpec(
        kind="futsal",
        default_length=40.0,
        default_width=20.0,
        min_length=25.0,
        min_width=16.0,
        centre_radius=3.0,
        penalty_spot_m=6.0,
        second_penalty_spot_m=10.0,
        goal_half_width=1.5,
        sprint_threshold_mps=5.0,
        referee_goal_distance_m=9.0,
        max_calibration_error_m=1.5,
        # Close control on a small court: the ball must be within 1.5 m, held
        # for 0.3 s and slow enough to be controlled, so a ball rolling past or
        # flickering between nearby players does not change owner. A pass must
        # move the ball between two players at least 2 m apart.
        possession_radius_m=1.5,
        min_possession_s=0.3,
        min_pass_distance_m=2.0,
        max_controlled_ball_mps=10.0,
        # Above any futsal sprint: faster steps are identity switches or jitter.
        max_player_speed_mps=9.0,
    ),
}


def pitch_spec(kind: str = "football") -> PitchSpec:
    try:
        return SPECS[kind]
    except KeyError:
        raise ValueError(
            f"pitch must be one of {', '.join(PITCH_KINDS)}, not {kind!r}"
        ) from None
