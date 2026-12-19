import cv2
import numpy as np
import pandas as pd
from pitch_replay.extract.teams import (
    assign_roles,
    identity_switches,
    split_parts,
    track_colours,
)
from pitch_replay.extract.video import VideoReader
from pitch_replay.synthetic import synthetic_clip
from synthetic_broadcast import make_broadcast
from pitch_replay.tracking import DEFAULT_TEAM_COLOURS


def lab(rgb):
    return cv2.cvtColor(np.array([[rgb]], np.float32) / 255, cv2.COLOR_RGB2LAB)[0, 0]


def squads(extra=None):
    colours = pd.DataFrame(
        [(i, *lab((230, 57, 70) if i < 11 else (42, 111, 219))) for i in range(1, 21)],
        columns=["track_id", "L", "a", "b"],
    )
    positions = pd.DataFrame(
        [(0, i, -25 if i < 11 else 25, 0) for i in range(1, 21)],
        columns=["frame", "track_id", "x", "y"],
    )
    if extra:
        colour, x = extra
        colours.loc[len(colours)] = [21, *lab(colour)]
        positions.loc[len(positions)] = [0, 21, x, 0]
    return colours, positions


def test_two_kits_split_cleanly():
    c, p = squads()
    c[["L", "a", "b"]] += np.random.default_rng(0).normal(0, 1.5, (len(c), 3))
    roles, meta = assign_roles(c, p)
    assert not roles.role.eq("referee").any()
    r = roles.set_index("track_id").role
    assert r.loc[1:10].eq("home").all() and r.loc[11:20].eq("away").all()
    assert (
        meta["home_colour"].startswith("#")
        and meta["home_colour"] != meta["away_colour"]
    )


def test_referee_outlier_in_midfield():
    c, p = squads(((255, 220, 30), 0))
    r, _ = assign_roles(c, p)
    assert r.set_index("track_id").role.loc[21] == "referee"


def test_goalkeeper_outlier_joins_side_team():
    c, p = squads(((255, 220, 30), -48))
    r, _ = assign_roles(c, p)
    assert r.set_index("track_id").role.loc[21] == "home"


def test_off_pitch_tracks_dropped():
    c, p = squads()
    p.loc[p.track_id == 1, "y"] = 37
    r, _ = assign_roles(c, p)
    assert 1 not in r.track_id.values


def test_similar_kits_fall_back_to_unknown():
    c, p = squads()
    c[["L", "a", "b"]] = [50, 2, 3]
    r, m = assign_roles(c, p)
    assert r.role.eq("unknown").all()
    assert m == {
        "home_colour": DEFAULT_TEAM_COLOURS["home"],
        "away_colour": DEFAULT_TEAM_COLOURS["away"],
    }


def test_fewer_than_six_tracks_unknown():
    c, p = squads()
    r, _ = assign_roles(c.iloc[:5], p[p.track_id <= 5])
    assert r.role.eq("unknown").all()


def test_detector_class_overrides_colour():
    c, p = squads()
    p["cls"] = "person"
    p.loc[p.track_id == 1, "cls"] = "referee"
    p.loc[p.track_id == 20, "cls"] = "goalkeeper"
    r, _ = assign_roles(c, p)
    r = r.set_index("track_id").role
    assert r[1] == "referee" and r[20] == "away"


def test_track_colours_ignore_grass(tmp_path):
    path = tmp_path / "fake.mp4"
    _, b = make_broadcast(synthetic_clip(1, 10), path)
    # Box width includes grass; torso extraction and masking should retain the kit.
    b["x1"] -= 6
    b["x2"] += 6
    with VideoReader(path) as reader:
        c = track_colours(b, reader)
    for r in c.itertuples():
        expected = lab(
            (230, 57, 70)
            if r.track_id <= 11
            else (42, 111, 219)
            if r.track_id <= 22
            else (247, 201, 72)
            if r.track_id == 23
            else (255, 255, 255)
        )
        assert np.linalg.norm(np.array([r.L, r.a, r.b]) - expected) < 15


def test_identical_player_kits_with_special_kits_unknown():
    c, p = squads()
    c[["L", "a", "b"]] = [50, 60, 30]
    for tid, x in [(21, -48), (22, 0)]:
        c.loc[len(c)] = [tid, 10, 0, 0]
        p.loc[len(p)] = [0, tid, x, 0]
    r, _ = assign_roles(c, p)
    assert r.role.eq("unknown").all()


def test_sideline_tracks_and_majority_outside_are_dropped():
    c, p = squads()
    p = p.astype({"x": float, "y": float})
    p.loc[p.track_id == 1, "y"] = 34.6
    p.loc[p.track_id == 2, "x"] = 53.1
    # Median x/y inside on opposite sides; most observations outside.
    p = p[p.track_id != 3]
    extra = pd.DataFrame(
        [(f, 3, x, y) for f, x, y in [(0, 54, 0), (1, 0, 36), (2, -54, 0), (3, 0, 0)]],
        columns=p.columns,
    )
    p = pd.concat([p, extra])
    roles, _ = assign_roles(c, p)
    assert set(roles.track_id).isdisjoint({1, 2, 3})


def test_colour_sampling_is_one_sequential_pass(tmp_path):
    path = tmp_path / "fake.mp4"
    _, boxes = make_broadcast(synthetic_clip(2, 10), path)

    class SequentialReader:
        def __init__(self, r):
            self.r = r
            self.seen = []

        def __iter__(self):
            for f, im in self.r:
                self.seen.append(f)
                yield f, im

        def read(self, f):
            raise AssertionError("random seek during colour sampling")

    with VideoReader(path) as r:
        reader = SequentialReader(r)
        assert not track_colours(boxes, reader, samples_per_track=3).empty
        assert reader.seen == list(range(20))


def _bench(kits):
    """Tracks as (track_id, rgb, x, y, frames): one position row per frame."""
    colours = pd.DataFrame(
        [(t, *lab(rgb)) for t, rgb, *_ in kits], columns=["track_id", "L", "a", "b"]
    )
    positions = pd.DataFrame(
        [(f, t, x, y) for t, _, x, y, n in kits for f in range(n)],
        columns=["frame", "track_id", "x", "y"],
    )
    return colours, positions


WHITE, BLUE, RED, GREEN, BLACK = (
    (235, 235, 235),
    (40, 80, 200),
    (220, 30, 40),
    (40, 200, 60),
    (25, 25, 25),
)


def test_two_referees_and_bench_kits_on_a_futsal_court():
    kits = [(t, WHITE, -5 + t, 1, 300) for t in range(1, 5)]
    kits += [(t, BLUE, 2 + t, -1, 300) for t in range(5, 9)]
    kits += [(9, RED, 0, -9, 250), (10, RED, 1, 9, 200)]
    kits += [(11, GREEN, 4, 8, 120), (12, BLACK, -6, 9, 80), (13, BLACK, -7, 9, 60)]
    c, p = _bench(kits)
    r, meta = assign_roles(c, p, 40, 20, 9)
    r = r.set_index("track_id").role
    assert r.loc[1:4].eq("home").all() and r.loc[5:8].eq("away").all()
    assert r.loc[9:10].eq("referee").all()
    assert r.loc[11:13].eq("unknown").all()
    assert meta["home_colour"] != meta["away_colour"]


def test_second_team_counted_by_frames_not_tracks():
    # Two long white tracks against five blue fragments, plus a referee and
    # a coach: whites are a team although they are only two tracks.
    kits = [(1, WHITE, 3, 0, 900), (2, WHITE, -1, 0, 900)]
    kits += [(t, BLUE, -4, -2 + t / 2, 300) for t in range(3, 8)]
    kits += [(8, RED, 0, -9, 900), (9, GREEN, 5, 9, 400)]
    c, p = _bench(kits)
    r, _ = assign_roles(c, p, 40, 20, 9)
    r = r.set_index("track_id").role
    assert r.loc[1:2].eq("away").all() and r.loc[3:7].eq("home").all()
    assert r[8] == "referee" and r[9] == "unknown"


def test_futsal_keeper_kit_joins_its_side():
    kits = [(t, WHITE, -8 + t, 1, 300) for t in range(1, 5)]
    kits += [(t, BLUE, 2 + t, -1, 300) for t in range(5, 9)]
    kits += [(9, GREEN, -18, 0, 300), (10, RED, 0, -9, 300)]
    c, p = _bench(kits)
    r, _ = assign_roles(c, p, 40, 20, 9)
    r = r.set_index("track_id").role
    assert r[9] == "home" and r[10] == "referee"


def test_track_colours_keep_white_kit_on_a_learned_floor(tmp_path):
    # A pale wooden floor whose learned range also spans light, unsaturated
    # pixels must not erase a white shirt.
    path = tmp_path / "court.mp4"
    floor = cv2.cvtColor(np.uint8([[[20, 90, 200]]]), cv2.COLOR_HSV2BGR)[0, 0]
    image = np.zeros((240, 320, 3), np.uint8)
    image[:] = floor
    image[60:180, 140:180] = (212, 222, 230)  # warm white, as under hall lights
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 240))
    for _ in range(3):
        writer.write(image)
    writer.release()
    boxes = pd.DataFrame(
        [(f, 1, 130.0, 50.0, 190.0, 190.0) for f in range(3)],
        columns=["frame", "track_id", "x1", "y1", "x2", "y2"],
    )
    surface = ((14, 0, 101), (34, 107, 245))
    with VideoReader(path) as reader:
        c = track_colours(boxes, reader, surface=surface)
    assert c.L.iloc[0] > 80


def _samples(track, colours, step=10, start=0):
    return pd.DataFrame(
        [(track, start + i * step, *c) for i, c in enumerate(colours)],
        columns=["track_id", "frame", "L", "a", "b"],
    )


def test_identity_switch_found_where_the_kit_changes():
    red, blue = lab(RED), lab(BLUE)
    noise = np.random.default_rng(0).normal(0, 2, (30, 3))
    s = _samples(7, [*(red + noise[:18]), *(blue + noise[18:])])
    switches = identity_switches(s)
    assert switches.track_id.tolist() == [7]
    assert switches.frame.tolist() == [175]  # between samples at 170 and 180


def _walk(track, x, frames):
    return pd.DataFrame(
        [(f, track, x, 400, x + 40, 520) for f in frames],
        columns=["frame", "track_id", "x1", "y1", "x2", "y2"],
    )


def test_identity_switch_needs_someone_to_swap_with():
    red, blue = lab(RED), lab(BLUE)
    noise = np.random.default_rng(0).normal(0, 2, (30, 3))
    s = _samples(7, [*(red + noise[:18]), *(blue + noise[18:])])
    frames = range(0, 300)
    # Alone, e.g. walking behind a railing: the colour change is not a swap.
    alone = pd.concat([_walk(7, 100, frames), _walk(8, 600, frames)])
    assert identity_switches(s, boxes=alone).empty
    # Another player beside track 7 at frame 176, between the samples either side.
    met = pd.concat([alone, _walk(9, 130, [176])])
    assert identity_switches(s, boxes=met).frame.tolist() == [175]
    # The same meeting long before the change does not count.
    early = pd.concat([alone, _walk(9, 130, [60])])
    assert identity_switches(s, boxes=early).empty


def test_no_switch_for_lighting_drift_flicker_or_short_runs():
    drift = _samples(1, [(30 + i, 0, -15) for i in range(30)])
    flicker = _samples(
        2, [lab(WHITE) if i % 7 else lab(BLUE) for i in range(30)]
    )  # occlusions
    short = _samples(3, [*[lab(RED)] * 12, *[lab(BLUE)] * 3])
    assert identity_switches(pd.concat([drift, flicker, short])).empty


def test_two_switches_and_part_numbers():
    white, blue, red = lab(WHITE), lab(BLUE), lab(RED)
    s = _samples(4, [*[white] * 6, *[blue] * 6, *[red] * 6])
    switches = identity_switches(s)
    assert switches.frame.tolist() == [55, 115]
    rows = pd.DataFrame({"track_id": [4, 4, 4, 4, 9], "frame": [0, 55, 114, 170, 60]})
    assert split_parts(rows, switches).tolist() == [0, 1, 1, 2, 0]
