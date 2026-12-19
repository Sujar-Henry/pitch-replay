# Tracking format, version 1

A clip is a folder containing `match.json` and `frames.parquet`. The JSON
contains `format_version` (currently 1), `fps`, `n_frames`, `source`, `home`
and `away` (each with `name` and `colour` matching `^#[0-9A-Fa-f]{6}$`), `pitch_length` and
`pitch_width` in metres, and `segments`. A segment has `start_frame`,
`end_frame` (both inclusive), and `usable`. Optional `reason` is null (default),
`"shot"`, or `"mapping"`. Unusable mapping spans display "no pitch mapping";
shot spans and old files without a reason display "camera away". Empty segments mean all frames
are usable; frames inside an unusable segment are excluded from statistics.
Frames outside listed segments remain usable. Default dimensions are 105 × 68.
Optional `pitch` is `"football"` (default, also for files without it) or
`"futsal"`. It selects the drawn markings, the goalkeeper exclusion area
(16.5 m box, or the futsal 6 m arcs) and the sprint threshold (7 m/s, or
5 m/s = 18 km/h for futsal). Extracted futsal clips are usually 40 × 20.
Every segment must satisfy `0 <= start_frame <= end_frame < n_frames`.
A zero-frame clip therefore has no segments and draws a normal empty pitch.
The duration is n_frames / fps, including frames with no objects.

The Parquet table has these columns, in order:

| Column | Type | Meaning |
| --- | --- | --- |
| frame | int32 | Zero-based frame, less than n_frames |
| t | float64 | Seconds from the start of the clip |
| track_id | int32 | Object identity within this clip |
| role | string | home, away, referee, ball or unknown |
| x | float32 | Metres along the pitch length |
| y | float32 | Metres across the pitch width |
| observed | bool | Whether the object was measured in this frame |
| confidence | float32 | Producer confidence, usually 0 to 1 |

The origin is the centre spot. Default x bounds are −52.5 to 52.5 and y
bounds are −34 to 34. **+x points right and +y points to the bottom of the
rendered pitch.** Importers convert the provider's vertical orientation:
Metrica y increases downwards; SkillCorner's upwards-positive y is inverted.
No team direction is implied. Rows sort by frame and
track_id, and each pair must be unique. Coordinates must be finite. A
zero-row table retains all columns and types. Missing frames are valid.

Unobserved rows carry the last known position. They draw as faded hollow
dots, have no label, and contribute to no speed, distance, possession,
heatmap or team hull. Never interpret carried positions as measurements.
Speed and distance also exclude missing-frame gaps and unusable segments.
Statistics describe tracks **while on screen**, not full-match performance.

`observed` accepts booleans or exact numeric 0/1; strings and nulls are
rejected. Frame and track IDs must be integral, non-null, and in int32 range
before conversion, so fractional values and overflow cannot create valid IDs.

Readers reject unsupported format versions, missing columns, invalid roles,
nonfinite coordinates, duplicate keys, out-of-range frames, invalid segment
bounds and invalid team colours with
`TrackingFormatError`. Producers should create a new `Clip` after changing
rows: its frame index is built once at construction. Incompatible future
schema changes will increment `format_version`; consumers must explicitly
support that version before loading it.

HUD possession and pass counts are running totals up to and including the
current frame; `stats.summary()` reports whole-clip totals. Possession share
uses frames with known ownership as its denominator, or shows a dash if
there are none yet. A pass changes owner between tracks on the same team,
ignoring no-owner frames between them. Futsal clips (`"pitch": "futsal"`) use
stricter ownership and pass rules, described in `docs/extract.md`. The renderer precomputes cumulative
arrays and indexes them when rendering or seeking; heatmaps remain whole-clip.

Import/export time windows use the shared `tracking.frame_range()` helper:
start-inclusive, end-exclusive, finite nonnegative seconds, `end >= start`,
clamped to available frames. `tracking.DEFAULT_TEAM_COLOURS` supplies the
home/away defaults `#E63946` and `#2A6FDB` for both importers and synthetic clips.
`tracking.cache_dir()` selects `PITCH_REPLAY_CACHE` or `~/.cache/pitch-replay`.
Raw files are scoped per provider/match; converted clip cache keys include
`pitch_replay.__version__`, an importer revision and the requested time window. Converted clips
are written in a temporary folder and renamed into the cache only when
complete. SkillCorner detection flags come from kloppy when available,
otherwise from its already cached raw feed; extrapolated data is not measured.

Extraction uses the main broadcast camera convention: the **far touchline is
at the top, y = −pitch_width/2**; the near touchline is at the bottom,
y = +pitch_width/2. Landmark names containing `top` mean far/negative y,
and `bottom` mean near/positive y. Left/right refer to the pitch diagram.

One explicit ball exception: gaps of at most 0.4 seconds bounded by trusted
ball detections in the same usable segment may be linearly interpolated.
Those rows have `observed=True` and `confidence=0.5`; they participate in
possession statistics. Longer gaps have no ball rows. Player carry-forward
is always unobserved. Image boxes, when present, contain detections only,
not these interpolated ball positions or carried player positions.

Extracted metadata may also contain `source_video` (a local path string or
null) and `video_start_s` (default 0.0), the source offset of tracking frame
zero. Old folders without them retain those defaults. Optional `boxes.parquet`
has image-space `frame, track_id, x1, y1, x2, y2`; frames are window-relative,
IDs are final stitched identities, and ball uses ID 0. It is used only for
source annotation, contains measured boxes only, and is not needed by the
viewer or statistics.


Team `colour` records the measured kit colour, not a guaranteed legible display
colour. The renderer/annotator derive matching display colours with contrast
at least 4.5:1 against both pitch stripes and team separation ΔE ≥25. Unknown
roles use muted hollow squares. No extract-only library is needed to do this.
Player cleanup drops tracks with fewer than three observed rows and carries
only tracks with at least 0.4 s of observed samples. Track-level pitch bounds
reject a median >0.5 m outside or a majority of samples outside the lines.
Ball spot suppression and stationary penalties are heuristics; interpolated
ball rows retain the explicit exception above.

Calibration files are a separate version-1 JSON contract (`video`, `fps`,
`pitch_length`, `pitch_width`, `keyframes`). Each keyframe has `frame`, `points`
and optional `confirmed`: null/missing treats all points as legacy clicks;
`[]` confirms none. Unconfirmed points are ignored for extraction. See
[calibration and error semantics](extract.md#calibration). Mapping-cache `error`
is NaN for unknown uncertainty (four-point anchors or one-sided propagation);
reports average finite estimates only and count unknown usable frames.


## Optional camera view and attacking direction

`match.json` may contain `home_attacks`: `"left"`, `"right"` or null (the old-file
default). Right means home attacks toward +x; away attacks in the opposite
direction. This describes the entire clip. Importers preserve kloppy's
orientation for the imported period when one direction represents the window;
the synthetic demo uses right and extraction defaults to unknown unless
`--home-attacks` is supplied.

Optional `view.parquet` has `frame` (int32) and `polygon` (list of float32),
where polygon is flat `x0,y0,x1,y1,...` in pitch metres. Each row is a convex,
nondegenerate polygon of 3–8 vertices, in either winding, describing the
intersection of the camera view and the pitch rectangle. Frame keys are unique
and within the clip. Coordinates must be finite and within pitch bounds plus
0.01 m tolerance. Invalid tables raise `TrackingFormatError`.

`Clip.view` is the optional table. `clip.visible_polygon(frame)` returns an
(n,2) array, or None for a missing frame in a present table. No view table
means full-pitch coverage only when `meta.source_video` is null (open tracking
data). With a source video and no view table, coverage is unknown: re-extract
the folder; control and lines are hidden until coverage exists.
Extraction always supplies a view table, including an empty one when coverage
is never known; it never silently falls back to full-pitch visibility.
The extractor clips homogeneous pitch coordinates against the camera's
positive-w and four image-boundary half-planes, so a horizon inside the image
is supported. Results are stage-cached and published with the tracking bundle.

New measurements require observed home/away rows in usable frames. Shape
requires four players after the documented keeper rule; control requires three
per team. Defensive lines require known directions and, for camera-view tables,
visibility five metres behind the deepest remaining player at both touchlines
(0.5 m inside the lines), rather than only at that player's y coordinate.
Typical broadcast views often fail this conservative test.
Direction inference checks every 10-second window with at least 25 valid
frames; a sign conflict or median separation below 3 m makes direction unknown.
Inferred line labels have an asterisk and both HUDs identify inferred direction.
Summary `frames_measured` counts shape frames; `line_frames` and `space_frames`
count their respective measurements independently. Current-frame
measurements are cached in `stats.position_series(clip)`; create a new Clip
after changing its frames or view. Smoothed speed requires a complete centred
window and does not bridge gaps. See the README for limits and sprint semantics.
