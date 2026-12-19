# Extract a broadcast clip

Bring your own clip and check its terms. No footage, fetched-video script,
model weights or third-party frames ship here. Keep private outputs in ignored
`build/`. Start with a continuous main-camera wide shot.

```sh
uv pip install ".[dev,extract]"
uv run --no-editable --extra extract pitch-replay calibrate YOUR_CLIP.mp4 -o build/calibration.json --every 4
uv run --no-editable --extra extract pitch-replay extract YOUR_CLIP.mp4 -o build/tracking --calibration build/calibration.json
uv run --no-editable pitch-replay view build/tracking
uv run --no-editable pitch-replay stats build/tracking
uv run --no-editable --extra extract pitch-replay render build/tracking -o build/side.mp4 --side-by-side
```

Python 3.12 is tested. `uv run --extra extract` retains the optional runtime;
`--no-editable` also works on Macs that hide editable `.pth` files.

## Calibration

Click a landmark in the diagram, then its pixel in the image. The active
landmark is highlighted. Tab and automatic advance skip aliases. Use points
spread across the visible pitch: at least four must form a basis with no three
collinear in either image or pitch space. Ill-conditioned and reflected fits
are rejected. **Top/far is negative y; bottom/near is positive y.** Left/right
refer to the diagram, not a fixture's home team. Regulation markings retain
their dimensions on a resized pitch.

Use five or more independent landmarks for an error estimate. Four-point fits
have unknown error, displayed as such. Redundant fits need at least five
RANSAC inliers and 70% inliers. Error is the root mean square leave-one-out
prediction distance over **all** confirmed landmarks, including outliers.
Keyframes exceeding `max_error_m` (default 3 m) are refused by frame number.
A consistent mislabelling can still fit geometrically: visually check the
projected template against multiple pitch lines. Residuals and flow disagreement
are diagnostics, not independently established ground-truth accuracy.

The resizable 1360×820 window letterboxes the image. Scroll zooms at the cursor,
middle-drag pans, and a cursor loupe helps precise placement. Placed points have
short labels; the keyframe strip shows empty, pre-placed, fitted, or rejected
states, with the current keyframe number and residual/reason above it. Frames
are decoded once per selection; fits are cached until edits and the loop is
capped at 30 fps.

| Key | Action |
| --- | --- |
| Tab | Next canonical landmark |
| Left / Right | Previous / next keyframe |
| Shift + arrows | Nudge selected point one source pixel and confirm it |
| Enter | Explicitly confirm all points on the displayed keyframe |
| Backspace | Undo the last placement/edit on this keyframe |
| `[` / `]` | Preview previous / next source frame |
| A | Add a keyframe at the previewed frame (clicking also adds it) |
| Delete | Remove an uncalibratable keyframe; one is always retained |
| S / Esc | Save / save and quit |

Flow pre-placement is a suggestion: **blue hollow** points are unconfirmed;
**yellow filled** points are confirmed. Clicking or nudging confirms one;
Enter confirms the keyframe. Merely pressing Right never confirms anything.
Extraction ignores unconfirmed points and rejects incomplete keyframes by
number. Sessions, including incomplete ones, can be saved and resumed. Version
1 calibration JSON adds optional `confirmed: [landmark_name, ...]` per keyframe;
`[]` confirms none. Missing/null means all supplied points were clicked, for
compatibility with old files. Old files cannot recover missing click provenance;
recheck old propagated calibrations in the tool.

`calibrate --start S --end S` keeps source-frame numbering and preserves points
outside the edit window. `extract --start S --end S` retains the nearest anchor
on each side of that window, discovers intervening cuts, and writes local frame
numbers. It checks calibration/video FPS before segmentation or detection and
reports both values on mismatch. No propagation or track identity crosses cuts.

Optical flow uses grass features and excludes people boxes. Between anchors,
both estimates are compared at a grid of **visible image pixels on the pitch**;
uncertainty is disagreement × `4t(1−t)` plus the larger anchor residual. The
mapping blends over that area. Near an anchor (within 15% of the interval and
the extrapolation limit), a failed or high-error opposite chain falls back to
the nearby one-sided mapping with **unknown (NaN) error**. Other one-sided
frames also have unknown error. Unknown anchor residuals remain unknown in
interpolation. Limits default to 8 s between anchors, 3 s extrapolation and 3 m
estimated error. No rows are produced without a trusted mapping. Unusable
segments distinguish `reason: "shot"` (camera away) from `"mapping"` (no pitch
mapping). Old segments without a reason keep the camera-away display.

## Futsal

```sh
uv run --no-editable --extra extract pitch-replay calibrate COURT.mp4 -o build/calibration.json --pitch futsal --pitch-size 40x20
uv run --no-editable --extra extract pitch-replay extract COURT.mp4 -o build/tracking --calibration build/calibration.json
```

`--pitch futsal` (default size 40×20; Laws allow 25–42 × 16–25) switches the
landmarks to futsal markings: the 3 m centre circle, the 6 m penalty spot, the
10 m second penalty spot, the feet of the goal posts (3 m goal), the ends of the
straight 3.16 m line in front of each goal and the points where each 6 m arc
meets the goal line. Corners, halfway ends and the centre spot keep their names.
The pitch kind and size are stored in the calibration and copied into
`match.json`; an existing calibration cannot be resumed as another kind or size.
Measure the court when it differs from 40×20: every landmark is placed from
the outer lines, so a wrong size shifts the whole mapping.

Courts are not green. Instead of the fixed grass range, extraction learns the
floor colour (HSV 5th–95th percentiles of the calibrated court area, widened)
from up to eight fitted keyframes. That learned range replaces grass in
wide-shot classification, camera-flow features and torso colour sampling; the
calibration tool learns it from the previous fitted keyframe for pre-placement.
Multi-sport halls paint several sets of lines: click only the futsal lines.
A floor whose hue straddles red (0/180 in OpenCV) is not handled.

Futsal also uses a 1.5 m calibration error limit, a 9 m referee band (outliers
more than 9 m from both goal lines become referees) and futsal ball spots.

Statistics on a futsal court filter possession, passes and speeds harder than
on a football pitch, because players stand closer together and a tracked ball
often jumps between detections:

- A player owns the ball only within 1.5 m (2.5 m in football), and only while
  the ball is no faster than 10 m/s, so a ball rolling past a player is not
  owned.
- The owner changes only after another player has been nearest across 0.3 s
  (counted in time, because the ball is not detected in every frame); a ball
  flickering between two nearby players keeps its owner. After 1 s with
  nobody near the ball there is no owner.
- A pass needs the passer, where they last had the ball, and the receiver,
  where they first have it, to be at least 2 m apart.
- Player steps above 9 m/s (12 m/s in football) count no speed or distance.
  For every pitch, a smoothed-speed window is blank if any 0.2 s inside it
  moves faster than that limit: that is an identity switch, not a sprint.

These are heuristics, not event annotations. A false ball detection that stays
still next to a player for 0.3 s still makes that player the owner.

## Detection, roles and ball

Default: RF-DETR Nano COCO at 768, person confidence 0.3, ball 0.15, batches of
four. Nano, Small, Medium and Large have Apache-2.0 code/weights; other sizes
are rejected. Weights download at runtime (`RF_HOME` overrides the runtime
cache). RF-DETR 1.7.1 uses RGB batches and sparse COCO IDs 1/person, 37/ball.
Fine-tuned detectors can supply `class_map` with referee/goalkeeper classes.
CLI options include `--detector-weights`, `--model-size`, `--resolution` and
`--device auto|mps|cuda|cpu`. Auto prefers MPS, CUDA, then CPU. CPU extraction
is slower than real time; timing depends on the machine and resolution.

ByteTrack comes from MIT `supervision>=0.19,<0.31`: 0.19 introduced the parameter
names used here; 0.31 removed ByteTrack. The lock resolves 0.28.0 because RF-DETR's
`pyDeprecate<0.8` requirement excludes supervision 0.29/0.30. Tracking and detector
tests cover the resolved API. `opencv-python>=4.10,<5` is the sole declared
OpenCV distribution; headless is not also requested. On macOS, OpenCV and
pygame can still load duplicate SDL2 libraries and emit duplicate-class
warnings even on OpenCV 4.x. A warning was observed; no crash was seen. The
version bound does not eliminate this. Moving calibration video decoding off
OpenCV is on the roadmap. See [dependency notes](dependencies.md).

Cuts use HSV histogram and structural edge/layout changes, checking motion
failure or implausible zoom when necessary, including between two grass shots.
Colour samples are gathered in one sequential decode pass and cached. On a
learned (non-grass) floor, unsaturated pixels are always kept: the floor range
also spans glare and white paint, and would otherwise erase white and grey
shirts. Roles cluster the CIELAB torso colours into up to five groups, weighted
by each track's observed frames, and merge groups closer than ΔE 15 (shades of
one kit). The two heaviest groups are the teams if at least six tracks are on
the pitch, the teams differ by ΔE ≥10 and the lighter team has at least 25% of
the heavier one's frames; otherwise roles are unknown. Counting frames rather
than tracks keeps two long tracks a team against many short fragments, while a
referee, keeper or bench kit is still not mistaken for one. Tracks of any other
kit near a goal (the referee band from the goal line) join the team on that
side as keepers. The heaviest remaining kit that differs from both teams by
ΔE ≥25 is the referees', so several referees are recognised; the Laws require
officials to stand out from both teams, while coaches and bench staff need not.
Every other kit (coaches, delegates, bench) is unknown and adds no statistics.
Detector classes override colour. Home labels the lower mean x in the first
usable second, not a known club.

The tracker can hand one ID to another person when their boxes meet. Each
image track is sampled at least every 10 frames, and it splits where its
samples form two runs, each with at least four samples, medians at least ΔE 20
apart and at least 80% of each run nearer its own median; each part is checked
again. The split only counts if the box touched another person's box between
the samples either side of it (height overlap of at least half the shorter box,
gap under half the narrower width, 10 frames of slack): a lone player who walks
behind a railing or net changes colour too, but has nobody to swap with. Each
part then gets its own colour, role and stitching. `report.json` counts the
splits as `identity_switches`. A swap between two people in the same kit is
not seen.

Tracks are dropped if their median lies more than 0.5 m outside either pair of
pitch lines, or if most observations are outside the pitch. Whole-track rejection uses all finite projections; a 2 m per-row margin is
applied only afterward, so off-pitch evidence is not censored. Stitching joins
same-role, non-overlapping fragments within 1.5 s and 9 m/s in one trusted span.
Jump rejection checks both adjacent observations, including a bad first point;
contiguous measurements are smoothed over 0.4 s. Fewer than three observed rows
are dropped; carrying requires at least 0.4 s of observed samples, lasts at most
2 s, and is always unobserved.

Ball paths maximise confidence with a 40 m/s limit. Candidates within 1 m of the
centre or penalty spots require nearby motion support; stationary continuations
elsewhere earn only 5% of their confidence. Runs confined within 0.6 m for
at least 0.8 s are also discounted, so small projection jitter cannot masquerade
as sustained movement. This suppresses markings but can
miss a genuine stationary ball on a spot. Short gaps ≤0.4 s interpolate with
`observed=True`, confidence 0.5; longer gaps remain absent. These interpolations
participate in possession but do not have image boxes. Detection rates do not
establish accuracy. For custom pitches, direct `select_ball` callers can set
`dets.attrs['pitch_length']` and `['pitch_width']`; the pipeline supplies them.

## Caches, output and rendering

Detections, mappings and torso samples have separate caches under `<out>/.cache`,
keyed by source identity/size/mtime, time window, settings, relevant code and
stage inputs. Recalibration reuses detections and image colour samples. Changed
detector settings invalidate downstream inputs. `--no-cache` uses a disposable
cache. The final report gives usable frames, people tracks, ball frames, the
mean **finite** error and usable frames whose error is unknown. `report.json`
also contains seconds per stage; it is diagnostic, not the tracking contract.

The output is `match.json`, `frames.parquet`, `boxes.parquet`. Serialization
finishes in staging before any output replacement. Publication keeps backups
outside disposable staging, restores them by rename on failure and retains
backups if restoration fails. A later extract recovers interrupted backups.
Caught errors and normal process exit preserve the last completed bundle.
Three-file replacement is not atomic for concurrent readers or a hard process
kill; wait for extraction to finish. Source metadata records the local path
and source time offset; `--video PATH` overrides a moved source for rendering.

Side-by-side defaults to **3840×1080**, footage left at 1920×1080, pitch right.
`--size WIDTHxHEIGHT` overrides it. Footage is letterboxed, with boxes transformed
and annotations drawn **after** resizing. The pitch uses a compact clock,
possession and pass strip, scaled dots/rings/labels and the full pane width.
Measured kit colours stay in metadata; display colours are lightened to ≥4.5:1
contrast against both pitch stripes, and the teams are kept at least ΔE 25
apart (hue shift if needed). The same colours mark footage, with dark outlines.
Unknowns are muted hollow squares, visually distinct from team dots. Source
footage keeps playing during unusable frames. Frame rate/duration must match.
Export uses stock imageio-ffmpeg/libx264, CRF 16, preset medium, no audio.

## Optional adapters and limits

No cleared automatic pitch model is bundled. Supply your own keypoint weights
with `--pitch-weights YOUR_WEIGHTS.pt`, or use `--detector ultralytics` and
`--detector-weights YOUR_WEIGHTS.pt` after deliberately installing that library.
Both adapters lazily import `ultralytics` and explain `pip install ultralytics`
and its AGPL-3.0 licence if missing. It is never in `pyproject.toml` or `uv.lock`.
Check code, weights and data rights separately. Python callers can customise
`keypoint_names` and `class_map` for model conventions.

Measurements cover visible tracks, not named players or full-match totals.
Similar kits, people projecting inside the pitch, ball false positives, flow
drift and mistaken fragment stitching remain limitations. Possession/pass
counts are rough heuristics. Check the overlay and add anchors when needed.
