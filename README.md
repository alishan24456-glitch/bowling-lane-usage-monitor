# Bowling Lane Usage Monitor

Bowling-centre lane analytics from one fixed camera: YOLOv8n person
tracking in APPROACH / SEATING / BALL RETURN zones, bowlers on the
approach, group size in view, per-zone busy time and utilisation,
**APPROACH CROWDED** and **LANE GROUP LARGE** flags, a live board
and a timestamped event log. Visible people only; scores, pins and
shot quality are not judged.

## How it works

- **Detection** — YOLOv8n through OpenCV DNN (`yolov8n.onnx` shipped
  in this package, no torch/ultralytics at run time), every 3rd
  frame, COCO person class, confidence `--conf` (default 0.25).
  Whole-frame detection: people are large in frame, and tiled
  detection split the bowler into partial boxes in testing (tiling
  code is kept behind the `TILE` flag, off by default).
- **Zones** — three polygons in the 1280×720 working frame fitted to
  the demo footage opening view. Redraw `ZONES` for your own
  centre/camera. A tracked person belongs to the zone containing
  their box centre.
- **Flags** — APPROACH CROWDED when ≥ `--crowded-count` people
  (default 2 — only the bowler should be on the approach) are in
  APPROACH sustained `--flag-seconds` (default 3 s); LANE GROUP
  LARGE when total people ≥ `--capacity` (default 6) for the same
  period. A brief detection flicker (≤ 1.5 s) does not reset a
  streak.

## Run it

```bat
pip install -r requirements.txt
python bowling_lane_usage_monitor.py --source pick
python bowling_lane_usage_monitor.py
python bowling_lane_usage_monitor.py --source 0
python bowling_lane_usage_monitor.py --source clip.mp4 --loop --out demo.mp4
python bowling_lane_usage_monitor.py --simulate --duration 31 --out sim.mp4
```

No arguments (or `--source pick`) opens a file picker. Press **Q** to
quit. The run writes `output.mp4`, `output_events.log` and
`output_summary.txt` (names follow `--out`).

## Demo — honest note

The demo video is this code running on real, natural footage
(Mixkit 49108, "A young man at the bowling center makes a shot",
Mixkit Stock Video Free License; 12.2 s clip looped to 30 s, tracks
reset at wraps). The clip shows one bowler taking a shot while two
friends watch from the seating, then the camera pans to the empty
lanes for the second half of each loop — those seconds honestly
read as nobody in any zone, which is why utilisation is not near
100%. The zones are fitted to the opening view; a fixed camera in a
real centre would not pan.

Verified run (30 s, 900 frames, 300 detection rounds): 522 person
detections, 16 track segments, peak 5 people (3 are really in the
clip — the peak includes brief extra boxes), APPROACH busy 15.2 s
(utilisation 50.8%, peak 3 including extras), SEATING busy 17.5 s
(58.5%), BALL RETURN busy 0.1 s (0.3%). No flags fired on the real
footage. Both flags were verified in simulation only (rendered
bowling centre, same pipeline, judged from pixels: 6 figures read
exactly, APPROACH CROWDED and LANE GROUP LARGE both fired). The
simulation is an internal logic check, never the demo.

## Limits

- Visible people only: someone behind a pillar, out of frame, or
  seated low behind the return can be missed; brief extra boxes can
  inflate peaks (see the demo note).
- Counts are track segments, not distinct people.
- Zone assignment is by box centre in image space; if the camera
  moves or pans, the fixed zones no longer sit on the
  approach/seating.
- Scores and pins are never read.

Author: Abdul Hanan
