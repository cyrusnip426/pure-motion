# Pure Motion

Golf swing analysis from an ordinary phone video. Film a swing (or a whole range session), and Pure Motion finds each swing, measures posture, rotation, tempo and the classic faults, tracks the ball off the club, scores you against how tour pros measured with the same pipeline, and links what your body did to where the ball went — with drills for the movement that actually moves your ball.

**Status:** golf is the focus and is feature-complete as a personal project. Baseball and softball are early prototypes on the same engine (fewer metrics, no ball or bat tracking, not calibrated).

![tests](https://img.shields.io/badge/tests-45%20passing-2e7d32) ![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-AGPL--3.0-lightgrey)

<p align="center"><img src="docs/demo.gif" width="340" alt="Coaching video: skeleton, hand path (blue backswing, orange downswing), pauses at address and top with ticks, then the ball tracer and the ball-flight pause with start line and launch"></p>
<p align="center"><sub>Driver swing filmed down the line on an iPhone at 240 fps: hand path, posture checks, then the ball tracked off the tee with its start line and launch.</sub></p>

https://github.com/user-attachments/assets/807a4f7e-9430-4f21-8c4e-636ce487e81c



## Quick start (Windows)

1. Install Python 3.10 or newer from python.org (tick **Add to PATH**).
2. Double-click **`start.bat`**. The first run installs the packages (a few minutes); after that it opens http://localhost:8000 straight away.
3. Create an account, pick a club, and upload a video filmed **down the line** (behind the hands, looking at the target) or **face on**.

Mac / Linux: `pip install -r requirements.txt` then `python -m uvicorn api.main:app --port 8000`.

The pose model (`yolov8n-pose.pt`, 6 MB) downloads automatically on the first analysis.

Run the checks with **`run_tests.bat`** (or `python -m pytest -q tests`).

## Speed (use your NVIDIA GPU)

Body tracking runs on an NVIDIA graphics card automatically when PyTorch has CUDA support; the server window says which device it uses at startup (`body tracking runs on NVIDIA …` or `CPU`). The normal `pip install` gives the CPU-only PyTorch on Windows, so swap it once:

```
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m pip uninstall -y torch torchvision
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

`cu130` (CUDA 13) supports every recent NVIDIA card including the RTX 50 series; it needs an up-to-date NVIDIA driver. If the server says the GPU was "found but not usable", the PyTorch build doesn't support the card: reinstall with the CUDA version the warning suggests.

Measure it: `python scripts/benchmark_pose.py path/to/clip.MOV` (add `--cpu` to compare). Other speed-ups that apply to every computer: each swing window is read by jumping straight to it (instead of decoding the file from the start), video is decoded on the graphics hardware where Windows allows it, decoding runs in a background thread, and frames go to the GPU in batches of 16. Set `PURE_MOTION_DEVICE=cpu` or `PURE_MOTION_HWDEC=0` to turn the GPU or hardware decoding off.

## What it does

- **Finds every swing** in a long clip, cuts out the walking around, and analyses only the swings (about 35–40 % faster than reading every frame).
- **Handles slow motion**: real-time 120/240 fps iPhone files and slowed-down exports are both detected from the video itself, so tempo comes out in real seconds.
- **12 golf metrics** by camera view: spine tilt, knee flex, posture held through impact, posture stability, early extension, hand path in transition, head movement, tempo, shoulder and hip turn, X-factor and its stretch.
- **Pro-percentile scoring**: each value is placed in the distribution of tour pros (e.g. "more than 86 % of tour pros"); fault metrics only lose points on the bad side; the overall score punishes one big miss more than several small ones.
- **Coaching video**: your swing slowed down, freezing at address, top and impact with ✓/✗ callouts, the hand path (backswing vs downswing), start-hip line and head circle.
- **Consistency, and which variation matters**: how much each metric varies swing to swing compared with tour pros; within a range session, which of those variations go with where your ball starts or launches (Pearson r, "strong" only at |r| ≥ 0.6 and p < 0.05), giving a fix-first / varies / steady list; and where in the swing the variation lives (spread at address, top and impact).
- **Error bars and evidence on every number**: each metric shows ± how far it moves if a swing position is detected a typical error early or late (errors measured against GolfDB's hand labels), whether its target is calibrated on tour pros, cited from a study, or provisional, and the papers behind it with a trust rating (from `data/pro_refs/AUDIT.md`).
- **Drill library**: 16 drills with animated 3D demonstrations (body, path, clubface, tempo, putting), linked from each fault.
- **Accounts and progress**: private history, charts per metric over time, per-club filters.
- **Ball flight** (down-the-line slow motion): the ball is found on the tee and followed for the first 0.2–0.4 s; a perspective fit gives its **start direction** (vs your stock shot, and vs straight down the range from the hitting mat's edges) and **launch angle**. Low launches are flagged as possible thin strikes. Shown as a top-down fan, per-swing numbers and a tracer on the coaching video (solid = tracked, dashed = projected start line).
- **Practice plan**: one focus at a time, picked from your own data (a measurement outside its target that goes with where your ball starts or launches, otherwise your biggest miss). Baseline → target, one drill, six practice sessions over two weeks, a re-film after each week; every saved session is checked against the plan automatically.
- **Why it curves** *(experimental, driver)*: the clubhead is followed through impact and a 3D swing-plane circle is fitted to it, giving **club path** and **angle of attack**; the face is estimated from start line and path, so the report says e.g. "path 2° in-to-out, face 13° open to the path: likely slice". Only clean tracks are shown; a big face-to-path number can become a practice plan with clubface drills.
- **What moves your ball**: across sessions, each body metric is correlated with start line and launch — e.g. "when your early extension is 2% higher, your ball starts 1.8° further right".
- **Shot results**: start line and launch fill in automatically; contact, shape and carry can be added for what the camera can't see. *Good shots vs the rest* compares tagged good and bad shots.

## How it works

```
video ─▶ quick scan (12 fps, small model) ─▶ swing windows ─▶ YOLOv8 pose in windows only
      ─▶ quality gate ─▶ real time base (decoder timestamps, slow-mo inference)
      ─▶ swing segmentation ─▶ phase detection (address · top · impact · finish)
      ─▶ metrics per swing ─▶ medians + spread ─▶ pro-percentile scores ─▶ report + overlay video
      ─▶ (down the line) ball on the tee ─▶ moving-blob track ─▶ vanishing-point fit ─▶ start line + launch
      ─▶ (down the line) clubhead through impact ─▶ 3D swing-plane circle fit ─▶ path + attack ─▶ face-to-path ─▶ likely curve
```

Ball flight (`core/ball_tracker.py`): impact from the pose (refined by the strike sound), the ball found as a small bright spot that stays still in the downswing and is gone after impact, then followed with three-frame differencing. A straight 3D line projects as x(t) = (x0 + b·t)/(1 + c·t); fitting that gives the ball's vanishing point, i.e. its launch direction. The hitting mat's two side edges meet at "straight down the range" on the horizon, which sets both references.

Club path (`core/club_tracker.py`, experimental): the clubhead is the biggest blob that differs from a pre-downswing background and is moving in the current frame, followed through impact with a speed gate. Around contact it moves on a circle in the tilted swing plane, so a 3D circle is fitted to its image positions (camera pitch from the horizon, metric scale from the ball's 42.7 mm). The circle's tangent at contact gives path and angle of attack; the face comes from the ball's start line (start ≈ 0.85·face + 0.15·path for a driver), and face-to-path gives the curve.

Key files: `core/pipeline.py` (the whole flow), `core/phase_detector.py`, `core/multiswing.py`, `core/timebase.py`, `core/scoring.py`, `sports/golf/metrics.py`, `core/coach_overlay.py`, `core/ball_tracker.py`, `core/club_tracker.py`, `api/main.py` (FastAPI), `api/accounts.py` (SQLite accounts, history, tags, insights), `api/plans.py` (practice plans), `frontend/index.html` (single-page app).

## Validation

**Reference data.** All 1,046 face-on and down-the-line pro swings in **GolfDB** (McNally et al., CVPR-W 2019) were run through this exact pipeline. Target ranges and percentile curves come from those runs wherever the metric can be read reliably from 2D video; the rest are taken from published biomechanics studies and labelled *provisional* in the app. Every range and its source is listed in [`data/pro_refs/AUDIT.md`](data/pro_refs/AUDIT.md).

**Ball flight on real range footage** (Dec 2026, iPhone 240 fps, overcast): the ball was found on 6 of 8 real shots and 0 of 13 other noises (neighbours' shots, waggles); start lines repeated within ±1.4° per club.

**Phase timing vs GolfDB's hand labels** (100-clip sample, median error):

| Event | Median error |
|---|---|
| Impact | ~40 ms |
| Top of backswing | ~85 ms |
| Address | ~240 ms (address is a gradual event) |

**Club path:** on synthetic swings the swing-plane fit recovers path and attack within 0.5°. On the player's real driver swings (2 of 3 clean tracks) it gave path +1.6° to +2.6° in-to-out, attack +4° to +5°, and the face 12–14° open to the path, consistent with the slice the player actually hits. Not yet checked against a launch monitor; irons are left out.

`tests/test_golfdb_regression.py` re-checks these numbers automatically whenever the GolfDB data is on the machine, and fails if a change makes phase detection worse.

**Other automated tests** (`tests/`): ball flight on synthetic clips with known start line and launch (within 1.5° / 2°), mat-edge range direction; scoring curves and anchors; phases, camera-view detection and early extension on synthetic swings; slow-motion detection and the iPhone 240 fps case; multi-swing detection; sign-up / login, password hashing, private history, shot tags and insights.

## Limits (stated honestly)

- One phone camera gives 2D body keypoints, so rotation angles from the face-on view are compressed compared with 3D lab numbers; those metrics carry low weight.
- Ball flight covers only the first 15–20 m (the ball is lost against the sky after that), so **curve is estimated (from club path and start line), not measured**, and ball speed and carry aren't measured; start direction and launch are not yet validated against a launch monitor. Needs down-the-line slow motion (≥100 fps). Club tracking works on clean driver swings; iron heads are usually lost after impact and left out.
- Pro distributions come from broadcast footage of tour players; amateur norms would need a labelled amateur dataset.
- Accounts are for a local or small trusted deployment; hosting publicly would need HTTPS and a proper job queue.

## Roadmap

- **Validate against real measurements:** film a range session alongside a launch monitor (or the sensor pod below) and report how closely start line, launch and club path agree.
- **Sensor pod** (`hardware/pod_v0.1`): a 3D-printed clip-on motion-sensor housing for a golf club or bat, to measure club speed, tempo and rotation directly and fuse them with the video.
- **Iron club path:** find the shaft from the wrist keypoints so the head can be followed after impact.
- **Putting**: strokes are now found on real practice footage (all 5 putts in a test clip; impact within ~0.2 s on 3 of 5), but the numbers need slow-motion clips, and putt impact should come from the ball leaving the mat.

## Project layout

```
api/        FastAPI app, accounts, history, tags, insights, practice plans
core/       pose extraction, pipeline, phases, timing, scoring, overlays, ball + club tracking
sports/     golf / baseball / softball metric definitions
data/       pro reference ranges (+ AUDIT.md), drills, demo reports
frontend/   single-page web app, 3D drill figures (three.js)
scripts/    analyze.py (command line), calibrate.py (GolfDB / own clips), benchmark_pose.py
research/   clubhead-tracking prototype and findings
hardware/   sensor pod v0.1 (OpenSCAD source + printable STLs)
docs/       demo GIF and video
tests/      pytest suite
```

## Credits

Pose model: Ultralytics YOLOv8-pose. Pro swings: GolfDB, McNally, Vats, Wong & McPhee (2019). 3D figures: three.js (MIT). Metric targets draw on published golf biomechanics work listed in `data/pro_refs/AUDIT.md`.

## License

AGPL-3.0, the same licence as the Ultralytics YOLOv8 library this project builds on. Pro reference ranges were derived from GolfDB (McNally et al., 2019); the GolfDB videos themselves are not included.
