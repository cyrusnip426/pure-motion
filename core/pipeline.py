"""
core/pipeline.py
One video → pose → slow-motion check → quality gate → metrics.
Shared by the API (which adds the annotated video) and scripts/calibrate.py.
"""

import importlib
import pickle
from pathlib import Path

SPORT_MODULES = {
    "golf":     "sports.golf.metrics",
    "baseball": "sports.baseball.metrics",
    "softball": "sports.softball.metrics",
    "tennis":   "sports.tennis.metrics",
}


def file_key(path) -> str:
    """Cheap content fingerprint: size + first and last MB. Same video uploaded again
    (even under another name) → same key."""
    import hashlib
    p = Path(path)
    h = hashlib.sha1(str(p.stat().st_size).encode())
    with open(p, "rb") as fh:
        h.update(fh.read(1 << 20))
        if p.stat().st_size > (2 << 20):
            fh.seek(-(1 << 20), 2)
            h.update(fh.read(1 << 20))
    return h.hexdigest()[:20]


def load_poses(path, cache_dir=None, by_content=False, two_pass=False, club=None, say=None):
    """Run pose extraction, or reuse <cache_dir>/<name or content key>.poses.pkl from an
    earlier run. Pose extraction is the slow step (minutes for a slow-mo clip)."""
    from core.pose_extractor import extract_poses
    name = (file_key(path) if by_content else Path(path).name) if cache_dir else None
    cache = Path(cache_dir) / (name + (".2p" if two_pass else "") + ".poses.pkl") if cache_dir else None
    if cache and cache.exists():
        return pickle.loads(cache.read_bytes())
    frames = None
    if two_pass:
        # 1) quick look for the swings, 2) full detail only around them
        from core.pose_extractor import scan_poses
        from core.multiswing import swing_windows
        try:
            scan = scan_poses(str(path))
            wins = swing_windows(scan, club)
        except Exception:      # noqa: BLE001 — any trouble: fall back to the full pass
            scan, wins = [], None
        if wins and scan:
            span = max(1.0, scan[-1].timestamp_ms - scan[0].timestamp_ms)
            covered = sum(b - a for a, b in wins)
            if covered < .8 * span:
                frames = extract_poses(str(path), windows=wins, keep_frames=True)
                if say:
                    say(0.3, f"Found {len(wins)} swing window{'s' if len(wins) != 1 else ''} — "
                             f"analysing {covered / 1000:.0f} s of {span / 1000:.0f} s in full detail…")
    if frames is None:
        frames = extract_poses(str(path), keep_frames=True)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(frames))
    return frames


def frame_height(path) -> int:
    import cv2
    cap = cv2.VideoCapture(str(path))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return h


def run_pipeline(path, sport, club=None, goal=None, view=None, capture_fps=None,
                 frames=None, cache_dir=None, progress=None, cache_by_content=False):
    """Returns {"ok", "frames", "result", "quality", "time", ...}.
    "ok" False (with "reasons") when the footage can't be scored.
    `frames` here are on the real-time clock (slow motion already undone)."""
    from core.quality import assess_quality, mask_unusable
    from core.timebase import resolve_time_scale, rescale
    say = progress or (lambda f, s: None)

    say(0.05, "Extracting pose keypoints with YOLOv8…")
    if frames is None:
        frames = load_poses(path, cache_dir, by_content=cache_by_content,
                            two_pass=(sport == "golf" and club != "putter"), club=club, say=say)
    total = len(frames)
    analyzer = importlib.import_module(SPORT_MODULES[sport]).ANALYZER

    h = frame_height(path) if path else None

    # 1. Can we see a person at all? (checked before any timing, so a clip with no
    #    golfer in it never gets a slow-motion guess)
    gate = assess_quality(frames, h, None)
    if not gate["ok"]:
        time = {"factor": 1, "inferred": False, "downswing_s": None, "reason": "footage not usable",
                "file_fps": None, "capture_fps": None}
        return {"ok": False, "quality": gate, "reasons": gate["reasons"], "time": time, "total": total}

    # 2. Slow motion: find the real capture rate before anything is timed
    usable = mask_unusable(frames)
    time = resolve_time_scale(usable, analyzer, sport, club, capture_fps)
    frames = rescale(usable, time["factor"])

    # 3. Warnings that depend on the real frame rate
    quality = assess_quality(frames, h, time["capture_fps"])
    quality.update({k: gate[k] for k in ("ok", "reasons", "usable_fraction", "core_conf", "person_height")
                    if k in gate})
    if time["factor"] > 1.05:
        how = "You told us" if not time["inferred"] else "This looks like slow motion, so we"
        quality["warnings"].insert(0, (
            f"{how} {'it was' if not time['inferred'] else 'treated it as'} filmed at about "
            f"{time['capture_fps']:.0f} fps ({time['factor']:.0f}× slow-down). If the clip speeds up "
            "and slows down (iPhone slo-mo ramps), timing outside the swing may be off."))
    detected = sum(1 for f in frames if f.keypoints is not None)
    say(0.6, f"Pose found in {detected}/{total} frames — measuring…")
    # Several swings in one clip (a range session): analyse each, report medians + spread
    swings = []
    if sport == "golf":
        from core.multiswing import find_swings_segmented, analyse_swings
        strikes = None
        if club == "putter" and path:
            # sounds from the audio track: a putt with a click at impact beats a practice stroke
            from core.ball_tracker import audio_impacts
            strikes = [t * 1000 / time["factor"] for t in audio_impacts(path, rel=15)] or None
        swings = find_swings_segmented(frames, analyzer, club, strikes)
    result = None
    if len(swings) >= 1:
        say(0.65, f"Found {len(swings)} swings — measuring each one…")
        result, _ = analyse_swings(frames, analyzer, swings, goal, club, view, sport)
    if result is None:
        result = analyzer.analyze(frames, goal=goal, club=club, view=view)
    return {"ok": True, "frames": frames, "result": result, "quality": quality, "time": time,
            "total": total, "detected": detected}
