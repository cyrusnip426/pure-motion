"""
Pure Motion — FastAPI backend
Run with:  uvicorn api.main:app --reload  (from sport-biomech/ directory)
Then open: http://localhost:8000
"""

import uuid
import sys
import shutil
import importlib
import traceback
import numpy as np
import json
from pathlib import Path
from typing import Optional


def _to_py(val):
    """Convert numpy scalars/arrays to native Python types for JSON serialisation."""
    try:
        import numpy as np
        if isinstance(val, np.floating):
            return float(val)
        if isinstance(val, np.integer):
            return int(val)
        if isinstance(val, np.bool_):
            return bool(val)
        if isinstance(val, np.ndarray):
            return val.tolist()
    except ImportError:
        pass
    return val


class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder that converts numpy scalars to native Python types."""
    def default(self, obj):
        result = _to_py(obj)
        if result is not obj:
            return result
        return super().default(obj)


def _safe_json(data: dict) -> dict:
    """Round-trip through JSON with the numpy encoder to sanitise all values."""
    return json.loads(json.dumps(data, cls=_NumpyEncoder))


def _metric_score(value: float, pro_range: tuple, higher_is_better: bool, avg: float = None,
                  shape: str = None, dist: dict = None) -> float:
    """0.0–1.0. See core/scoring.py: by where the value sits among pros and whether the
    metric is a style choice (middle half of pros = 100) or a one-directional fault."""
    from core.scoring import metric_score
    if shape is None:
        # sports without shapes yet: one-sided "less is better" when the range starts at 0
        shape = "fault_high" if (not higher_is_better and pro_range[0] == 0) else "style"
    sc = metric_score(value, shape, dist, pro_range[0], pro_range[1], avg)
    return (sc if sc is not None else 0) / 100.0

# How much each metric counts toward the overall score, by its goal priority.
PRIORITY_WEIGHTS = {"critical": 3.0, "high": 2.0, "medium": 1.0, "low": 0.5}


def _goal_summary(metrics_out: list) -> tuple:
    """Weighted overall score + the priority fix and strength for the chosen goal.

    Priority fix = the metric losing the most goal-weighted points.
    Strength     = the most important in-range metric.
    """
    if not metrics_out:
        return 0, None, None
    from core.scoring import overall
    w = lambda m: PRIORITY_WEIGHTS.get(m.get("priority", "medium"), 1.0)
    score = overall(metrics_out)        # one big miss costs more than several small ones
    # Low-priority metrics (incl. ones whose targets aren't calibrated for 2D video
    # yet) never become the headline fix — they still show in the list.
    misses = [m for m in metrics_out if m["score"] < 100 and m.get("priority") != "low"]
    fix = max(misses, key=lambda m: w(m) * (100 - m["score"]), default=None)
    hits = [m for m in metrics_out if m["in_range"]]
    strength = max(hits, key=lambda m: (w(m), -abs(m["delta"])), default=None)
    return score, fix, strength

from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

# Make sure project root is on the path so we can import core/sports modules
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# In-memory job store  {job_id: dict}
# In production you'd use Redis, but for local/demo use this is fine.
# ---------------------------------------------------------------------------
jobs: dict[str, dict] = {}
# job_id -> user id of whoever uploaded it (None = not logged in)
JOB_OWNER: dict[str, Optional[int]] = {}

# ---------------------------------------------------------------------------
# Sport → module mapping
# ---------------------------------------------------------------------------
SPORT_MODULES = {
    "golf":     "sports.golf.metrics",
    "baseball": "sports.baseball.metrics",
    "softball": "sports.softball.metrics",
    "tennis":   "sports.tennis.metrics",   # hidden in the UI for now; kept for a future full-court product
}

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Pure Motion",
    description="Science-based motion analysis for golf, baseball & softball",
    version="0.1.0",
)

from api.accounts import router as accounts_router, init_db, current_user, save_analysis, owner_of
init_db()
app.include_router(accounts_router)
try:
    from core.pose_extractor import compute_device
    print(f"Pure Motion: body tracking runs on {compute_device()[2]}"
          + ("" if compute_device()[0] != "cpu" else " (no CUDA GPU found: see README > Speed)"))
except Exception:          # noqa: BLE001
    pass
from api.plans import router as plans_router, init_plans
init_plans()
app.include_router(plans_router)

SCORE_VERSION = 3   # 3 = pro-percentile scoring by metric type, RMS overall (Dec 2026)


def _rescore_saved():
    """Re-score saved reports made with an older scoring rule, so history stays comparable."""
    import sqlite3
    from api import accounts as A
    with A._db() as con:
        rows = con.execute("SELECT id, user_id, report FROM analyses").fetchall()
    for row in rows:
        try:
            rep = json.loads(row["report"])
            if rep.get("score_version") == SCORE_VERSION:
                continue
            ref = {}
            if rep.get("sport") == "golf":
                ref = importlib.import_module(SPORT_MODULES["golf"]).ANALYZER.load_reference(rep.get("goal"), rep.get("club_type"))
            for m in rep.get("metrics", []):
                base, _, suffix = str(m["key"]).partition("__")
                r = ref.get(base) if isinstance(ref.get(base), dict) else {}
                view = suffix or m.get("view") or ""
                dist = ((r.get("pro_dist_by_view") or {}).get(view) if r.get("pro_dist_by_view") else None) or r.get("pro_dist")
                m["shape"] = r.get("shape") if r else m.get("shape")
                m["pro_dist"] = {k: v for k, v in dist.items() if k.startswith("p") or k == "n"} if dist else None
                m["score"] = int(round(_metric_score(m["value"], tuple(m["pro_range"]), m.get("higher_is_better", True),
                                                     m.get("pro_avg"), m["shape"], m["pro_dist"]) * 100))
                if m["shape"]:
                    from core.scoring import percentile, estimate_dist
                    m["pro_pct"] = int(round(percentile(m["value"], m["pro_dist"] or estimate_dist(
                        m["pro_range"][0], m["pro_range"][1], m.get("pro_avg")))))
            score, fix_m, strength_m = _goal_summary(rep.get("metrics", []))
            rep.update(score=score, priority_fix_key=fix_m["key"] if fix_m else None,
                       strength_key=strength_m["key"] if strength_m else None, score_version=SCORE_VERSION)
            if fix_m:
                rep["summary"] = f"Priority fix for your goal: {fix_m['label']} — {fix_m['fix']}"
            A.save_analysis(row["id"], row["user_id"], rep)
        except Exception:   # noqa: BLE001 — leave an unreadable report as it was
            traceback.print_exc()


def _check_owner(job_id: str, request: Request):
    """A job (or saved analysis) that belongs to a user is only visible to that user."""
    base = job_id[:-4] if job_id.endswith("-dtl") else (job_id[:-3] if job_id.endswith("-fo") else job_id)
    owner = JOB_OWNER.get(base) if base in JOB_OWNER else owner_of(base)
    if owner is None:
        return
    u = current_user(request)
    if not u or u["id"] != owner:
        raise HTTPException(status_code=404, detail="Not found")



# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def root():
    """Serve the frontend SPA."""
    return FileResponse(str(ROOT / "frontend" / "index.html"))


@app.post("/api/analyze")
async def analyze(
    request: Request,
    background_tasks: BackgroundTasks,
    sport: str = Form(..., description="golf | baseball | softball | tennis"),
    video: Optional[UploadFile] = File(None, description="One swing video (any sport)"),
    video_face_on: Optional[UploadFile] = File(None, description="Golf: face-on video"),
    video_dtl: Optional[UploadFile] = File(None, description="Golf: down-the-line video"),
    club_type: Optional[str] = Form(None, description="driver | fairway | iron | wedge | putter (golf only)"),
    goal: Optional[str] = Form(None, description="e.g. distance | consistency | shape | full"),
    view: Optional[str] = Form(None, description="face_on | down_the_line | auto, for a single golf video"),
    capture_fps: Optional[float] = Form(None, description="Real capture rate for slow-motion clips (e.g. 240). Blank = auto-detect"),
):
    """
    Upload one video, or (golf) a face-on and a down-the-line video, and start
    the analysis. Returns a job_id to poll with /api/status/{job_id}.
    """
    if sport not in SPORT_MODULES:
        raise HTTPException(status_code=400, detail=f"Unknown sport '{sport}'. Choose: {list(SPORT_MODULES)}")
    uploads = [(f, v) for f, v in ((video_face_on, "face_on"), (video_dtl, "down_the_line"), (video, view)) if f is not None]
    if not uploads:
        raise HTTPException(status_code=400, detail="Upload at least one video.")

    job_id = uuid.uuid4().hex[:10]
    upload_dir = ROOT / "data" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for f, v in uploads:
        tag = {"face_on": "-fo", "down_the_line": "-dtl"}.get(v or "", "") if len(uploads) > 1 else ""
        suffix = Path(f.filename or "video.mp4").suffix or ".mp4"
        path = upload_dir / f"{job_id}{tag}{suffix}"
        with open(path, "wb") as fh:
            shutil.copyfileobj(f.file, fh)
        items.append((str(path), v, tag))

    u = current_user(request)
    JOB_OWNER[job_id] = u["id"] if u else None
    jobs[job_id] = {"status": "processing", "progress": 5,
                    "step": f"{len(items)} video{'s' if len(items) > 1 else ''} received — starting analysis…"}
    background_tasks.add_task(_run_job, job_id, items, sport, club_type, goal, capture_fps)
    return {"job_id": job_id}


@app.get("/api/status/{job_id}")
def get_status(job_id: str, request: Request):
    """Poll job status: status / progress (0-100) / step label."""
    _check_owner(job_id, request)
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    # Return lightweight status fields only
    return {
        "status":   job["status"],
        "progress": job.get("progress", 0),
        "step":     job.get("step", ""),
    }


@app.get("/api/results/{job_id}")
def get_results(job_id: str, request: Request):
    """Retrieve full results once status == 'complete'."""
    _check_owner(job_id, request)
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] == "processing":
        return JSONResponse(status_code=202, content={"status": "processing"})
    if job["status"] == "error":
        return JSONResponse(status_code=500, content={"status": "error", "error": job.get("error")})
    # _safe_json converts any numpy types hiding anywhere in the dict
    return JSONResponse(content=_safe_json(job))


@app.get("/api/video/{job_id}")
def get_annotated_video(job_id: str, request: Request):
    """Stream the annotated swing video for a completed job."""
    _check_owner(job_id, request)
    video_path = ROOT / "data" / "annotated" / f"{job_id}.mp4"
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Annotated video not found")
    return FileResponse(
        str(video_path),
        media_type="video/mp4",
        headers={"Accept-Ranges": "bytes"},
    )


# Demo endpoint — returns pre-baked golf driver results so the UI can be
# tested without running the full YOLO pipeline.
@app.post("/api/history/claim/{job_id}")
def claim_job(job_id: str, request: Request):
    """Save a report made while logged out to the account that just logged in."""
    u = current_user(request)
    if not u:
        raise HTTPException(status_code=401, detail="Please log in.")
    job = jobs.get(job_id)
    if not job or job.get("status") != "complete":
        raise HTTPException(status_code=404, detail="Report not found (the server may have restarted).")
    if JOB_OWNER.get(job_id) not in (None, u["id"]):
        raise HTTPException(status_code=404, detail="Not found")
    JOB_OWNER[job_id] = u["id"]
    save_analysis(job_id, u["id"], _safe_json(job))
    job["saved"] = True
    return {"ok": True}


@app.get("/api/drills/{sport}")
def get_drills(sport: str):
    """Drill library for a sport (data/drills/<sport>.json)."""
    path = ROOT / "data" / "drills" / f"{sport}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"No drills for '{sport}' yet")
    return JSONResponse(content=json.loads(path.read_text(encoding="utf-8")))


@app.get("/api/demo/{sport}")
def get_demo(sport: str, club_type: str = "driver", goal: str = "distance"):
    """Return hard-coded demo results for a given sport."""
    if sport == "golf":
        # A real swing analysed by the current pipeline, when one has been saved
        demo_file = ROOT / "data" / "demo" / f"golf_{club_type}.json"
        if demo_file.exists():
            return JSONResponse(content=json.loads(demo_file.read_text()))
        return _golf_demo(club_type, goal)
    if sport == "baseball":
        return _baseball_demo(goal)
    if sport == "softball":
        return _softball_demo(goal)
    if sport == "tennis":
        return _tennis_demo(goal)
    raise HTTPException(status_code=404, detail=f"No demo for sport '{sport}'")


# ---------------------------------------------------------------------------
# Serve frontend static assets (CSS/JS if split in future)
# ---------------------------------------------------------------------------
frontend_dir = ROOT / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")


# ---------------------------------------------------------------------------
# Background analysis worker
# ---------------------------------------------------------------------------

VIEW_WORDS = {"face_on": "face-on", "down_the_line": "down-the-line"}


def _pro_pct(val, m, lo, hi, avg):
    """Where the value sits among pros (0–100), from measured or estimated percentiles."""
    if not getattr(m, "shape", None):
        return None
    from core.scoring import percentile, estimate_dist
    d = getattr(m, "pro_dist", None) or estimate_dist(lo, hi, avg)
    return int(round(percentile(val, d)))


def _metrics_out(result, club=None, sport="golf") -> list:
    """Serialise an AnalysisResult's metrics (casting numpy types to Python)."""
    from core.evidence import evidence_for
    out = []
    for m in result.metrics:
        val      = float(_to_py(m.value))
        pro_avg  = float(_to_py(m.pro_avg)) if m.pro_avg is not None else 0.0
        pro_lo   = float(_to_py(m.pro_range[0]))
        pro_hi   = float(_to_py(m.pro_range[1]))
        out.append({
            "key":              str(m.key),
            "label":            str(m.label),
            "value":            round(val, 2 if abs(val) < 10 else 1),
            "unit":             str(m.unit) if m.unit else "",
            "pro_avg":          pro_avg,
            "pro_range":        [pro_lo, pro_hi],
            "in_range":         bool(pro_lo <= val <= pro_hi),
            "delta":            round(val - pro_avg, 1),
            "higher_is_better": bool(m.higher_is_better),
            "score":            int(round(_metric_score(val, (pro_lo, pro_hi), bool(m.higher_is_better), pro_avg,
                                                    getattr(m, "shape", None), getattr(m, "pro_dist", None)) * 100)),
            "shape":            getattr(m, "shape", None),
            "pro_dist":         getattr(m, "pro_dist", None),
            "pro_pct":          _pro_pct(val, m, pro_lo, pro_hi, pro_avg),
            "provisional":      bool(getattr(m, "provisional", False)),
            "priority":         str(getattr(m, "priority", "medium") or "medium"),
            "view":             str(getattr(m, "view", "") or ""),
            "explanation":      str(m.explanation) if m.explanation else "",
            "fix":              str(m.fix) if m.fix else "",
            "uncertainty":      (float(_to_py(m.uncertainty)) if getattr(m, "uncertainty", None) is not None else None),
        })
        if sport == "golf":
            out[-1]["evidence"] = evidence_for(str(m.key), club, bool(getattr(m, "provisional", False)))
        if getattr(m, "swing_values", None):
            out[-1]["swing_values"] = [float(_to_py(x)) for x in m.swing_values]
            out[-1]["spread"] = float(_to_py(m.spread)) if m.spread is not None else None
    return out


def _analyze_one(job_id, path, tag, sport, club_type, goal, view, p0, p1, label, capture_fps=None):
    """Pose → slow-motion check → quality check → metrics → annotated video, for one video.
    Progress runs from p0 to p1. Returns a dict; "ok": False when the footage is unusable."""
    prog = lambda f, step: jobs[job_id].update({"progress": int(p0 + (p1 - p0) * f), "step": step})
    from core.pipeline import run_pipeline
    run = run_pipeline(path, sport, club_type, goal, view, capture_fps,
                       progress=lambda f, s: prog(f, label + s),
                       cache_dir=ROOT / "data" / "pose_cache", cache_by_content=True)
    total = run["total"]
    time = run["time"]
    fps_val = time["file_fps"]          # playback rate: the frontend seeks the video with it
    quality = run["quality"]
    if not run["ok"]:
        return {"ok": False, "view": view, "quality": quality, "reasons": quality["reasons"]}
    frames, result, detected = run["frames"], run["result"], run["detected"]
    metrics = _metrics_out(result, club_type, sport)
    extras = _safe_json(dict(getattr(result, "extras", {}) or {}))

    video_url, times = None, None
    phases_out = [{"name": str(p.name), "frame": int(_to_py(p.frame_idx)), "conf": round(float(_to_py(p.confidence)), 2)}
                  for p in result.phases]
    swings = extras.get("swings") or []

    # ball flight (down-the-line golf only): start direction + launch for each swing
    ball_by_n = {}
    if sport == "golf" and (extras.get("view") or view) == "down_the_line":
        prog(0.72, f"{label}Tracking the ball…")
        try:
            from core import ball_tracker
            factor = float(time.get("factor") or 1)
            def _imp(ph_list):
                i = next((p["frame"] for p in ph_list if p["name"] == "impact"), None)
                return None if i is None or not (0 <= i < len(frames)) else frames[i].timestamp_ms * factor / 1000
            impacts = [(sw["n"], _imp(sw["phases"])) for sw in swings] if swings else [(1, _imp(phases_out))]
            impacts = [(n, t) for n, t in impacts if t is not None]
            if impacts:
                bf = ball_tracker.analyse(path, impacts, factor, fps_val,
                                          progress=lambda f: prog(0.72 + 0.08 * f, f"{label}Tracking the ball…"))
                ball_by_n = bf.pop("swings", {})
                extras["ball_flight"] = _safe_json(bf)
        except Exception:
            traceback.print_exc()          # ball tracking is a bonus: never fail the analysis
        # club path / attack / face (experimental) on swings whose ball was tracked
        try:
            if ball_by_n and (extras.get("ball_flight") or {}).get("reference_point"):
                from core import club_tracker
                prog(0.80, f"{label}Tracking the clubhead…")
                bx0 = next((b["path"][0][1] for b in ball_by_n.values() if b.get("found")), None)
                hips = [((f.keypoints[11, 0] + f.keypoints[12, 0]) / 2) for f in frames[:: max(1, len(frames) // 50)]
                        if f.keypoints is not None and min(f.keypoints[11, 2], f.keypoints[12, 2]) > .3]
                right_handed = True if (bx0 is None or not hips) else float(np.median(hips)) < bx0
                clubs = {}
                for n, b in ball_by_n.items():
                    if b.get("found"):
                        clubs[n] = club_tracker.analyse_swing(path, b, extras["ball_flight"]["reference_point"],
                                                              club_type, float(time.get("factor") or 1), right_handed)
                        b["club"] = clubs[n]
                cs = club_tracker.summary(list(clubs.values()), right_handed)
                extras["ball_flight"]["club"] = _safe_json(cs) if cs else None
                extras["ball_flight"]["right_handed"] = bool(right_handed)
        except Exception:
            traceback.print_exc()
        for sw in swings:
            if sw["n"] in ball_by_n:
                sw["ball"] = _safe_json(ball_by_n[sw["n"]])
        if not swings and 1 in ball_by_n:
            extras["ball_single"] = _safe_json(ball_by_n[1])
        # which body metrics go with where the ball starts / launches, swing to swing
        try:
            from core.consistency import ball_links
            bl = ball_links(swings, {m["key"]: m["label"] for m in metrics}, {m["key"]: m["unit"] for m in metrics})
            extras["ball_links"] = _safe_json(bl) if bl else None
        except Exception:
            traceback.print_exc()

    prog(0.8, f"{label}Drawing the annotated video…")
    try:
        annotated_dir = ROOT / "data" / "annotated"
        annotated_dir.mkdir(parents=True, exist_ok=True)
        out_path = str(annotated_dir / f"{job_id}{tag}.mp4")
        if sport == "golf":
            # coach video: only the swings, paused callouts with ticks/crosses, hand path
            from core.coach_overlay import annotate_golf
            fac = float(time.get("factor") or 1)
            def _bl(n):
                b = ball_by_n.get(n)
                if not b or not b.get("found"):
                    return None
                b = dict(b, t0_ms=b["t_impact"] * 1000 / fac)
                if (extras.get("ball_flight") or {}).get("reference") == "range":
                    b["start_range_deg"] = b["start_deg"]
                return b
            sw_in = [{"n": sw["n"], "start": sw["start"], "end": sw["end"],
                      "phases": {p["name"]: p["frame"] for p in sw["phases"]}, "values": sw.get("values") or {},
                      "ball": _bl(sw["n"])}
                     for sw in swings] or [{"n": 1, "start": 0, "end": len(frames),
                                            "phases": {p["name"]: p["frame"] for p in phases_out},
                                            "values": {m["key"]: m["value"] for m in metrics},
                                            "ball": _bl(1)}]
            info = annotate_golf(path, out_path, frames, sw_in, metrics, extras.get("view") or view)
            if info:
                video_url, fps_val, times = f"/api/video/{job_id}{tag}", info["fps"], info["times"]
        else:
            from core.video_annotator import annotate_video
            out_fps = annotate_video(path, out_path, frames, result.phases, metrics, sport)
            if out_fps:
                video_url = f"/api/video/{job_id}{tag}"
                fps_val = out_fps        # phase frame k is at k / out_fps seconds in the annotated video
    except Exception:
        traceback.print_exc()          # annotation failure is non-fatal — results still delivered

    # seconds into the annotated video for every phase (pauses make frame / fps inexact)
    tt = (lambda i: round(times[i], 3) if times and 0 <= i < len(times) else None)
    for ph in phases_out:
        ph["t"] = tt(ph["frame"])
    for sw in swings:
        for ph in sw["phases"]:
            ph["t"] = tt(ph["frame"])
        sw["t0"], sw["t1"] = tt(sw["start"]), tt(min(sw["end"], len(frames)) - 1)
    extras["swings"] = swings

    return {
        "ok": True, "view": extras.get("view") or view, "result": result, "metrics": metrics, "extras": extras,
        "quality": quality, "fps": round(fps_val, 2), "time_scale": time, "total": total, "detected": detected,
        "video_url": video_url, "phases": phases_out,
    }


def _merge(runs: list, failed: list) -> dict:
    """Combine the analyses of several videos (golf: face-on + down-the-line) into one report.
    Metrics both videos measure are kept from each, labelled by camera view."""
    multi = len(runs) > 1
    counts = {}
    for r in runs:
        for m in r["metrics"]:
            counts[m["key"]] = counts.get(m["key"], 0) + 1
    metrics, measured = [], set()
    for r in runs:
        word = VIEW_WORDS.get(r["view"], r["view"] or "")
        for m in r["metrics"]:
            measured.add(m["key"])
            m = dict(m)
            if counts[m["key"]] > 1:
                m["key"] = f'{m["key"]}__{r["view"]}'
                m["label"] = f'{m["label"]} ({word})'
            metrics.append(m)

    supplied = {VIEW_WORDS.get(r["view"], "") for r in runs}
    unavailable, seen = [], set()
    for r in runs:
        for u in r["extras"].get("unavailable", []):
            if u["key"] in measured or u["key"] in seen:
                continue
            u = dict(u)
            if any(f"Needs a {w} video" in u["reason"] for w in supplied if w):
                u["reason"] = "Couldn't measure reliably on these swings"
            seen.add(u["key"]); unavailable.append(u)

    notes = []
    for r in runs:
        for n in r["extras"].get("view_notes", []):
            if multi and "need a" in n and "video" in n:
                continue          # the other video covers these
            if n not in notes:
                notes.append(n)
    for f in failed:
        notes.append(f'The {VIEW_WORDS.get(f["view"], "")} video couldn\'t be analyzed: ' + " ".join(f["reasons"]))
    if multi:
        notes.append("Face-on and down-the-line metrics come from two separate videos — unless you filmed one "
                     "swing with two cameras, they describe two different swings.")

    first = runs[0]
    score, fix_m, strength_m = _goal_summary(metrics)
    if fix_m:
        summary = f"Priority fix for your goal: {fix_m['label']} — {fix_m['fix']}"
    elif metrics:
        summary = ("Every measured metric is inside its target range for your goal."
                   if all(m["in_range"] for m in metrics) else
                   "No major fix for your goal — the metrics outside their range are low-priority "
                   "or not yet calibrated for phone video; see the list below.")
    else:
        summary = str(first["result"].summary or "")
    levels = ["good", "fair", "poor"]
    worst = max((r["quality"] for r in runs), key=lambda q: levels.index(q.get("level", "good")))
    extras = dict(first["extras"])
    # consistency across swings, per video and combined
    cons = [(r, r["extras"].get("consistency")) for r in runs if r["extras"].get("consistency")]
    consistency = None
    if cons:
        rows = []
        for r, c in cons:
            word = VIEW_WORDS.get(r["view"], "")
            for row in c["metrics"]:
                row = dict(row)
                if multi:
                    row["label"] = f'{row["label"]} ({word})'
                rows.append(row)
        scores = [c["score"] for _, c in cons if c.get("score") is not None]
        consistency = {"score": int(round(sum(scores) / len(scores))) if scores else None,
                       "swings": [c["swings"] for _, c in cons], "metrics": rows, "note": cons[0][1]["note"]}
    # which variation matters: spread vs pros crossed with what goes with the ball
    links = next((r["extras"]["ball_links"] for r in runs if r["extras"].get("ball_links")), None)
    if consistency:
        from core.consistency import fix_first
        consistency["fix_first"] = fix_first(consistency["metrics"], links["links"] if links else None)
    vbp = [dict(r["extras"]["variation_by_phase"], view=r["view"], view_label=VIEW_WORDS.get(r["view"], ""))
           for r in runs if r["extras"].get("variation_by_phase")]
    extras.pop("swings", None)
    extras.pop("ball_single", None)
    extras["ball_links"] = links
    extras["variation_by_phase"] = vbp or None
    extras["ball_flight"] = next((r["extras"]["ball_flight"] for r in runs if r["extras"].get("ball_flight")), None)
    extras.update({
        "consistency": consistency,
        "view": "both" if multi else first["view"],
        "view_notes": notes,
        "unavailable": unavailable,
        "goal_cues": next((r["extras"].get("goal_cues") for r in runs if r["extras"].get("goal_cues")), []),
    })
    return {
        "status": "complete", "progress": 100, "step": "Done",
        "sport": str(first["result"].sport),
        "frames_total": int(sum(r["total"] for r in runs)),
        "frames_detected": int(sum(r["detected"] for r in runs)),
        "summary": summary, "score": score,
        "priority_fix_key": fix_m["key"] if fix_m else None,
        "strength_key": strength_m["key"] if strength_m else None,
        **extras,
        "quality": {**worst, "warnings": sorted({w for r in runs for w in r["quality"].get("warnings", [])})},
        # first video, for older clients
        "annotated_video_url": first["video_url"], "fps": first["fps"], "phases": first["phases"],
        "time_scale": first.get("time_scale"),
        "videos": [{"view": r["view"], "label": VIEW_WORDS.get(r["view"], "Your swing").capitalize() if r["view"] in VIEW_WORDS else "Your swing",
                    "url": r["video_url"], "fps": r["fps"], "phases": r["phases"], "frames_total": r["total"],
                    "time_scale": r.get("time_scale"), "swings": r["extras"].get("swings") or [],
                    "ball_flight": r["extras"].get("ball_flight"), "ball": r["extras"].get("ball_single")}
                   for r in runs],
        "metrics": metrics,
    }


def _run_job(job_id: str, items: list, sport: str, club_type: Optional[str], goal: Optional[str],
             capture_fps: Optional[float] = None):
    """Background worker: analyse each uploaded video, then merge into one report."""
    try:
        runs, failed = [], []
        n = len(items)
        for k, (path, view, tag) in enumerate(items):
            label = f"{VIEW_WORDS.get(view, 'Video').capitalize()} video ({k + 1}/{n}): " if n > 1 else ""
            r = _analyze_one(job_id, path, tag, sport, club_type, goal, view,
                             5 + 85 * k / n, 5 + 85 * (k + 1) / n, label, capture_fps)
            (runs if r["ok"] else failed).append(r)
        if not runs:
            jobs[job_id] = {"status": "error", "progress": 0, "step": "Video not usable",
                            "error": "We couldn't analyze " + ("these videos. " if n > 1 else "this video. ")
                                     + " ".join(dict.fromkeys(x for f in failed for x in f["reasons"])),
                            "quality": failed[0]["quality"]}
            return
        jobs[job_id].update({"progress": 95, "step": "Building report…"})
        report = _merge(runs, failed)
        report.update({"club_type": club_type, "goal": goal, "job_id": job_id, "score_version": SCORE_VERSION})
        owner = JOB_OWNER.get(job_id)
        if owner:
            try:
                save_analysis(job_id, owner, _safe_json(report))
                report["saved"] = True
            except Exception:   # noqa: BLE001 — a failed save shouldn't lose the report
                report["saved"] = False
        jobs[job_id] = report
    except Exception as exc:  # noqa: BLE001
        jobs[job_id] = {"status": "error", "progress": 0, "step": "Analysis failed",
                        "error": str(exc), "traceback": traceback.format_exc()}


def _run_analysis(job_id: str, video_path: str, sport: str, club_type: Optional[str],
                  goal: Optional[str], view: Optional[str] = None):
    """Single-video entry point (kept for scripts and tests)."""
    _run_job(job_id, [(video_path, view, "")], sport, club_type, goal)


# ---------------------------------------------------------------------------
# Demo data helpers
# ---------------------------------------------------------------------------

def _golf_demo(club_type: str, goal: str) -> dict:
    return {
        "status":              "complete",
        "progress":            100,
        "sport":               "golf",
        "club_type":           club_type,
        "goal":                goal,
        "frames_total":        142,
        "frames_detected":     138,
        "score":               50,
        "annotated_video_url": None,
        "fps":                 30.0,
        "summary": (
            "Strength: Shoulder Rotation Arc (225.9° — above pro average). "
            "Priority fix: Spine Tilt at address. Push hips back and tilt chest toward the ball "
            "until you feel tension in your hamstrings. This single change will cascade into "
            "better X-factor, swing plane, and impact position."
        ),
        "phases": [
            {"name": "address",          "frame": 15,  "conf": 0.94},
            {"name": "top_of_backswing", "frame": 48,  "conf": 0.88},
            {"name": "impact",           "frame": 72,  "conf": 0.91},
            {"name": "finish",           "frame": 110, "conf": 0.85},
        ],
        "metrics": [
            {
                "key": "spine_tilt_address",
                "label": "Spine Tilt (Address)",
                "value": 0.8,
                "unit": "°",
                "pro_avg": 31.2,
                "pro_range": [24.0, 38.4],
                "in_range": False,
                "score": int(round(_metric_score(0.8, (24.0, 38.4), True) * 100)),
                "delta": -30.4,
                "higher_is_better": True,
                "explanation": (
                    "Forward lean from the hips at address sets your swing plane and enables the "
                    "downswing sequencing. Elite players average 28–35° of forward tilt at setup "
                    "(Burden & Grimshaw 1994). Insufficient tilt forces a steep, arm-dominant swing."
                ),
                "fix": (
                    "Push hips back and tilt chest toward the ball until you feel tension in your "
                    "hamstrings. Check in a mirror: your belt buckle should point slightly toward "
                    "the ground at address."
                ),
            },
            {
                "key": "x_factor",
                "label": "X-Factor (Hip–Shoulder Sep.)",
                "value": 42.1,
                "unit": "°",
                "pro_avg": 46.8,
                "pro_range": [38.0, 56.0],
                "in_range": True,
                "score": 100,
                "delta": -4.7,
                "higher_is_better": True,
                "explanation": (
                    "Hip-to-shoulder separation at the top of the backswing (McLean 1992). "
                    "This 'coiling' stores elastic energy in the torso — the primary source of "
                    "clubhead speed in elite ball strikers. Each extra 10° adds ~6-8 mph of swing speed."
                ),
                "fix": (
                    "Let the left shoulder fully rotate behind the ball while keeping the hips "
                    "from over-rotating. Feel like you're 'winding up' your torso against a "
                    "firm lower body."
                ),
            },
            {
                "key": "knee_flex_address",
                "label": "Knee Flex (Address)",
                "value": 3.2,
                "unit": "°",
                "pro_avg": 16.2,
                "pro_range": [10.0, 24.0],
                "in_range": False,
                "score": int(round(_metric_score(3.2, (10.0, 24.0), True) * 100)),
                "delta": -13.0,
                "higher_is_better": True,
                "explanation": (
                    "Knee flexion at address enables proper hip hinge and athletic posture. "
                    "Too straight (< 10°) causes early extension and loss of posture during the swing. "
                    "Tour average is 14-18° (Burden & Grimshaw 1994)."
                ),
                "fix": (
                    "Soften the knees until you feel slight pressure on the quads — imagine "
                    "sitting back lightly on a tall stool. Don't squat; just unlock the knees."
                ),
            },
            {
                "key": "shoulder_arc",
                "label": "Shoulder Rotation Arc",
                "value": 225.9,
                "unit": "°",
                "pro_avg": 206.0,
                "pro_range": [185.0, 230.0],
                "in_range": True,
                "score": 100,
                "delta": 19.9,
                "higher_is_better": True,
                "explanation": (
                    "Total shoulder rotation from address through finish. High arc indicates full "
                    "commitment through the ball and excellent follow-through. Tour pros average "
                    "195-220° — your 225.9° is excellent."
                ),
                "fix": (
                    "Keep this up! Your follow-through is a genuine strength. Focus on matching "
                    "it with the spine tilt and knee flex improvements."
                ),
            },
        ],
    }


def _baseball_demo(goal: str) -> dict:
    return {
        "status":              "complete",
        "progress":            100,
        "sport":               "baseball",
        "club_type":           None,
        "goal":                goal,
        "frames_total":        89,
        "frames_detected":     85,
        "score":               67,
        "annotated_video_url": None,
        "fps":                 30.0,
        "summary": (
            "Strength: Hip-Shoulder Separation (47.2° — in pro range). "
            "Priority fix: Shoulder Tilt at contact — keep the back shoulder above "
            "the front to maintain proper bat path and attack angle."
        ),
        "phases": [
            {"name": "stance",   "frame": 10,  "conf": 0.92},
            {"name": "load",     "frame": 28,  "conf": 0.87},
            {"name": "contact",  "frame": 51,  "conf": 0.95},
            {"name": "follow_through", "frame": 78, "conf": 0.83},
        ],
        "metrics": [
            {
                "key": "hip_shoulder_separation_contact",
                "label": "Hip–Shoulder Separation (Contact)",
                "value": 47.2,
                "unit": "°",
                "pro_avg": 44.0,
                "pro_range": [32.0, 58.0],
                "in_range": True,
                "score": 100,
                "delta": 3.2,
                "higher_is_better": True,
                "explanation": "Rotational power source — hip leads shoulder through the hitting zone (Welch et al. 1995).",
                "fix": "Solid separation — maintain this. Lead with the hips before the hands.",
            },
            {
                "key": "shoulder_tilt_contact",
                "label": "Shoulder Tilt (Contact)",
                "value": 8.3,
                "unit": "°",
                "pro_avg": 18.0,
                "pro_range": [12.0, 26.0],
                "in_range": False,
                "score": int(round(_metric_score(8.3, (12.0, 26.0), True) * 100)),
                "delta": -9.7,
                "higher_is_better": True,
                "explanation": "Back shoulder above front at contact creates proper upward attack angle and bat path through the zone (Escamilla et al. 2009).",
                "fix": "Feel like you're hitting 'through' a low pitch — keep the back elbow below the front shoulder at contact.",
            },
            {
                "key": "hip_rotation_arc",
                "label": "Hip Rotation Arc",
                "value": 94.5,
                "unit": "°",
                "pro_avg": 92.0,
                "pro_range": [75.0, 110.0],
                "in_range": True,
                "score": 100,
                "delta": 2.5,
                "higher_is_better": True,
                "explanation": "Total hip rotation from load to contact. Drives bat speed via kinematic chain (Driveline Baseball).",
                "fix": "Hip rotation is excellent. Pair it with improved shoulder tilt for maximum bat path efficiency.",
            },
        ],
    }


def _softball_demo(goal: str) -> dict:
    """Demo softball result. Pro ranges come from softball.json (all provisional),
    including the goal-dependent hand-path target."""
    ref = json.loads((ROOT / "data" / "pro_refs" / "softball.json").read_text())
    for key, fields in (ref.get("goal_overrides") or {}).get(goal or "", {}).items():
        ref[key] = {**ref[key], **fields}

    def _m(key, label, value, unit, explanation, fix):
        r = ref[key]
        lo, hi = r["range"]
        return {
            "key": key, "label": label, "value": value, "unit": unit,
            "pro_avg": r["avg"], "pro_range": [lo, hi],
            "in_range": lo <= value <= hi,
            "score": int(round(_metric_score(value, (lo, hi), True) * 100)),
            "provisional": r.get("verified", True) is False,
            "delta": round(value - r["avg"], 1), "higher_is_better": True,
            "explanation": explanation, "fix": fix,
        }

    metrics = [
        _m("hip_shoulder_separation_contact", "Hip–Shoulder Separation (Contact)", 41.5, "°",
           "Hips open before the shoulders — that lag is where bat speed comes from.",
           "Good separation — keep leading with the hips before the hands."),
        _m("shoulder_tilt_contact", "Shoulder Tilt at Contact", 24.6, "% of torso height",
           "Back-shoulder drop at contact. A flatter fastpitch pitch plane needs less drop than baseball.",
           "Keep the shoulders closer to level — dumping the back shoulder puts the bat under rise balls."),
        _m("hip_rotation_arc", "Hip Rotation Arc", 91.0, "°",
           "Total hip rotation from stance through finish.",
           "Full rotation — nice weight transfer to the front side."),
        _m("hand_path_angle", "Hand Path into Contact", -9.5, "°",
           "Direction the hands travel over the last ~60 ms before contact (+ up, − down). "
           "Measured from the wrists, not the bat; needs a side-on camera.",
           "You're chopping down into contact more than your goal calls for. "
           "Feel the barrel stay on the pitch plane longer — 'through the ball', not 'down at it'."),
    ]
    score = int(round(sum(m["score"] for m in metrics) / len(metrics)))
    return {
        "status": "complete", "progress": 100, "sport": "softball",
        "club_type": None, "goal": goal,
        "frames_total": 96, "frames_detected": 93,
        "score": score, "annotated_video_url": None, "fps": 30.0,
        "summary": (
            "Strength: Hip–Shoulder Separation. Priority fix: Hand Path into Contact — "
            "you're chopping down at the ball instead of matching the flat fastpitch plane."
        ),
        "phases": [
            {"name": "stance",  "frame": 9,  "conf": 0.91},
            {"name": "load",    "frame": 31, "conf": 0.84},
            {"name": "contact", "frame": 52, "conf": 0.93},
            {"name": "finish",  "frame": 85, "conf": 0.80},
        ],
        "metrics": metrics,
    }


def _tennis_demo(goal: str) -> dict:
    return {
        "status":              "complete",
        "progress":            100,
        "sport":               "tennis",
        "club_type":           None,
        "goal":                goal,
        "frames_total":        67,
        "frames_detected":     64,
        "score":               67,
        "annotated_video_url": None,
        "fps":                 30.0,
        "summary": (
            "Strength: Hip-Shoulder Separation at contact. "
            "Priority fix: Racket Drop — get the racket head below the wrist earlier for "
            "more topspin and power generation."
        ),
        "phases": [
            {"name": "ready_position",  "frame": 8,  "conf": 0.90},
            {"name": "unit_turn",       "frame": 22, "conf": 0.85},
            {"name": "contact",         "frame": 44, "conf": 0.93},
            {"name": "follow_through",  "frame": 62, "conf": 0.88},
        ],
        "metrics": [
            {
                "key": "hip_shoulder_separation_contact",
                "label": "Hip–Shoulder Separation (Contact)",
                "value": 36.8,
                "unit": "°",
                "pro_avg": 38.0,
                "pro_range": [28.0, 50.0],
                "in_range": True,
                "score": 100,
                "delta": -1.2,
                "higher_is_better": True,
                "explanation": "Coil-and-release drives racket head acceleration on the forehand (Elliott et al. 2003).",
                "fix": "Very close to pro average. Drive the hip rotation a beat before the shoulder uncoils.",
            },
            {
                "key": "racket_drop_pct",
                "label": "Racket Drop (Low-to-High %)",
                "value": 61.0,
                "unit": "%",
                "pro_avg": 82.0,
                "pro_range": [65.0, 95.0],
                "in_range": False,
                "score": int(round(_metric_score(61.0, (65.0, 95.0), True) * 100)),
                "delta": -21.0,
                "higher_is_better": True,
                "explanation": "Percentage of swing path where racket head is below wrist — the driver of topspin and RPM (Landlinger et al. 2010).",
                "fix": "Drop the racket head early in the forward swing — the butt of the grip should point at the net briefly before accelerating upward.",
            },
            {
                "key": "finish_shoulder_hip_sep",
                "label": "Follow-Through Shoulder/Hip Sep.",
                "value": 38.5,
                "unit": "°",
                "pro_avg": 35.0,
                "pro_range": [22.0, 50.0],
                "in_range": True,
                "score": 100,
                "delta": 3.5,
                "higher_is_better": True,
                "explanation": "Shoulder-hip differential at finish. Full rotation through the ball prevents deceleration before contact (Elliott et al. 2003).",
                "fix": "Great finish position — you're fully unwinding through the shot.",
            },
        ],
    }


# Saved history made with an older scoring rule is re-scored once at startup.
try:
    _rescore_saved()
except Exception:   # noqa: BLE001
    traceback.print_exc()
