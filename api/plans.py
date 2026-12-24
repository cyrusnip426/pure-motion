"""
Practice plans: one focus at a time, picked from the player's own data.

How the focus is chosen (per club):
  1. a measurement that goes with where the ball starts or how it launches
     (strong correlation over 8+ tracked swings) AND is outside its target range;
  2. otherwise the latest session's biggest goal-weighted miss (same rule as the report's
     "priority fix"), skipping low-priority metrics.
Only metrics that have a drill in the library are offered.

A plan = the focus metric, where it was (baseline), where it should get to (target: the edge
of the pro range on the good side), a drill, six practice sessions over two weeks, and a check
after each week: film again. Every saved session for the club after the plan started is
plotted against the baseline and the target automatically.
"""
from __future__ import annotations

import json
import secrets
import time
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from api import accounts as A

router = APIRouter()
ROOT = Path(__file__).resolve().parent.parent
PRIORITY_WEIGHTS = {"critical": 3.0, "high": 2.0, "medium": 1.0, "low": 0.5}
SESSIONS = 6
WEEKS = 2
DAY = 86400


def init_plans():
    with A._db() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS plans (
            id          TEXT PRIMARY KEY,
            user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            club        TEXT,
            metric      TEXT NOT NULL,          -- report metric key (may carry __view)
            label       TEXT NOT NULL,
            unit        TEXT,
            view        TEXT,
            direction   TEXT NOT NULL,          -- 'lower' | 'higher'
            baseline    REAL NOT NULL,
            target      REAL NOT NULL,
            drills      TEXT NOT NULL,          -- JSON list of drill ids
            reason      TEXT,
            created_at  REAL NOT NULL,
            ended_at    REAL,
            status      TEXT NOT NULL DEFAULT 'active'   -- active | done | dropped
        );
        CREATE INDEX IF NOT EXISTS plans_user ON plans(user_id, club, status);
        CREATE TABLE IF NOT EXISTS plan_log (
            plan_id     TEXT NOT NULL REFERENCES plans(id) ON DELETE CASCADE,
            slot        INTEGER NOT NULL,       -- practice session 1..6
            done_at     REAL NOT NULL,
            PRIMARY KEY (plan_id, slot)
        );
        """)


def _drills():
    try:
        return json.loads((ROOT / "data" / "drills" / "golf.json").read_text(encoding="utf-8"))["drills"]
    except Exception:          # noqa: BLE001
        return []


def _drills_for(base_key, direction, club, when=None):
    want = when or ("high" if direction == "lower" else "low")     # a drill that fixes "too high" brings the number down
    kind = "putter" if club == "putter" else "full"
    out = []
    for d in _drills():
        if d.get("clubs") and kind not in d["clubs"]:
            continue
        for f in d.get("fixes", []):
            if f.get("metric") == base_key and f.get("when") in (want, None, "any"):
                out.append({"id": d["id"], "name": d["name"], "reps": d.get("reps", ""), "fix": f.get("label", "")})
                break
    return out


def _sessions(con, uid, club):
    rows = con.execute("SELECT id, created_at, report FROM analyses WHERE user_id = ? AND club IS ? "
                       "ORDER BY created_at DESC", (uid, club)).fetchall()
    return [(r["id"], r["created_at"], json.loads(r["report"])) for r in rows]


def _club_summary(rep):
    for v in rep.get("videos") or []:
        c = (v.get("ball_flight") or {}).get("club")
        if c:
            return c, (v.get("ball_flight") or {}).get("right_handed", True)
    return None, True


def _metric(rep, key):
    """A report's value for a plan metric: a normal metric, or face-to-path from the club tracker."""
    if key == "face_to_path":
        c, _ = _club_summary(rep)
        return None if not c else {"key": key, "value": c["face_to_path"], "spread": None}
    return next((x for x in rep.get("metrics", []) if x["key"] == key), None)


def _direction(m):
    """Which way to move and the target (the near edge of the target range).
    Only measurements outside their range get a plan."""
    lo, hi = m["pro_range"]
    v = m["value"]
    if v > hi:
        return "lower", hi
    if v < lo:
        return "higher", lo
    return None, None


def _candidates(con, uid, club, limit=3):
    sess = _sessions(con, uid, club)
    if not sess:
        return []
    latest = sess[0][2]
    by_key = {m["key"]: m for m in latest.get("metrics", [])}
    cands = {}

    # 1. what moves the ball
    try:
        ins = A.insights_data(uid, club)
        links = [l for l in ins["ball"]["links"] if abs(l["r"]) >= 0.4 and l["n"] >= 8]
    except Exception:          # noqa: BLE001
        links = []
    for l in links:
        m = by_key.get(l["key"]) or next((x for k, x in by_key.items() if k.split("__")[0] == l["key"]), None)
        if not m:
            continue
        direction, target = _direction(m)
        if not direction:
            continue
        drills = _drills_for(l["key"], direction, club)
        if not drills or m["key"] in cands:
            continue
        d = l["per_sd_deg"]
        what = (f"your ball starts {abs(d):.1f}° further {'right' if d > 0 else 'left'}" if l["what"] == "start"
                else f"it launches {abs(d):.1f}° {'higher' if d > 0 else 'lower'}")
        cands[m["key"]] = {
            "metric": m["key"], "label": m["label"], "unit": m.get("unit", ""), "view": m.get("view"),
            "direction": direction, "current": m["value"], "target": target, "drills": drills,
            "source": "ball", "rank": 10 + abs(l["r"]),
            "reason": f"Over your last {l['n']} tracked swings, when your {m['label'].split(' (')[0].lower()} is "
                      f"{l['metric_sd']:g}{_u(m.get('unit'))} higher, {what}. It's also outside the target range."}

    # 1b. the clubface: a clear face-to-path problem seen on 2+ clean clubhead tracks
    c, rh = _club_summary(latest)
    if c and c.get("swings", 0) >= 2 and abs(c["face_to_path"]) >= 4:
        ftp = c["face_to_path"]
        open_face = (ftp > 0) == bool(rh)
        drills = _drills_for("face_to_path", None, club, when="high" if open_face else "low")
        if drills:
            cands["face_to_path"] = {
                "metric": "face_to_path", "label": "Face to path", "unit": "°", "view": "down_the_line",
                "direction": "lower" if ftp > 0 else "higher", "current": ftp, "target": 2.0 if ftp > 0 else -2.0,
                "drills": drills, "source": "club", "rank": 10.5 + min(abs(ftp), 15) / 30,
                "reason": f"On {c['swings']} clean swings your clubface was about {abs(ftp):.0f}° {c.get('face_word', 'off the path')} "
                          f"(club path {abs(c['path_deg']):.1f}° {c.get('path_word', '')}). That's what makes a {c['curve']}: "
                          f"the face, more than the path, is the fix. Experimental: estimated from start line and club path."}

    # 2. the latest session's biggest goal-weighted misses
    w = lambda m: PRIORITY_WEIGHTS.get(m.get("priority", "medium"), 1.0)
    for m in sorted(latest.get("metrics", []), key=lambda m: -w(m) * (100 - (m.get("score") or 100))):
        if (m.get("score") or 100) >= 100 or m.get("priority") == "low" or m["key"] in cands:
            continue
        direction, target = _direction(m)
        if not direction:
            continue
        drills = _drills_for(m["key"].split("__")[0], direction, club)
        if not drills:
            continue
        pct = m.get("pro_pct")
        beyond = (100 - pct) if (pct is not None and direction == "lower") else pct
        cands[m["key"]] = {
            "metric": m["key"], "label": m["label"], "unit": m.get("unit", ""), "view": m.get("view"),
            "direction": direction, "current": m["value"], "target": target, "drills": drills,
            "source": "score", "rank": w(m) * (100 - m["score"]) / 100,
            "reason": f"Your biggest miss for your goal last session (score {m['score']})"
                      + (f": {'more' if direction == 'lower' else 'less'} than {100 - beyond}% of tour pros." if beyond is not None else ".")}
    out = sorted(cands.values(), key=lambda c: -c["rank"])[:limit]
    for c in out:
        c.pop("rank", None)
    return out


def _u(unit):
    return "°" if unit in ("degrees", "°") else ("%" if (unit or "").startswith("%") else (" " + unit if unit else ""))


def _baseline(sess, key, before=None):
    """Average of the last (up to) two sessions' value for this metric, before a time."""
    vals = []
    for _, t, rep in sess:
        if before is not None and t > before:
            continue
        m = _metric(rep, key)
        if m and m.get("value") is not None:
            vals.append(m["value"])
        if len(vals) == 2:
            break
    return sum(vals) / len(vals) if vals else None


def _plan_out(con, p, uid):
    p = dict(p)
    p["drills"] = json.loads(p["drills"])
    lib = {d["id"]: d for d in _drills()}
    p["drill_info"] = [{"id": i, "name": lib.get(i, {}).get("name", i), "reps": lib.get(i, {}).get("reps", ""),
                        "feel": lib.get(i, {}).get("feel", "")} for i in p["drills"]]
    p["log"] = {r["slot"]: r["done_at"] for r in con.execute("SELECT slot, done_at FROM plan_log WHERE plan_id = ?", (p["id"],))}
    sess = _sessions(con, uid, p["club"])
    checks = []
    for aid, t, rep in reversed(sess):
        if t < p["created_at"]:
            continue
        m = _metric(rep, p["metric"])
        if not m:
            continue
        bf = next((v.get("ball_flight") for v in rep.get("videos") or [] if v.get("ball_flight")), None) or {}
        checks.append({"id": aid, "t": t, "value": m["value"], "spread": m.get("spread"),
                       "start_spread": bf.get("spread_deg")})
    # start-line spread before the plan, for comparison
    before = next((next((v.get("ball_flight") for v in rep.get("videos") or [] if v.get("ball_flight")), None) or {}
                   for _, t, rep in sess if t < p["created_at"]), {})
    p["checks"] = checks
    p["start_spread_before"] = before.get("spread_deg")
    week = int((time.time() - p["created_at"]) // (7 * DAY)) + 1
    p["week"] = min(week, WEEKS)
    p["overdue"] = week > WEEKS
    p["sessions"] = SESSIONS
    if checks:
        last = checks[-1]["value"]
        span = p["baseline"] - p["target"]
        got = (p["baseline"] - last) / span if abs(span) > 1e-9 else 0
        p["progress"] = round(max(-1.0, min(1.5, got)), 2)      # 0 = baseline, 1 = target reached
        p["reached"] = (last <= p["target"]) if p["direction"] == "lower" else (last >= p["target"])
    else:
        p["progress"], p["reached"] = None, False
    return p


# ------------------------------------------------------------------ endpoints
@router.get("/api/plan")
def get_plan(request: Request, club: Optional[str] = None):
    u = A.require_user(request)
    with A._db() as con:
        row = con.execute("SELECT * FROM plans WHERE user_id = ? AND club IS ? AND status = 'active' "
                          "ORDER BY created_at DESC LIMIT 1", (u["id"], club)).fetchone()
        if row:
            return {"plan": _plan_out(con, row, u["id"]), "candidates": []}
        past = con.execute("SELECT label, status, created_at, ended_at FROM plans WHERE user_id = ? AND club IS ? "
                           "ORDER BY created_at DESC LIMIT 5", (u["id"], club)).fetchall()
        return {"plan": None, "candidates": _candidates(con, u["id"], club), "past": [dict(r) for r in past]}


class PlanIn(BaseModel):
    club: Optional[str] = None
    metric: str


@router.post("/api/plan")
def start_plan(body: PlanIn, request: Request):
    u = A.require_user(request)
    with A._lock, A._db() as con:
        cands = {c["metric"]: c for c in _candidates(con, u["id"], body.club, limit=20)}
        c = cands.get(body.metric)
        if not c:
            raise HTTPException(400, "That measurement isn't a current focus option for this club.")
        sess = _sessions(con, u["id"], body.club)
        base = _baseline(sess, c["metric"]) or c["current"]
        now = time.time()
        con.execute("UPDATE plans SET status = 'dropped', ended_at = ? WHERE user_id = ? AND club IS ? AND status = 'active'",
                    (now, u["id"], body.club))
        pid = secrets.token_hex(6)
        con.execute("""INSERT INTO plans (id, user_id, club, metric, label, unit, view, direction, baseline, target,
                       drills, reason, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (pid, u["id"], body.club, c["metric"], c["label"], c["unit"], c["view"], c["direction"],
                     round(base, 2), c["target"], json.dumps([d["id"] for d in c["drills"][:2]]), c["reason"], now))
        row = con.execute("SELECT * FROM plans WHERE id = ?", (pid,)).fetchone()
        return {"plan": _plan_out(con, row, u["id"])}


class LogIn(BaseModel):
    slot: int
    done: bool


def _own_plan(con, pid, uid):
    row = con.execute("SELECT * FROM plans WHERE id = ? AND user_id = ?", (pid, uid)).fetchone()
    if not row:
        raise HTTPException(404, "Plan not found")
    return row


@router.put("/api/plan/{pid}/log")
def log_practice(pid: str, body: LogIn, request: Request):
    u = A.require_user(request)
    if not 1 <= body.slot <= SESSIONS:
        raise HTTPException(400, "Unknown practice session")
    with A._lock, A._db() as con:
        _own_plan(con, pid, u["id"])
        if body.done:
            con.execute("INSERT OR REPLACE INTO plan_log (plan_id, slot, done_at) VALUES (?,?,?)", (pid, body.slot, time.time()))
        else:
            con.execute("DELETE FROM plan_log WHERE plan_id = ? AND slot = ?", (pid, body.slot))
        return {"ok": True}


class EndIn(BaseModel):
    status: str


@router.post("/api/plan/{pid}/end")
def end_plan(pid: str, body: EndIn, request: Request):
    u = A.require_user(request)
    if body.status not in ("done", "dropped"):
        raise HTTPException(400, "status must be done or dropped")
    with A._lock, A._db() as con:
        _own_plan(con, pid, u["id"])
        con.execute("UPDATE plans SET status = ?, ended_at = ? WHERE id = ?", (body.status, time.time(), pid))
        return {"ok": True}
