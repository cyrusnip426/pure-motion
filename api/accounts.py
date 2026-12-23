"""
Accounts, sessions and swing history for Pure Motion.

Storage: one SQLite file, data/pure_motion.db (created on first run).
Passwords: scrypt (Python standard library), per-user random salt, never stored
or logged in plain text. Sessions: a random 256-bit token in an HttpOnly cookie;
only its SHA-256 is stored, so a leaked database can't be used to log in.
Every history endpoint only ever returns the logged-in user's own rows.
"""

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.environ.get("PURE_MOTION_DB") or ROOT / "data" / "pure_motion.db")   # tests point this elsewhere
COOKIE = "pm_session"
SESSION_DAYS = 30
SCRYPT = dict(n=2 ** 14, r=8, p=1, dklen=32)   # ~16 MB, ~50 ms per hash

router = APIRouter()
_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
@contextmanager
def _db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db():
    with _db() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            email       TEXT NOT NULL UNIQUE COLLATE NOCASE,
            name        TEXT NOT NULL,
            pw_hash     TEXT NOT NULL,
            created_at  REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sessions (
            token_hash  TEXT PRIMARY KEY,
            user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            created_at  REAL NOT NULL,
            expires_at  REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS analyses (
            id          TEXT PRIMARY KEY,
            user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            created_at  REAL NOT NULL,
            sport       TEXT, club TEXT, goal TEXT, view TEXT,
            score       INTEGER, consistency INTEGER, swings INTEGER,
            summary     TEXT,
            report      TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_analyses_user ON analyses(user_id, created_at);
        CREATE TABLE IF NOT EXISTS metric_values (
            analysis_id TEXT NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
            user_id     INTEGER NOT NULL,
            created_at  REAL NOT NULL,
            club        TEXT, key TEXT NOT NULL, label TEXT, unit TEXT,
            value       REAL, lo REAL, hi REAL, higher_is_better INTEGER,
            provisional INTEGER, swings INTEGER, spread REAL
        );
        CREATE INDEX IF NOT EXISTS idx_mv_user ON metric_values(user_id, club, key, created_at);
        CREATE TABLE IF NOT EXISTS shot_tags (
            analysis_id TEXT NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
            user_id     INTEGER NOT NULL,
            video       TEXT NOT NULL,          -- camera view of the clip the swing is in
            swing       INTEGER NOT NULL,       -- swing number within that clip (1-based)
            contact     TEXT,                   -- flush | thin | fat | topped | whiff
            shape       TEXT,                   -- straight | draw | fade | hook | slice | push | pull
            carry       REAL,                   -- yards, optional
            ball_speed  REAL,                   -- mph, optional
            updated_at  REAL NOT NULL,
            PRIMARY KEY (analysis_id, video, swing)
        );
        """)


# ---------------------------------------------------------------------------
# Passwords & sessions
# ---------------------------------------------------------------------------
def hash_password(pw: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(pw.encode(), salt=salt, **SCRYPT)
    return f"scrypt${SCRYPT['n']}${SCRYPT['r']}${SCRYPT['p']}${salt.hex()}${dk.hex()}"


def verify_password(pw: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, dk = stored.split("$")
        test = hashlib.scrypt(pw.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p), dklen=len(dk) // 2)
        return hmac.compare_digest(test.hex(), dk)
    except Exception:          # noqa: BLE001 — malformed hash = no match
        return False


# a fixed dummy hash so a login for an unknown email costs the same time as a real one
_DUMMY = hash_password(secrets.token_hex(8))


def _token_hash(tok: str) -> str:
    return hashlib.sha256(tok.encode()).hexdigest()


def _new_session(user_id: int, response: Response, request: Request):
    tok = secrets.token_urlsafe(32)
    now = time.time()
    with _db() as con:
        con.execute("INSERT INTO sessions VALUES (?,?,?,?)", (_token_hash(tok), user_id, now, now + SESSION_DAYS * 86400))
        con.execute("DELETE FROM sessions WHERE expires_at < ?", (now,))
    response.set_cookie(COOKIE, tok, max_age=SESSION_DAYS * 86400, httponly=True, samesite="lax",
                        secure=request.url.scheme == "https", path="/")


def current_user(request: Request) -> Optional[dict]:
    tok = request.cookies.get(COOKIE)
    if not tok:
        return None
    with _db() as con:
        row = con.execute("""SELECT u.id, u.email, u.name FROM sessions s JOIN users u ON u.id = s.user_id
                             WHERE s.token_hash = ? AND s.expires_at > ?""", (_token_hash(tok), time.time())).fetchone()
    return dict(row) if row else None


def require_user(request: Request) -> dict:
    u = current_user(request)
    if not u:
        raise HTTPException(status_code=401, detail="Please log in.")
    return u


# simple brute-force brake: 8 failed logins per email or IP per 15 minutes
_fails: dict = {}


def _throttled(key: str) -> bool:
    now = time.time()
    hits = [t for t in _fails.get(key, []) if now - t < 900]
    _fails[key] = hits
    return len(hits) >= 8


def _fail(key: str):
    _fails.setdefault(key, []).append(time.time())


EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class SignupIn(BaseModel):
    email: str
    password: str
    name: str = ""


class LoginIn(BaseModel):
    email: str
    password: str


@router.post("/api/auth/signup")
def signup(body: SignupIn, request: Request, response: Response):
    email = body.email.strip().lower()
    name = (body.name or "").strip()[:60] or email.split("@")[0]
    if not EMAIL_RE.match(email) or len(email) > 254:
        raise HTTPException(400, "Enter a valid email address.")
    if len(body.password) < 8:
        raise HTTPException(400, "Use at least 8 characters for your password.")
    if len(body.password) > 256:
        raise HTTPException(400, "That password is too long.")
    pw = hash_password(body.password)
    try:
        with _lock, _db() as con:
            cur = con.execute("INSERT INTO users (email, name, pw_hash, created_at) VALUES (?,?,?,?)",
                              (email, name, pw, time.time()))
            uid = cur.lastrowid
    except sqlite3.IntegrityError:
        raise HTTPException(409, "An account with that email already exists — log in instead.")
    _new_session(uid, response, request)
    return {"id": uid, "email": email, "name": name}


@router.post("/api/auth/login")
def login(body: LoginIn, request: Request, response: Response):
    email = body.email.strip().lower()
    ip = request.client.host if request.client else "?"
    if _throttled("e:" + email) or _throttled("i:" + ip):
        raise HTTPException(429, "Too many attempts. Wait 15 minutes and try again.")
    with _db() as con:
        row = con.execute("SELECT id, email, name, pw_hash FROM users WHERE email = ?", (email,)).fetchone()
    ok = verify_password(body.password, row["pw_hash"] if row else _DUMMY) and row is not None
    if not ok:
        _fail("e:" + email); _fail("i:" + ip)
        raise HTTPException(401, "Email or password is incorrect.")
    _new_session(row["id"], response, request)
    return {"id": row["id"], "email": row["email"], "name": row["name"]}


@router.post("/api/auth/logout")
def logout(request: Request, response: Response):
    tok = request.cookies.get(COOKIE)
    if tok:
        with _db() as con:
            con.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(tok),))
    response.delete_cookie(COOKIE, path="/")
    return {"ok": True}


@router.get("/api/auth/me")
def me(request: Request):
    u = current_user(request)
    return {"user": u}


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
def save_analysis(job_id: str, user_id: int, report: dict):
    """Store a finished report and its metric values for the progress charts."""
    now = time.time()
    cons = report.get("consistency") or {}
    swings = sum(cons.get("swings") or []) or 1
    with _lock, _db() as con:
        prev = con.execute("SELECT created_at FROM analyses WHERE id = ?", (job_id,)).fetchone()
        if prev:
            now = prev["created_at"]          # re-saving (e.g. re-scoring) keeps the original date
        con.execute("""INSERT OR REPLACE INTO analyses
            (id, user_id, created_at, sport, club, goal, view, score, consistency, swings, summary, report)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (job_id, user_id, now, report.get("sport"), report.get("club_type"), report.get("goal"),
             report.get("view"), report.get("score"), cons.get("score"), swings,
             report.get("summary"), json.dumps(report)))
        con.execute("DELETE FROM metric_values WHERE analysis_id = ?", (job_id,))
        con.executemany("""INSERT INTO metric_values VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", [
            (job_id, user_id, now, report.get("club_type"), m["key"], m["label"], m.get("unit"),
             m["value"], m["pro_range"][0], m["pro_range"][1], int(bool(m.get("higher_is_better"))),
             int(bool(m.get("provisional"))), len(m.get("swing_values") or []) or 1, m.get("spread"))
            for m in report.get("metrics", [])])


def owner_of(job_id: str) -> Optional[int]:
    with _db() as con:
        row = con.execute("SELECT user_id FROM analyses WHERE id = ?", (job_id,)).fetchone()
    return row["user_id"] if row else None


@router.get("/api/history")
def history(request: Request):
    u = require_user(request)
    with _db() as con:
        rows = con.execute("""SELECT id, created_at, sport, club, goal, view, score, consistency, swings, summary
                              FROM analyses WHERE user_id = ? ORDER BY created_at DESC LIMIT 500""", (u["id"],)).fetchall()
    return {"items": [dict(r) for r in rows]}


@router.get("/api/history/{analysis_id}")
def history_item(analysis_id: str, request: Request):
    u = require_user(request)
    with _db() as con:
        row = con.execute("SELECT report, created_at FROM analyses WHERE id = ? AND user_id = ?", (analysis_id, u["id"])).fetchone()
    if not row:
        raise HTTPException(404, "Not found")
    rep = json.loads(row["report"])
    rep["saved_at"] = row["created_at"]; rep["analysis_id"] = analysis_id
    return rep


@router.delete("/api/history/{analysis_id}")
def history_delete(analysis_id: str, request: Request):
    u = require_user(request)
    with _lock, _db() as con:
        cur = con.execute("DELETE FROM analyses WHERE id = ? AND user_id = ?", (analysis_id, u["id"]))
    if not cur.rowcount:
        raise HTTPException(404, "Not found")
    return {"ok": True}


@router.get("/api/progress")
def progress(request: Request, club: Optional[str] = None):
    """Per-metric time series for one club: values, the target band at the time, and swing counts."""
    u = require_user(request)
    q = """SELECT analysis_id, created_at, club, key, label, unit, value, lo, hi, higher_is_better, provisional, swings, spread
           FROM metric_values WHERE user_id = ?"""
    args = [u["id"]]
    if club:
        q += " AND club = ?"; args.append(club)
    q += " ORDER BY created_at"
    with _db() as con:
        rows = con.execute(q, args).fetchall()
        clubs = [r[0] for r in con.execute("SELECT DISTINCT club FROM analyses WHERE user_id = ? AND club IS NOT NULL", (u["id"],))]
        scores = con.execute("""SELECT id, created_at, score, consistency FROM analyses WHERE user_id = ?""" +
                             (" AND club = ?" if club else "") + " ORDER BY created_at", args).fetchall()
    series = {}
    for r in rows:
        base = r["key"].split("__")[0]
        s = series.setdefault(r["key"], {"key": r["key"], "base": base, "label": r["label"], "unit": r["unit"],
                                         "higher_is_better": bool(r["higher_is_better"]), "points": []})
        s["provisional"] = bool(r["provisional"])
        s["points"].append({"t": r["created_at"], "value": r["value"], "lo": r["lo"], "hi": r["hi"],
                            "id": r["analysis_id"], "swings": r["swings"], "spread": r["spread"]})
    return {"clubs": clubs, "series": list(series.values()),
            "scores": [{"t": s["created_at"], "score": s["score"], "consistency": s["consistency"], "id": s["id"]} for s in scores]}


# ---------------------------------------------------------------------------
# Shot results: what the ball did on each swing
# ---------------------------------------------------------------------------
CONTACTS = {"flush", "thin", "fat", "topped", "whiff"}
SHAPES = {"straight", "draw", "fade", "hook", "slice", "push", "pull"}
GOOD_CONTACT, GOOD_SHAPE = {"flush"}, {"straight", "draw", "fade"}


class TagIn(BaseModel):
    video: str = ""
    swing: int = 1
    contact: Optional[str] = None
    shape: Optional[str] = None
    carry: Optional[float] = None
    ball_speed: Optional[float] = None


def _own(con, analysis_id, uid):
    if not con.execute("SELECT 1 FROM analyses WHERE id = ? AND user_id = ?", (analysis_id, uid)).fetchone():
        raise HTTPException(404, "Not found")


@router.get("/api/history/{analysis_id}/tags")
def get_tags(analysis_id: str, request: Request):
    u = require_user(request)
    with _db() as con:
        _own(con, analysis_id, u["id"])
        rows = con.execute("SELECT video, swing, contact, shape, carry, ball_speed FROM shot_tags WHERE analysis_id = ?",
                           (analysis_id,)).fetchall()
    return {"tags": [dict(r) for r in rows]}


@router.put("/api/history/{analysis_id}/tags")
def put_tag(analysis_id: str, body: TagIn, request: Request):
    u = require_user(request)
    if body.contact and body.contact not in CONTACTS:
        raise HTTPException(400, "Unknown contact")
    if body.shape and body.shape not in SHAPES:
        raise HTTPException(400, "Unknown shape")
    for v, hi in ((body.carry, 450), (body.ball_speed, 220)):
        if v is not None and not (0 < v <= hi):
            raise HTTPException(400, "That number looks off")
    with _lock, _db() as con:
        _own(con, analysis_id, u["id"])
        if not any([body.contact, body.shape, body.carry, body.ball_speed]):
            con.execute("DELETE FROM shot_tags WHERE analysis_id = ? AND video = ? AND swing = ?",
                        (analysis_id, body.video, body.swing))
        else:
            con.execute("""INSERT OR REPLACE INTO shot_tags VALUES (?,?,?,?,?,?,?,?,?)""",
                        (analysis_id, u["id"], body.video, body.swing, body.contact, body.shape,
                         body.carry, body.ball_speed, time.time()))
    return {"ok": True}


def _swing_rows(report):
    """Every swing in a saved report with its own metric values: [(view, n, {key: value}, metric_meta)]."""
    meta = {}
    for m in report.get("metrics", []):
        base, _, suffix = str(m["key"]).partition("__")
        meta[(base, suffix or m.get("view") or "")] = m
    rows = []
    for v in report.get("videos") or []:
        view = v.get("view") or ""
        sws = v.get("swings") or []
        if sws:
            for sw in sws:
                rows.append((view, sw["n"], sw.get("values") or {}, sw.get("ball")))
        else:   # single swing: the report's own numbers for this clip
            vals = {}
            for m in report.get("metrics", []):
                base, _, suffix = str(m["key"]).partition("__")
                if (suffix and suffix == view) or (not suffix and (not m.get("view") or m.get("view") == view or len(report.get("videos")) == 1)):
                    vals[base] = m["value"]
            rows.append((view, 1, vals, v.get("ball")))
    return rows, meta


def _corr(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sx = (sum((x - mx) ** 2 for x in xs) / (n - 1)) ** .5
    sy = (sum((y - my) ** 2 for y in ys) / (n - 1)) ** .5
    if sx < 1e-9 or sy < 1e-9:
        return None, sx
    r = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / ((n - 1) * sx * sy)
    return r, sx


def _ball_links(flight, min_n=8):
    """For every body metric: how the ball's start line (vs the session's stock shot) and launch
    (vs the session's typical launch) change as the metric changes, across all tracked swings."""
    per = {}
    for vals, view, meta, start, launch in flight:
        for k0, v in vals.items():
            m = meta.get((k0, view)) or meta.get((k0, ""))
            if m is None or v is None:
                continue
            e = per.setdefault(k0, {"label": m["label"].split(" (")[0], "unit": m.get("unit", ""), "pts": []})
            e["pts"].append((float(v), start, launch))
    out = []
    for k, e in per.items():
        pts = e["pts"]
        if len(pts) < min_n:
            continue
        for what, idx in (("start", 1), ("launch", 2)):
            p2 = [(p[0], p[idx]) for p in pts if p[idx] is not None]
            if len(p2) < min_n:
                continue
            r, sx = _corr([a for a, _ in p2], [b for _, b in p2])
            if r is None:
                continue
            sy = (sum((b - sum(bb for _, bb in p2) / len(p2)) ** 2 for _, b in p2) / (len(p2) - 1)) ** .5
            out.append({"key": k, "label": e["label"], "unit": e["unit"], "what": what, "n": len(p2),
                        "r": round(r, 2), "metric_sd": round(sx, 2),
                        "per_sd_deg": round(r * sy, 2),       # degrees the ball moves per 1 SD of the metric
                        "points": [[round(a, 2), round(b, 2)] for a, b in p2]})
    out.sort(key=lambda x: -abs(x["r"]))
    return {"swings": len(flight), "links": out,
            "note": "Start line is measured against your stock shot in each session, launch against your typical "
                    "launch that session, so camera set-up doesn't matter. r = correlation; above ~0.5 is strong, "
                    "but it shows things that go together, not proof of cause."}


@router.get("/api/insights")
def insights(request: Request, club: Optional[str] = None):
    """Compare each metric on your good shots vs your other shots (tagged swings only),
    and link each metric to where the ball started / how it launched (tracked swings)."""
    u = require_user(request)
    return insights_data(u["id"], club)


def insights_data(uid: int, club: Optional[str] = None) -> dict:
    q = "SELECT a.id, a.club, a.report FROM analyses a WHERE a.user_id = ?" + (" AND a.club = ?" if club else "")
    with _db() as con:
        reps = con.execute(q, [uid] + ([club] if club else [])).fetchall()
        tags = con.execute("SELECT * FROM shot_tags WHERE user_id = ?", (uid,)).fetchall()
    tag = {(t["analysis_id"], t["video"], t["swing"]): dict(t) for t in tags}
    good, bad, n_tagged = {}, {}, 0
    labels, units, shapes = {}, {}, {}
    flight = []
    for r in reps:
        rep = json.loads(r["report"])
        rows, meta = _swing_rows(rep)
        for view, n, vals, ball in rows:
            if ball and ball.get("found") and ball.get("vs_stock_deg") is not None:
                lm = ((rep.get("videos") or [{}])[0].get("ball_flight") or {}).get("launch_median")
                for vv in rep.get("videos") or []:
                    if vv.get("view") == view and (vv.get("ball_flight") or {}).get("launch_median") is not None:
                        lm = vv["ball_flight"]["launch_median"]
                flight.append((vals, view, meta, ball["vs_stock_deg"],
                               None if lm is None else ball["launch_deg"] - lm))
            t = tag.get((r["id"], view, n))
            if not t or not (t["contact"] or t["shape"]):
                continue
            n_tagged += 1
            is_good = (t["contact"] in GOOD_CONTACT or t["contact"] is None) and (t["shape"] in GOOD_SHAPE or t["shape"] is None) \
                and not (t["contact"] is None and t["shape"] is None)
            for k0, v in vals.items():
                m = meta.get((k0, view)) or meta.get((k0, ""))
                if m is None or v is None:
                    continue
                # metrics measured from both cameras read differently per view: keep them apart
                split = "__" in str(m["key"])
                k = f"{k0}__{view}" if split else k0
                word = {"face_on": " (face-on)", "down_the_line": " (down-the-line)"}.get(view, "") if split else ""
                labels[k], units[k], shapes[k] = m["label"].split(" (")[0] + word, m.get("unit", ""), m.get("shape")
                (good if is_good else bad).setdefault(k, []).append(float(v))
    out = []
    for k in set(good) | set(bad):
        g, b = good.get(k, []), bad.get(k, [])
        if len(g) < 3 or len(b) < 3:
            continue
        mg, mb = sum(g) / len(g), sum(b) / len(b)
        sd = (sum((x - mg) ** 2 for x in g) + sum((x - mb) ** 2 for x in b)) / max(1, len(g) + len(b) - 2)
        sd = sd ** .5
        d = (mb - mg) / sd if sd > 1e-9 else 0.0
        out.append({"key": k, "label": labels[k], "unit": units[k], "shape": shapes[k],
                    "good_mean": round(mg, 2), "other_mean": round(mb, 2), "n_good": len(g), "n_other": len(b),
                    "effect": round(d, 2), "good": g, "other": b})
    out.sort(key=lambda r: -abs(r["effect"]))
    return {"tagged": n_tagged, "metrics": out, "ball": _ball_links(flight),
            "note": "Good shot = flush contact and a straight, draw or fade shape. Effect = difference in "
                    "standard deviations; above ~0.8 is large, but with only a few tagged swings treat it as a hint, not proof."}
