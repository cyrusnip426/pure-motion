"""
Ball flight from a down-the-line phone video.

For each swing:
  1. find the ball sitting on the tee / turf (a small bright round spot that stays put during the
     downswing and is gone just after impact),
  2. follow it for the first ~0.2-0.35 s of flight with three-frame differencing,
  3. fit the perspective model of a straight 3D line,  x(t) = (x0 + b t) / (1 + c t),
     whose limit (b/c, d/c) is the vanishing point = the ball's launch direction,
  4. turn that into start direction (left / right) and launch angle (up).

The reference "straight" is the vanishing point of the hitting mat's side edges (straight down
the range), found automatically; the horizon comes from the same point. Without a mat we fall
back to the camera axis and report start direction relative to the player's own stock shot only.

Curve (draw / fade), ball speed and carry are NOT measured: on phone footage the ball is lost
against the sky after ~15-20 m, before the curve develops.
"""
from __future__ import annotations

import math
import subprocess

import cv2
import numpy as np

FOCAL = 0.714          # focal length / long image side, iPhone 1x camera (≈ 70° across the long side)
MIN_REAL_FPS = 100     # need slow motion: at 30-60 fps the ball is only in 1-2 frames
TRACK_S = 0.35         # real seconds of flight to look at
FIT_S = 0.22           # real seconds used for the straight-line fit


# ---------------------------------------------------------------- reading
def read_window(path, t0, t1):
    """[(file_time_s, BGR image)] for t0 <= t <= t1 (file seconds)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t0 * 1000))
    out = []
    while True:
        if not cap.grab():
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t > t1:
            break
        if t < t0:
            continue
        ok, f = cap.retrieve()
        if ok:
            out.append((t, f))
    cap.release()
    return out


def _container_fps(path):
    """Average frame rate of the file itself (frames / duration), not of the analysed frames."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return 0.0
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        dur = float(out)
        if dur > 0 and n > 0:
            return n / dur
    except Exception:          # noqa: BLE001
        pass
    return fps or 0.0


def audio_impacts(path, min_gap=0.25, rel=40):
    """File times of sharp click-like sounds (strike sounds). [] if no audio / no ffmpeg."""
    try:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000",
                              "-f", "s16le", "-"], capture_output=True, timeout=120).stdout
    except Exception:          # noqa: BLE001
        return []
    if len(raw) < 32000:
        return []
    a = np.frombuffer(raw, np.int16).astype(float) / 32768
    e = np.convolve(np.abs(np.diff(a)), np.ones(80) / 80, "same")
    med = np.median(e) + 1e-9
    peaks = []
    for i in np.argsort(-e):
        if e[i] < rel * med:
            break
        if all(abs(i - p) > 16000 * min_gap for p in peaks):
            peaks.append(i)
        if len(peaks) > 200:
            break
    return sorted(p / 16000 for p in peaks)


# ---------------------------------------------------------------- the ball at rest
def find_ball(before, after, earlier=None, near=None, radius=150):
    """((x, y), size_px) of a bright round ball-sized spot that is still during the downswing
    (before vs earlier) and gone after impact; None if nothing fits."""
    hsv = cv2.cvtColor(before, cv2.COLOR_BGR2HSV)
    k = max(31, int(before.shape[0] / 30) | 1)
    tophat = cv2.morphologyEx(hsv[..., 2], cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    white = (tophat > 35) & (hsv[..., 1] < 70) & (hsv[..., 2] > 110)
    gb = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    m = white & (cv2.absdiff(gb, cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)) > 40)
    if earlier is not None:
        m &= cv2.absdiff(gb, cv2.cvtColor(earlier, cv2.COLOR_BGR2GRAY)) < 25
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    scale = before.shape[0] / 1920
    best = None
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if not (40 * scale ** 2 <= area <= 1500 * scale ** 2):
            continue
        rnd, fill = min(w, h) / max(w, h), area / (w * h)
        if rnd < .6 or fill < .5:
            continue
        if near is not None and math.hypot(cen[i][0] - near[0], cen[i][1] - near[1]) > radius * scale:
            continue
        score = area * rnd * fill * (1 + cen[i][1] / before.shape[0])   # the ball is low in the frame
        if best is None or score > best[0]:
            best = (score, (float(cen[i][0]), float(cen[i][1])), int(max(w, h)))
    return None if best is None else (best[1], best[2])


# ---------------------------------------------------------------- the ball in flight
def candidates(frames):
    """[(t, [(x, y, area)])]: small blobs present in frame i but in neither neighbour."""
    g = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.int16) for _, f in frames]
    scale = frames[0][1].shape[0] / 1920 if frames else 1
    out = []
    for i in range(1, len(g) - 1):
        d = np.minimum(np.abs(g[i] - g[i - 1]), np.abs(g[i] - g[i + 1]))
        n, lab, st, cen = cv2.connectedComponentsWithStats((d > 14).astype(np.uint8))
        c = [(float(cen[k][0]), float(cen[k][1]), int(st[k, 4])) for k in range(1, n)
             if 2 <= st[k, 4] <= 400 * scale ** 2 and max(st[k, 2], st[k, 3]) <= 40 * scale]
        out.append((frames[i][0], c))
    return out


def follow(cands, ball, t_imp, scale=1.0, early=0.25, tol=6.0):
    """The ball = the longest chain of blobs on one straight line out of the tee whose distance from
    the tee keeps growing; then continued with a constant-velocity gate. Times are real seconds."""
    bx, by = ball
    pts = np.array([(t, x, y) for t, c in cands if t_imp < t <= t_imp + early for x, y, a in c
                    if y < by - 3 * scale and math.hypot(x - bx, y - by) > 15 * scale], float).reshape(-1, 3)
    best = []
    if len(pts):
        V = pts[:, 1:] - (bx, by)
        D = V / np.linalg.norm(V, axis=1, keepdims=True)
        order_t = pts[:, 0]
        for i0 in range(0, len(pts), 256):
            Dc = D[i0:i0 + 256]
            S = V @ Dc.T                                    # along each proposed direction
            O = np.abs(V @ np.c_[-Dc[:, 1], Dc[:, 0]].T)    # off it
            OK = (S > 0) & (O < tol * scale + 0.03 * S)
            for j in range(Dc.shape[0]):
                idx = np.where(OK[:, j])[0]
                if len(idx) < max(4, len(best)):
                    continue
                # one blob per frame (the closest to the line), in time order
                o = idx[np.lexsort((O[idx, j], order_t[idx]))]
                _, first = np.unique(order_t[o], return_index=True)
                o = o[first]
                sv = S[o, j]
                keep, last = [], 0.0
                for q, sq in zip(o, sv):
                    if sq > last:
                        keep.append(q); last = sq
                if len(keep) > len(best):
                    best = [(pts[q, 0], pts[q, 1], pts[q, 2], 0.0, S[q, j]) for q in keep]
    if len(best) < 4:
        return [(t_imp, bx, by)]
    out = [(t_imp, bx, by)] + [(p[0], p[1], p[2]) for p in best]
    (t1, x1, y1), (t0, x0, y0) = out[-1], out[max(1, len(out) - 4)]
    if t1 <= t0:
        return out
    vx, vy = (x1 - x0) / (t1 - t0), (y1 - y0) / (t1 - t0)
    misses = 0
    for t, c in cands:
        if t <= out[-1][0]:
            continue
        tl, xl, yl = out[-1]
        dt = t - tl
        px, py = xl + vx * dt, yl + vy * dt
        gate = 6 * scale + 0.5 * math.hypot(vx, vy) * dt
        ok = [(x, y) for x, y, a in c if math.hypot(x - px, y - py) < gate]
        if not ok:
            misses += 1
            if misses > 30:
                break
            continue
        x, y = min(ok, key=lambda p: math.hypot(p[0] - px, p[1] - py))
        vx, vy = .8 * vx + .2 * (x - xl) / dt, .8 * vy + .2 * (y - yl) / dt
        out.append((t, x, y)); misses = 0
    return out


def fit_line_model(pts, fit_s=FIT_S):
    """Least-squares fit of x(t)=(x0+bt)/(1+ct), y(t)=(y0+dt)/(1+ct) through the tee point.
    Returns dict(vp=(x,y), x0, y0, b, d, c, rms) or None."""
    p = np.array([q for q in pts if q[0] - pts[0][0] <= fit_s], float)
    if len(p) < 6:
        return None
    t = p[:, 0] - p[0, 0]
    x, y = p[:, 1], p[:, 2]
    x0, y0 = x[0], y[0]
    A = np.zeros((2 * len(t), 3)); r = np.zeros(2 * len(t))
    A[0::2, 0] = t; A[0::2, 2] = -t * x; r[0::2] = x - x0
    A[1::2, 1] = t; A[1::2, 2] = -t * y; r[1::2] = y - y0
    (b, d, c), *_ = np.linalg.lstsq(A, r, rcond=None)
    if c <= 1e-6:
        return None             # not moving away from the camera
    pred = np.c_[(x0 + b * t) / (1 + c * t), (y0 + d * t) / (1 + c * t)]
    rms = float(np.sqrt(np.mean(np.sum((pred - np.c_[x, y]) ** 2, 1))))
    return {"vp": (float(b / c), float(d / c)), "x0": float(x0), "y0": float(y0),
            "b": float(b), "d": float(d), "c": float(c), "rms": rms}


# ---------------------------------------------------------------- straight down the range
def mat_vanishing_point(img, ball):
    """Vanishing point of the two side edges of the hitting mat under the ball, or None."""
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    g = ((hsv[..., 0] >= 25) & (hsv[..., 0] <= 75) & (hsv[..., 1] >= 35) &
         (hsv[..., 2] >= 25) & (hsv[..., 2] <= 150)).astype(np.uint8)
    ks = max(5, int(15 * H / 1920))
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((ks, ks), np.uint8))
    g = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((max(3, ks * 3 // 5),) * 2, np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(g)
    bx, by = int(ball[0]), int(ball[1])
    cand = set(lab[min(H - 1, by + 10):min(H, by + int(120 * H / 1920)), max(0, bx - 60):bx + 60].ravel()) - {0}
    if not cand:
        return None
    k = max(cand, key=lambda c: st[c, 4])
    if st[k, 4] < 0.03 * H * W:
        return None
    m = lab == k
    rows = np.where(m.any(1))[0]
    L, R = [], []
    for yy in range(rows.min(), rows.max() + 1, 4):
        xs = np.where(m[yy])[0]
        if len(xs) >= 20:
            L.append((xs[0], yy)); R.append((xs[-1], yy))

    def edge(pts):
        pts = np.array(pts, float)
        pts = pts[(pts[:, 0] > 3) & (pts[:, 0] < W - 4)] if len(pts) else pts
        if len(pts) < 10:
            return None
        rng = np.random.default_rng(0)
        best = None
        for _ in range(300):
            a, b = pts[rng.choice(len(pts), 2, replace=False)]
            dv = b - a
            if np.hypot(*dv) < 30:
                continue
            dv /= np.hypot(*dv)
            inl = np.abs((pts - a) @ np.array([-dv[1], dv[0]])) < 4 * H / 1920 + 1
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < 10:
            return None
        P = pts[best]; c = P.mean(0)
        dv = np.linalg.svd(P - c)[2][0]
        if dv[1] > 0:
            dv = -dv
        return c, dv, float(np.ptp((P - c) @ dv))

    e1, e2 = edge(L), edge(R)
    if e1 is None or e2 is None or min(e1[2], e2[2]) < 120 * H / 1920:
        return None
    (c1, d1, _), (c2, d2, _) = e1, e2
    A = np.array([d1, -d2]).T
    if abs(np.linalg.det(A)) < 1e-3:
        return None
    s = np.linalg.solve(A, c2 - c1)
    if s[0] <= 0:
        return None
    vp = c1 + s[0] * d1
    if not (-W <= vp[0] <= 2 * W and -H <= vp[1] <= by):
        return None
    return float(vp[0]), float(vp[1])


# ---------------------------------------------------------------- one swing
KEYS = ((-0.13, 0.08, -0.35), (-0.12, 0.06, -0.33), (-0.10, 0.10, -0.25), (-0.16, 0.12, -0.40))


def _read_swing(path, t_guess, factor, audio=()):
    """Decode one swing's window once. Keeps a few full frames for finding the ball, small grey
    copies for timing impact, and the moving-blob candidates for tracking."""
    k = max(1.0, factor)
    snd = [a for a in audio if abs(a - t_guess) <= 0.15 * k]
    if snd:
        t_guess = min(snd, key=lambda a: abs(a - t_guess))
    t0, t1 = t_guess - 0.45 * k, t_guess + (TRACK_S + 0.14) * k
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t0 * 1000))
    want = sorted({round(t_guess + d * k, 4) for ks in KEYS for d in ks})
    times, keyf, small, flight = [], {}, [], []
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t > t1:
            break
        if t < t0:
            continue
        times.append(t)
        need_key = any(abs(t - w) < 0.7 / 240 * 2 for w in want)
        in_flight = t >= t_guess - 0.15 * k
        if not (need_key or in_flight):
            continue
        ok, f = cap.retrieve()
        if not ok:
            continue
        if need_key:
            keyf[t] = f
        if in_flight:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            small.append((t, cv2.resize(g, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)))
            flight.append((t, f))
    cap.release()
    if len(flight) < 12 or not keyf:
        return None
    cands = candidates(flight)
    shape = flight[0][1].shape[:2]
    del flight
    kt = np.array(sorted(keyf))
    at = lambda d: keyf[float(kt[int(np.argmin(np.abs(kt - (t_guess + d * k))))])]
    return {"t_guess": t_guess, "k": k, "at": at, "small": small, "cands": cands, "shape": shape}


def _track(sw, near=None):
    """Find the ball and follow it, from a decoded swing (no video reading)."""
    if sw is None:
        return None
    at, k = sw["at"], sw["k"]
    fb = None
    for kb, ka, ke in KEYS:
        fb = find_ball(at(kb), at(ka), at(ke), near)
        if fb is not None:
            break
    if fb is None:
        return None
    (bx, by), size = fb
    before = at(kb)
    # impact = the first frame in which the ball's spot changes (on quarter-size grey frames)
    q = lambda v: int(round(v / 4))
    r = max(2, q(size))
    ref = cv2.resize(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    win = lambda g: g[max(0, q(by) - r):q(by) + r, max(0, q(bx) - r):q(bx) + r].astype(int)
    ref_w = win(ref)
    t_imp = next((t for t, g in sw["small"] if t > sw["t_guess"] - 0.12 * k and np.abs(win(g) - ref_w).mean() > 22), None)
    if t_imp is None:
        return None
    cands = [((t - t_imp) / k, c) for t, c in sw["cands"]]
    H = max(sw["shape"])
    pts = follow(cands, (bx, by), 0.0, scale=H / 1920)
    return {"ball": (bx, by), "size": size, "t_impact": float(t_imp), "pts": pts, "frame": before,
            "shape": sw["shape"]}


def analyse(path, impacts, factor=1.0, file_fps=30.0, progress=None):
    """
    impacts: [(swing_n, impact_file_seconds)] from the pose analysis.
    Returns {"available": bool, "note": str, "swings": {n: {...}}, "reference": "range"|"camera",
             "stock_deg", "spread_deg", "launch_median"}.
    """
    file_fps = max(file_fps or 0, _container_fps(path))
    if file_fps * max(1.0, factor) < MIN_REAL_FPS:
        return {"available": False, "swings": {},
                "note": "Ball flight needs slow-motion video (120 or 240 fps); this clip is too slow to see the ball leave."}
    audio = audio_impacts(path)
    decoded, first = {}, {}
    for j, (n, t) in enumerate(impacts):
        if progress:
            progress(j / max(1, len(impacts)))
        decoded[n] = _read_swing(path, t, factor, audio)
        first[n] = _track(decoded[n])
    # the ball is teed in (nearly) the same spot every shot: the spot most tracks agree on
    good = [v for v in first.values() if v and len(v["pts"]) >= 10]
    near = None
    if good:
        G = np.array([v["ball"] for v in good])
        votes = [(np.hypot(*(G - g).T) < 40).sum() for g in G]
        near = tuple(G[int(np.argmax(votes))])
    res = {}
    for n, t in impacts:
        v = first.get(n)
        if near is not None and (v is None or math.hypot(v["ball"][0] - near[0], v["ball"][1] - near[1]) > 150
                                 or len(v["pts"]) < 8):
            v = _track(decoded.get(n), near) or v
        res[n] = v

    # reference: straight down the range from the mat, horizon from the same point
    mats = [mat_vanishing_point(v["frame"], v["ball"]) for v in res.values() if v]
    mats = [m for m in mats if m is not None]
    shape = next((v["shape"] for v in res.values() if v), None)
    if shape is None:
        return {"available": True, "swings": {n: {"found": False} for n, _ in impacts},
                "note": "Couldn't find the ball on the tee. Keep the ball in frame and the camera still."}
    H, W = shape
    f = FOCAL * max(H, W)
    cx = W / 2
    ref_x, hor_y = (float(np.median([m[0] for m in mats])), float(np.median([m[1] for m in mats]))) if mats else (cx, H / 2)
    reference = "range" if mats else "camera"

    out = {}
    for n, _ in impacts:
        v = res.get(n)
        if not v or len(v["pts"]) < 8:
            out[n] = {"found": False}
            continue
        fit = fit_line_model(v["pts"])
        travel = math.hypot(v["pts"][-1][1] - v["ball"][0], v["pts"][-1][2] - v["ball"][1])
        if fit is None or fit["rms"] > 16 * f / 1371 or travel < 60 * f / 1371:
            out[n] = {"found": False, "reason": "ball path not clear"}
            continue
        vx, vy = fit["vp"]
        start = math.degrees(math.atan((vx - cx) / f) - math.atan((ref_x - cx) / f))
        launch = math.degrees(math.atan((hor_y - vy) / math.hypot(f, vx - cx)))
        conf = "high" if fit["rms"] < 5 * f / 1371 and len(v["pts"]) >= 15 else "low"
        out[n] = {
            "found": True, "confidence": conf,
            "start_deg": round(start, 1), "launch_deg": round(launch, 1),
            "tracked_s": round(float(v["pts"][-1][0]), 3), "points": len(v["pts"]),
            # for the tracer: image coords (source resolution), times in real seconds after impact
            "path": [[round(t, 4), round(x, 1), round(y, 1)] for t, x, y in v["pts"]],
            "model": {k_: round(fit[k_], 4) for k_ in ("x0", "y0", "b", "d", "c")},
            "vp": [round(vx, 1), round(vy, 1)], "size": [W, H], "ball_px": int(v["size"]),
            "t_impact": round(v["t_impact"], 4),
        }
    found = [o for o in out.values() if o.get("found")]
    summary = {"available": True, "reference": reference, "swings": out,
               "reference_point": [round(ref_x, 1), round(hor_y, 1)]}
    if found:
        # stock line and spread from the clean tracks when there are enough of them
        sure = [o for o in found if o["confidence"] == "high"]
        base = sure if len(sure) >= 2 else found
        st = np.array([o["start_deg"] for o in base])
        stock = float(np.median(st))
        for o in found:
            o["vs_stock_deg"] = round(o["start_deg"] - stock, 1)
        la = np.array([o["launch_deg"] for o in base])
        lmed = float(np.median(la))
        for o in found:
            o["low_launch"] = bool(o["launch_deg"] < lmed - 4 and len(found) >= 3)
        summary.update(stock_deg=round(stock, 1), launch_median=round(lmed, 1),
                       spread_deg=round(float(np.std(st)), 1) if len(base) >= 2 else None,
                       rough=len(found) - len(base))
    summary["note"] = (
        f"Ball found on {len(found)} of {len(impacts)} swings. " +
        ("Start direction is measured against the hitting mat (straight down the range)."
         if reference == "range" else
         "No mat edges found, so start direction is compared with your own stock shot only.") +
        " Curve, ball speed and carry aren't measured from phone video.")
    return summary
