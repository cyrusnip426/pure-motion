"""
Club path, angle of attack and face (estimated) at impact, from down-the-line slow motion.
EXPERIMENTAL: only reported when the fit is clean, and not yet checked against a launch monitor.

1. The clubhead is followed through impact: in each frame it is the biggest blob that differs from a
   still background (taken before the downswing) AND is moving in that frame; a small opening removes
   the thin shaft; a speed gate keeps the track on one object.
2. Around contact the head moves on a circle in a tilted plane (the swing plane). A 3D circle is fitted
   to the head's image positions: camera pitch from the horizon (hitting-mat vanishing point), metric
   scale from the ball's size (42.7 mm). Path and attack angle = the circle's tangent at contact.
3. Face, from the ball: start direction ≈ k·face + (1−k)·path (k ≈ 0.85 driver/woods, 0.75 irons), so
   face ≈ (start − (1−k)·path) / k. Face-to-path decides the curve: face right of the path → the ball
   curves right.

On synthetic swings the fit recovers path and attack within 0.5°. On real footage the driver works on
clean swings; irons usually fail (the head is a small grey blur after impact) and are then left out.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.optimize import least_squares

from core.ball_tracker import FOCAL, read_window

BALL_M = 0.0427


def _unit(v):
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------- the head through impact
def head_track(path, t_imp, ball, k=1.0, t0=-0.10, t1=0.10):
    """[(t_real_s_from_impact, x, y)] clubhead centres. t_imp in file seconds; k = slow-motion factor."""
    bx, by = ball
    raw = read_window(path, t_imp - 0.36 * k, t_imp + t1 * k)
    if len(raw) < 20:
        return []
    still = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for t, f in raw if t <= t_imp - 0.26 * k]
    if len(still) < 2:
        return []
    ref = np.median(np.stack(still), 0).astype(np.int16)
    fr = [((t - t_imp) / k, f) for t, f in raw if t >= t_imp + (t0 - 0.01) * k]
    H = fr[0][1].shape[0]
    sc = max(fr[0][1].shape[:2]) / 1920
    g = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.int16) for _, f in fr]
    op = max(3, int(round(7 * sc)) | 1)
    cands = []
    for i in range(1, len(fr) - 1):
        d = np.abs(g[i] - ref)
        mv = np.maximum(np.abs(g[i] - g[i - 1]), np.abs(g[i] - g[i + 1]))
        m = ((d > 35) & (mv > 30)).astype(np.uint8)
        m[min(H, int(by + 60 * sc)):] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((op, op), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        blobs = [(int(st[j, 4]), float(cen[j][0]), float(cen[j][1])) for j in range(1, n)
                 if st[j, 4] >= 250 * sc * sc and math.hypot(cen[j][0] - bx, cen[j][1] - by) <= 380 * sc]
        cands.append((fr[i][0], blobs))
    seed = None
    for t, bl in cands:
        if -0.03 <= t <= 0 and bl:
            a, x, y = max(bl)
            if y > by - 80 * sc and (seed is None or a > seed[3]):
                seed = (t, x, y, a)
    if seed is None:
        return []
    pts = [seed[:3]]
    for direction in (1, -1):
        last = seed
        for t, bl in (cands if direction == 1 else cands[::-1]):
            if (t - last[0]) * direction <= 0:
                continue
            reach = (13000 * abs(t - last[0]) + 30) * sc
            ok = [(a, x, y) for a, x, y in bl if math.hypot(x - last[1], y - last[2]) < reach]
            if not ok:
                continue
            a, x, y = min(ok, key=lambda q: math.hypot(q[1] - last[1], q[2] - last[2]))
            last = (t, x, y, a)
            pts.append((t, x, y))
    return sorted(pts)


# ---------------------------------------------------------------- the swing-plane circle
class _Cam:
    def __init__(self, W, H, hor_y):
        self.f = FOCAL * max(W, H)
        self.cx, self.cy = W / 2, H / 2
        th = math.atan((hor_y - self.cy) / self.f)
        c, s = math.cos(th), math.sin(th)
        self.R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])      # camera -> world (x right, y down, z ahead)

    def ray(self, u, v):
        return _unit(self.R @ np.array([(u - self.cx) / self.f, (v - self.cy) / self.f, 1.0]))

    def proj(self, P):
        pc = (self.R.T @ P.T).T
        return np.c_[self.cx + self.f * pc[:, 0] / pc[:, 2], self.cy + self.f * pc[:, 1] / pc[:, 2]]


def fit_arc(pts, ball, ball_px, ref_x, hor_y, size, club, win=(-0.06, 0.07)):
    W, H = size
    cam = _Cam(W, H, hor_y)
    Bw = cam.ray(*ball) * (cam.f * BALL_M / ball_px)
    rng = cam.R @ np.array([(ref_x - cam.cx) / cam.f, (hor_y - cam.cy) / cam.f, 1.0])
    rng[1] = 0
    rng = _unit(rng)
    right = _unit(np.cross(rng, [0, -1.0, 0]))       # horizontal, to the right of the range line
    up = np.array([0, -1.0, 0])
    p = np.array([q for q in pts if win[0] <= q[0] <= win[1]])
    if len(p) < 6:
        return None
    t, uv = p[:, 0], p[:, 1:]
    R0 = 1.65 if club in ("driver", "fairway") else 1.5

    def model(x):
        q = Bw + x[0:3]
        T = _unit(math.cos(x[4]) * (math.cos(x[3]) * rng + math.sin(x[3]) * right) + math.sin(x[4]) * up)
        u0 = _unit(up - np.dot(up, T) * T)
        uin = math.cos(x[5]) * u0 + math.sin(x[5]) * np.cross(T, u0)
        C = q + x[6] * uin
        phi = x[7] * (t - x[9]) + x[8] * (t - x[9]) ** 2
        P = C[None, :] + x[6] * (np.cos(phi)[:, None] * (-uin)[None, :] + np.sin(phi)[:, None] * T[None, :])
        return P, T

    def resid(x):
        P, _ = model(x)
        return np.r_[(cam.proj(P) - uv).ravel() / 6.0,
                     x[0] / 0.05, x[1] / 0.05, x[2] / 0.05, (x[6] - R0) / 0.3, x[9] / 0.015]

    best = None
    for g0 in (-0.8, -0.4, 0.4, 0.8):
        for b0 in (-0.1, 0.1):
            x0 = np.array([0, 0, 0, b0, 0.0, g0, R0, 28.0, 0.0, 0.0])
            s = least_squares(resid, x0, loss="soft_l1", f_scale=2.0,
                              bounds=([-.3, -.3, -.3, -0.8, -0.5, -1.5, 0.8, 5, -400, -0.04],
                                      [.3, .3, .3, 0.8, 0.5, 1.5, 2.6, 60, 400, 0.04]))
            if best is None or s.cost < best.cost:
                best = s
    x = best.x
    P, T = model(x)
    err = np.hypot(*(cam.proj(P) - uv).T) / (max(W, H) / 1920)
    return {"path_deg": math.degrees(math.atan2(np.dot(T, right), np.dot(T, rng))),
            "attack_deg": math.degrees(math.asin(np.dot(T, up))),
            "radius_m": float(x[6]), "speed_ms": float(x[7] * x[6]),
            "px_err": float(np.median(err)), "points": int(len(p)), "inliers": int((err < 12).sum())}


# ---------------------------------------------------------------- one swing, end to end
def analyse_swing(path, ball, reference_point, club, factor=1.0, right_handed=True):
    """ball: the ball tracker's per-swing dict (needs found, t_impact, path, ball_px, size, start_deg)."""
    if not ball or not ball.get("found") or not ball.get("ball_px"):
        return {"found": False}
    pos = (ball["path"][0][1], ball["path"][0][2])
    pts = head_track(path, ball["t_impact"], pos, max(1.0, factor))
    if len(pts) < 6:
        return {"found": False, "reason": "clubhead not followed through impact"}
    fit = fit_arc(pts, pos, ball["ball_px"], reference_point[0], reference_point[1], ball["size"], club)
    if not fit:
        return {"found": False, "reason": "too few clubhead positions"}
    clean = (fit["px_err"] <= 5 and fit["inliers"] >= 0.85 * fit["points"] and 1.2 <= fit["radius_m"] <= 2.2
             and -10 <= fit["attack_deg"] <= 10 and abs(fit["path_deg"]) <= 15 and 20 <= fit["speed_ms"] <= 65)
    if not clean:
        return {"found": False, "reason": "clubhead track not clean enough", "px_err": round(fit["px_err"], 1)}
    kf = 0.85 if club in ("driver", "fairway") else 0.75
    path_d = fit["path_deg"]
    face = (ball["start_deg"] - (1 - kf) * path_d) / kf
    ftp = face - path_d
    sgn = 1 if right_handed else -1            # for a left-hander, "right" means out-to-in / closed
    path_word = "square" if abs(path_d) < 0.5 else ("in-to-out" if path_d * sgn > 0 else "out-to-in")
    face_word = "square to the path" if abs(ftp) < 0.5 else ("open to the path" if ftp * sgn > 0 else "closed to the path")
    return {"found": True, "path_deg": round(path_d, 1), "attack_deg": round(fit["attack_deg"], 1),
            "face_deg": round(face, 1), "face_to_path": round(ftp, 1), "curve": curve_word(ftp, right_handed),
            "path_word": path_word, "face_word": face_word,
            "speed_mph": round(fit["speed_ms"] * 2.237), "px_err": round(fit["px_err"], 1)}


def curve_word(ftp, right_handed=True):
    """Face right of path (+) curves the ball right: a fade/slice for a right-hander, draw/hook for a left-hander."""
    a = abs(ftp)
    if a < 2:
        return "straight"
    right = ftp > 0
    if right_handed:
        return ("fade" if a < 6 else "slice") if right else ("draw" if a < 6 else "hook")
    return ("draw" if a < 6 else "hook") if right else ("fade" if a < 6 else "slice")


def summary(club_by_swing, right_handed=True):
    ok = [c for c in club_by_swing if c and c.get("found")]
    if not ok:
        return None
    med = lambda k: float(np.median([c[k] for c in ok]))
    ftp = med("face_to_path")
    sgn = 1 if right_handed else -1
    pd = med("path_deg")
    return {"path_word": "square" if abs(pd) < 0.5 else ("in-to-out" if pd * sgn > 0 else "out-to-in"),
            "face_word": "square to the path" if abs(ftp) < 0.5 else ("open to the path" if ftp * sgn > 0 else "closed to the path"),
            "swings": len(ok), "path_deg": round(med("path_deg"), 1), "attack_deg": round(med("attack_deg"), 1),
            "face_to_path": round(ftp, 1), "face_deg": round(med("face_deg"), 1),
            "curve": curve_word(ftp, right_handed)}
