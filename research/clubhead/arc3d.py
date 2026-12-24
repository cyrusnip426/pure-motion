"""Fit a 3D circular arc (swing plane) to clubhead image points; read path + attack at contact."""
import sys, math; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import numpy as np
from scipy.optimize import least_squares
from clubpath import head_track, B

F, CX, CY = B.FOCAL * 1920, 540.0, 960.0

class Cam:
    def __init__(self, hor_y):
        self.th = math.atan((hor_y - CY) / F)
        c, s = math.cos(self.th), math.sin(self.th)
        self.R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])     # camera -> world (x right, y down, z forward)
    def ray(self, u, v):
        d = self.R @ np.array([(u - CX) / F, (v - CY) / F, 1.0]); return d / np.linalg.norm(d)
    def proj(self, P):
        pc = (self.R.T @ P.T).T
        return np.c_[CX + F * pc[:, 0] / pc[:, 2], CY + F * pc[:, 1] / pc[:, 2]]

def unit(v): return v / np.linalg.norm(v)

def fit(pts, ball, ball_px, ref_x, hor_y, club, win=(-0.06, 0.07)):
    cam = Cam(hor_y)
    D = F * 0.0427 / ball_px
    Bw = cam.ray(*ball) * D                       # ball centre in metres
    rng = cam.R @ np.array([(ref_x - CX) / F, (hor_y - CY) / F, 1.0]); rng[1] = 0; rng = unit(rng)
    p = np.array([q for q in pts if win[0] <= q[0] <= win[1]])
    if len(p) < 6: return None
    t, uv = p[:, 0], p[:, 1:]
    lat = unit(np.cross(rng, [0, -1, 0]))          # horizontal, perpendicular to the range line
    # golfer stands on the camera-left side of the ball line
    side = -1 if np.dot(lat, [1, 0, 0]) > 0 else 1
    R0 = 1.65 if club == 'driver' else 1.5
    up = np.array([0, -1.0, 0])
    def model(x):
        q = Bw + x[0:3]
        b, e, g = x[3], x[4], x[5]                 # path (yaw), attack (pitch), plane roll about the path
        T = unit(math.cos(e) * (math.cos(b) * rng + math.sin(b) * lat * (-side)) + math.sin(e) * up)
        u0 = unit(up - np.dot(up, T) * T)          # 'straight up' in the plane through T
        uin = math.cos(g) * u0 + math.sin(g) * np.cross(T, u0)
        R = x[6]
        C = q + R * uin
        phi = x[7] * (t - x[9]) + x[8] * (t - x[9]) ** 2
        P = C[None, :] + R * (np.cos(phi)[:, None] * (-uin)[None, :] + np.sin(phi)[:, None] * T[None, :])
        return P, T, g
    def resid(x):
        P, T, g = model(x)
        r = (cam.proj(P) - uv).ravel() / 6.0
        prior = [x[0] / 0.05, x[1] / 0.05, x[2] / 0.05, (x[6] - R0) / 0.3, x[9] / 0.015]
        return np.r_[r, prior]
    best = None
    for g0 in (-0.8, -0.4, 0.4, 0.8):
        for b0 in (-0.1, 0.1):
            x0 = np.array([0, 0, 0, b0, 0.0, g0, R0, 28.0, 0.0, 0.0])
            s_ = least_squares(resid, x0, loss='soft_l1', f_scale=2.0,
                               bounds=([-.3, -.3, -.3, -0.8, -0.5, -1.5, 0.8, 5, -400, -0.04],
                                       [.3, .3, .3, 0.8, 0.5, 1.5, 2.6, 60, 400, 0.04]))
            if best is None or s_.cost < best.cost: best = s_
    x = best.x
    P, T, g = model(x)
    err = np.hypot(*(cam.proj(P) - uv).T)
    path = math.degrees(math.atan2(np.dot(T, lat * (-side)), np.dot(T, rng)))
    attack = math.degrees(math.asin(-T[1]))
    return {"path": path, "attack": attack, "plane_deg": math.degrees(x[5]), "R": float(x[6]),
            "speed_ms": float(x[7] * x[6]), "px_err": float(np.median(err)), "n": len(p), "inliers": int((err < 15).sum())}

if __name__ == "__main__":
    Dd = str(__import__('pathlib').Path(__file__).resolve().parents[3] / 'range_2026-12-20') + '/'
    for clip, imps, club in (('driver_dtl', [9.74, 22.12, 37.02, 51.80], 'driver'), ('iron_dtl', [18.73, 29.25, 43.40, 56.45], 'iron')):
        r = B.analyse(Dd + clip + '.MOV', list(enumerate(imps, 1)), 1.0, 161)
        rx, hy = r['reference_point']
        for n, o in r['swings'].items():
            if not o.get('found'): continue
            ball = (o['path'][0][1], o['path'][0][2])
            pts = head_track(Dd + clip + '.MOV', o['t_impact'], ball, t0=-0.10, t1=0.10)
            res = fit(pts, ball, 17 if club == 'driver' else 21, rx, hy, club)
            print(clip, n, 'start %+.1f' % o['start_deg'], {k: round(v, 1) if isinstance(v, float) else v for k, v in (res or {}).items()})
