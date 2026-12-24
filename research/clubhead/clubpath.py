import sys, math, json; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from core import ball_tracker as B
import cv2, numpy as np

MODE = 'blob'

def head_track(P, ti, ball, t0=-0.08, t1=0.06):
    bx, by = ball
    fr = B.read_window(P, ti - 0.36, ti + t1)
    ref = np.median(np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for t, f in fr if t <= ti - 0.26]), 0).astype(np.int16)
    fr = [(t, f) for t, f in fr if t >= ti + t0 - 0.01]
    g = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.int16) for _, f in fr]
    cands = []
    for i in range(1, len(fr) - 1):
        d = np.abs(g[i] - ref)
        mv = np.maximum(np.abs(g[i] - g[i - 1]), np.abs(g[i] - g[i + 1]))
        m = ((d > 35) & (mv > 30)).astype(np.uint8)
        m[int(by) + 60:] = 0
        if MODE == "end":
            m = cv2.dilate(m, np.ones((3, 3), np.uint8))
            n, lab, st, cen = cv2.connectedComponentsWithStats(m)
            blobs = []
            for k in range(1, n):
                if st[k, 4] < 120: continue
                ys, xs = np.where(lab == k)
                low = ys >= ys.max() - 12                     # the lowest part of the moving club = the head
                hx, hy_ = xs[low].mean(), ys[low].mean()
                if math.hypot(hx - bx, hy_ - by) <= 450:
                    blobs.append((st[k, 4], hx, hy_))
        else:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
            n, lab, st, cen = cv2.connectedComponentsWithStats(m)
            blobs = [(st[k, 4], cen[k][0], cen[k][1]) for k in range(1, n)
                     if st[k, 4] >= 250 and math.hypot(cen[k][0] - bx, cen[k][1] - by) <= 380]
        cands.append((fr[i][0] - ti, blobs))
    # follow the head: start from the biggest blob low near the ball before impact, then only
    # accept blobs within reach of where the last one was (a head moves < ~9 px per ms)
    seed = None
    for t, bl in cands:
        if -0.03 <= t <= 0 and bl:
            a, x, y = max(bl)
            if y > by - 80 and (seed is None or a > seed[3]): seed = (t, x, y, a)
    if seed is None: return []
    pts = [seed[:3]]
    for direction in (1, -1):
        last = seed
        seq = cands if direction == 1 else cands[::-1]
        for t, bl in seq:
            if (t - last[0]) * direction <= 0: continue
            reach = 13000 * abs(t - last[0]) + 30
            ok = [(a, x, y) for a, x, y in bl if math.hypot(x - last[1], y - last[2]) < reach]
            if not ok: continue
            a, x, y = min(ok, key=lambda q: math.hypot(q[1] - last[1], q[2] - last[2]))
            last = (t, x, y, a); pts.append((t, x, y))
    return sorted(pts)

def path_angle(pts, ball, ref_x, hor_y, f, cx, win=0.026):
    p = np.array([q for q in pts if abs(q[0]) <= win])
    if len(p) < 4: return None
    # contact = when the head passes closest to the ball
    tc = p[np.argmin(np.hypot(p[:, 1] - ball[0], p[:, 2] - ball[1])), 0]
    t = p[:, 0] - tc
    ax = np.polyfit(t, p[:, 1], 2); ay = np.polyfit(t, p[:, 2], 2)
    vx, vy = ax[1], ay[1]                       # velocity at contact
    x0, y0 = np.polyval(ax, 0), np.polyval(ay, 0)
    if vy >= 0: return None                    # must be moving away (up the image)
    xh = x0 + vx / vy * (hor_y - y0)           # where that direction meets the horizon
    ang = math.degrees(math.atan((xh - cx) / f) - math.atan((ref_x - cx) / f))
    res = np.hypot(np.polyval(ax, t) - p[:, 1], np.polyval(ay, t) - p[:, 2])
    return ang, float(res.mean()), len(p)

if __name__ == "__main__":
    D = str(__import__('pathlib').Path(__file__).resolve().parents[3] / 'range_2026-12-20') + '/'
    for clip, imps in (('driver_dtl', [9.74, 22.12, 37.02, 51.80]), ('iron_dtl', [18.73, 29.25, 43.40, 56.45])):
        r = B.analyse(D + clip + '.MOV', list(enumerate(imps, 1)), 1.0, 161)
        rx, hy = r['reference_point']; f = B.FOCAL * 1920; cx = 540
        for n, o in r['swings'].items():
            if not o.get('found'): print(clip, n, 'no ball'); continue
            ball = (o['path'][0][1], o['path'][0][2])
            pts = head_track(D + clip + '.MOV', o['t_impact'], ball)
            pa = path_angle(pts, ball, rx, hy, f, cx)
            print(clip, n, 'start %+.1f' % o['start_deg'], 'path', None if pa is None else '%+.1f (fit %.1fpx, %d pts)' % pa)


def ground_xy(u, v, f, cx, cy, hy):
    """Image point -> ground-plane coordinates (x right, z away), camera height = 1 unit.
    Camera pitch comes from the horizon row hy (roll assumed ~0)."""
    th = math.atan((hy - cy) / f)
    dx, dy, dz = (u - cx) / f, (v - cy) / f, 1.0
    yw = dy * math.cos(th) - dz * math.sin(th)        # world 'down' component
    zw = dy * math.sin(th) + dz * math.cos(th)
    if yw <= 1e-6: return None                        # at or above the horizon
    s = 1.0 / yw
    return dx * s, zw * s


def path_ground(pts, ball, ref_x, hor_y, f, cx, cy, win=0.026):
    g = [(t,) + ground_xy(x, y, f, cx, cy, hor_y) for t, x, y in pts if abs(t) <= win and ground_xy(x, y, f, cx, cy, hor_y)]
    if len(g) < 4: return None
    g = np.array(g)
    bxy = np.array(ground_xy(ball[0], ball[1], f, cx, cy, hor_y))
    tc = g[np.argmin(np.hypot(g[:, 1] - bxy[0], g[:, 2] - bxy[1])), 0]
    t = g[:, 0] - tc
    if (t > 0).sum() < 1 or (t < 0).sum() < 2: return None
    ax, az = np.polyfit(t, g[:, 1], 2), np.polyfit(t, g[:, 2], 2)
    vx, vz = ax[1], az[1]
    # straight down the range on the ground
    th = math.atan((hor_y - cy) / f)
    rx, rz = (ref_x - cx) / f, ((hor_y - cy) / f) * math.sin(th) + math.cos(th)
    ang = math.degrees(math.atan2(vx, vz) - math.atan2(rx, rz))
    return ang, len(g), int((t > 0).sum())
