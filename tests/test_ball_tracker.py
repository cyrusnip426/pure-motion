"""Ball flight on a synthetic down-the-line clip whose true start direction and launch are known."""
import math

import cv2
import numpy as np
import pytest

from core import ball_tracker as B

W, H, FPS = 540, 960, 240.0
F = B.FOCAL * H
CX = W / 2
HOR = H / 2 + 20            # horizon row (camera tilted very slightly up)
BALL = (300.0, 800.0)


def _scene():
    img = np.full((H, W, 3), (200, 205, 200), np.uint8)                 # sky / wall
    img[int(HOR):int(HOR) + 120] = (70, 150, 80)                         # grass beyond
    img[int(HOR) + 120:] = (150, 152, 148)                               # concrete floor of the bay
    # mat: a trapezoid whose sides meet on the horizon straight ahead of the camera
    vp = np.array([CX, HOR])
    pts = []
    for x_near in (40, W - 40):
        near = np.array([x_near, H - 20.0])
        far = near + (vp - near) * 0.42
        pts.append((near, far))
    poly = np.array([pts[0][0], pts[0][1], pts[1][1], pts[1][0]], np.int32)
    cv2.fillPoly(img, [poly], (40, 95, 45))
    rng = np.random.default_rng(1)
    noise = rng.integers(-6, 7, img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _render(path, start_deg, launch_deg, t_imp=0.6, dur=1.2):
    """Ball at rest, then flying along the projected straight line toward the vanishing point
    of its direction: x(t) = (x0 + b t) / (1 + c t)."""
    vpx = CX + F * math.tan(math.radians(start_deg))
    vpy = HOR - math.hypot(F, vpx - CX) * math.tan(math.radians(launch_deg))
    c = 18.0                                                             # depth rate (1/s)
    b, d = vpx * c - BALL[0] * 0, vpy * c
    bg = _scene()
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(int(dur * FPS)):
        t = i / FPS
        img = bg.copy()
        if t < t_imp:
            p, r = BALL, 9
        else:
            u = t - t_imp
            p = ((BALL[0] + b * u) / (1 + c * u), (BALL[1] + d * u) / (1 + c * u))
            r = max(1, 9 / (1 + c * u))
        cv2.circle(img, (int(round(p[0])), int(round(p[1]))), int(round(r)), (240, 240, 240), -1, cv2.LINE_AA)
        out.write(img)
    out.release()
    return t_imp


def test_vanishing_point_fit_is_exact_on_a_projected_line():
    x0, y0, b, d, c = 300.0, 800.0, 6000.0, 4000.0, 15.0
    pts = [(t, (x0 + b * t) / (1 + c * t), (y0 + d * t) / (1 + c * t)) for t in np.arange(0, 0.2, 1 / 160)]
    fit = B.fit_line_model(pts)
    assert fit["rms"] < 1e-6
    assert abs(fit["vp"][0] - b / c) < 1e-3 and abs(fit["vp"][1] - d / c) < 1e-3


def test_mat_edges_give_straight_down_the_range():
    vp = B.mat_vanishing_point(_scene(), BALL)
    assert vp is not None
    assert abs(vp[0] - CX) < 15 and abs(vp[1] - HOR) < 25


@pytest.mark.parametrize("start,launch", [(4.0, 12.0), (-6.0, 9.0)])
def test_synthetic_shot_is_measured(tmp_path, start, launch):
    path = tmp_path / "shot.mp4"
    t_imp = _render(path, start, launch)
    res = B.analyse(path, [(1, t_imp + 0.03)], factor=1.0, file_fps=FPS)
    sw = res["swings"][1]
    assert sw["found"], res
    assert res["reference"] == "range"
    assert abs(sw["start_deg"] - start) < 1.5
    assert abs(sw["launch_deg"] - launch) < 2.0


def test_normal_speed_video_is_skipped():
    res = B.analyse("nothing.mp4", [(1, 1.0)], factor=1.0, file_fps=30)
    assert res["available"] is False and "slow-motion" in res["note"]
