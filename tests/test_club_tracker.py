"""Club path / attack from a synthetic swing arc, and the curve rules."""
import math

import numpy as np
import pytest

from core import club_tracker as C

W, H = 1080, 1920
HOR = 957.0
BALL = (763.0, 1238.0)
REF_X = 557.0


def _arc_points(path_deg, attack_deg, R=1.6, noise=2.0):
    cam = C._Cam(W, H, HOR)
    Bw = cam.ray(*BALL) * (cam.f * C.BALL_M / 17)
    rng = cam.R @ np.array([(REF_X - cam.cx) / cam.f, (HOR - cam.cy) / cam.f, 1.0]); rng[1] = 0; rng = C._unit(rng)
    right = C._unit(np.cross(rng, [0, -1.0, 0])); up = np.array([0, -1.0, 0])
    b, e = math.radians(path_deg), math.radians(attack_deg)
    T = C._unit(math.cos(e) * (math.cos(b) * rng + math.sin(b) * right) + math.sin(e) * up)
    uin = C._unit(up * 0.75 - right * 0.66); uin = C._unit(uin - np.dot(uin, T) * T)   # centre up, toward the golfer
    Cc = Bw + R * uin
    ts = np.arange(-0.06, 0.07, 0.0042)
    phi = 28 * ts
    P = Cc[None, :] + R * (np.cos(phi)[:, None] * (-uin)[None, :] + np.sin(phi)[:, None] * T[None, :])
    uv = cam.proj(P) + np.random.default_rng(1).normal(0, noise, (len(ts), 2))
    return [(t, u, v) for t, (u, v) in zip(ts, uv)]


@pytest.mark.parametrize("path,attack", [(2.5, 4.0), (-5.0, -4.0), (7.0, -2.0)])
def test_arc_fit_recovers_path_and_attack(path, attack):
    fit = C.fit_arc(_arc_points(path, attack), BALL, 17, REF_X, HOR, (W, H), "driver")
    assert abs(fit["path_deg"] - path) < 1.0
    assert abs(fit["attack_deg"] - attack) < 1.0
    assert fit["px_err"] < 5


def test_curve_words():
    assert C.curve_word(10) == "slice" and C.curve_word(4) == "fade" and C.curve_word(1) == "straight"
    assert C.curve_word(-8) == "hook" and C.curve_word(-3) == "draw"
    assert C.curve_word(10, right_handed=False) == "hook"      # face right of path curves right = hook for a lefty


def test_summary_uses_clean_swings_only():
    rows = [{"found": True, "path_deg": 2.6, "attack_deg": 3.7, "face_deg": 12.6, "face_to_path": 10.0},
            {"found": True, "path_deg": 1.8, "attack_deg": 4.7, "face_deg": 13.4, "face_to_path": 11.6},
            {"found": False}]
    s = C.summary(rows)
    assert s["swings"] == 2 and s["curve"] == "slice" and s["path_word"] == "in-to-out"
    assert s["face_word"] == "open to the path"
