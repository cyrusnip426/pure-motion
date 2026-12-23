"""Shared test setup: import paths, a throwaway database, synthetic swings."""
import os
import sys
import tempfile
from pathlib import Path

# never touch the real accounts database, even at import time
os.environ["PURE_MOTION_DB"] = str(Path(tempfile.mkdtemp()) / "import.db")

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.pose_extractor import PoseFrame, KP  # noqa: E402


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    """Every test gets its own empty accounts database."""
    import api.accounts as A
    monkeypatch.setattr(A, "DB_PATH", tmp_path / "test.db")
    A.init_db()
    from api.plans import init_plans
    init_plans()
    yield


def _lerp(a, b, t):
    return a + (b - a) * t


def make_swing(n=120, fps=60.0, t0=0.0, idx0=0, ee=15.0, face_on=False, jitter=0.0, seed=0):
    """A synthetic down-the-line (or face-on) swing: still at address, hands up to the
    top, down to impact, up to the finish. `ee` = how far the hips move toward the ball (px)."""
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n):
        k = np.zeros((17, 3)); k[:, 2] = 0.9
        if i < 20: sb, sd, sf = 0, None, None
        elif i <= 60: sb, sd, sf = (i - 20) / 40, None, None
        elif i <= 75: sb, sd, sf = 1, (i - 60) / 15, None
        else: sb, sd, sf = 1, 1, min(1, (i - 75) / 25)
        if sd is None:
            wx, wy = 420 - 120 * sb, 430 - 280 * sb
        elif sf is None:
            wx, wy = 300 + 120 * sd + 60 * np.sin(np.pi * sd), 150 + 280 * sd
        else:
            wx, wy = _lerp(420, 250, sf), _lerp(430, 150, sf)
        e = 0 if sd is None else ee * (sd if sf is None else 1)
        tilt = np.radians(30 - (0 if sd is None else 8 * (sd if sf is None else 1)))
        hx, hy = 300 + e, 400
        sx, sy = hx + 150 * np.sin(tilt), hy - 150 * np.cos(tilt)
        k[KP["left_hip"]] = [hx - 4, hy, .9]; k[KP["right_hip"]] = [hx + 4, hy, .9]
        k[KP["left_shoulder"]] = [sx - 3, sy, .9]; k[KP["right_shoulder"]] = [sx + 3, sy, .9]
        k[KP["nose"]] = [sx + 25, sy - 30, .9]
        for side in ("left", "right"):
            k[KP[f"{side}_knee"]] = [hx + 30, 500, .9]; k[KP[f"{side}_ankle"]] = [hx + 10, 600, .9]
            k[KP[f"{side}_wrist"]] = [wx, wy, .9]
            k[KP[f"{side}_elbow"]] = [(wx + sx) / 2, (wy + sy) / 2, .9]
        if face_on:
            cx = (k[KP["left_shoulder"], 0] + k[KP["right_shoulder"], 0]) / 2
            k[KP["left_shoulder"], 0], k[KP["right_shoulder"], 0] = cx - 70, cx + 70
            hc = (k[KP["left_hip"], 0] + k[KP["right_hip"], 0]) / 2
            k[KP["left_hip"], 0], k[KP["right_hip"], 0] = hc - 50, hc + 50
        if jitter:
            k[:, :2] += rng.normal(0, jitter, (17, 2))
        frames.append(PoseFrame(idx0 + i, t0 + i * 1000 / fps, k, (0, 0, 640, 640), .9))
    return frames


@pytest.fixture
def swing():
    return make_swing()
