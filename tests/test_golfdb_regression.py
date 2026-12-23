"""
Phase timing against GolfDB's hand labels (McNally et al. 2019).

Skipped unless the GolfDB label file and the cached poses from
scripts/calibrate.py golfdb are present on this computer. Uses the cache only, so
it runs in seconds. Thresholds sit a little above the Dec 2026 results (100-clip
sample: address ~240 ms, top ~85 ms, impact ~40 ms median error) so a change that
makes phase detection worse fails loudly.
"""
import glob
import os
import pickle
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
PKL = ROOT.parent / "golfdb" / "golfdb-master" / "data" / "golfDB.pkl"
POSES = ROOT / "data" / "calib" / "golfdb" / "poses"

pytestmark = pytest.mark.skipif(not (PKL.exists() and POSES.exists()), reason="GolfDB data not on this computer")


def test_phase_timing_against_hand_labels():
    import pandas as pd
    from core.quality import mask_unusable
    from core.timebase import resolve_time_scale, rescale
    from sports.golf.metrics import ANALYZER
    df = pd.read_pickle(PKL).set_index("id")
    clubs = {"driver": "driver", "fairway": "fairway", "hybrid": "fairway", "iron": "iron", "wedge": "wedge"}
    err = {"address": [], "top_of_backswing": [], "impact": []}
    files = sorted(glob.glob(str(POSES / "*.poses.pkl")))[:200]
    for f in files:
        i = int(os.path.basename(f).split(".")[0])
        if i not in df.index:
            continue
        r = df.loc[i]
        ev = np.array(r.events) - r.events[0]
        fr = mask_unusable(pickle.load(open(f, "rb")))
        t = resolve_time_scale(fr, ANALYZER, "golf", clubs.get(r.club))
        ph = {p.name: p.frame_idx for p in ANALYZER.detect_phases(rescale(fr, t["factor"]), club=clubs.get(r.club))}
        ds = max(1, ev[6] - ev[4])          # labelled downswing = the clock (≈ 290 ms)
        for name, j in (("address", 1), ("top_of_backswing", 4), ("impact", 6)):
            err[name].append(abs(ph[name] - ev[j]) / ds * 290)
    assert len(err["impact"]) >= 50
    print({k: round(float(np.median(v))) for k, v in err.items()}, "ms median error over", len(err["impact"]), "swings")
    assert np.median(err["impact"]) < 70
    assert np.median(err["top_of_backswing"]) < 130
    assert np.median(err["address"]) < 400
