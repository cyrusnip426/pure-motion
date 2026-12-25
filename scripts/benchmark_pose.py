"""
How fast does body tracking run on this computer?

    python scripts/benchmark_pose.py path/to/clip.MOV          # GPU if available
    python scripts/benchmark_pose.py path/to/clip.MOV --cpu    # force the processor

Analyses the first few seconds of the clip (no cache) and prints frames per second.
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if "--cpu" in sys.argv:
    os.environ["PURE_MOTION_DEVICE"] = "cpu"

from core.pose_extractor import compute_device, extract_poses   # noqa: E402

clip = next((a for a in sys.argv[1:] if not a.startswith("--")), None)
if not clip:
    sys.exit(__doc__)
seconds = 4.0
dev = compute_device()
print(f"Device: {dev[2]} ({dev[0]}, half precision: {dev[1]})")
extract_poses(clip, windows=[(0, 300)])                          # warm-up: loads the model
t0 = time.time()
frames = extract_poses(clip, stride=1, windows=[(0, seconds * 1000)])
dt = time.time() - t0
found = sum(f.keypoints is not None for f in frames)
print(f"{len(frames)} frames in {dt:.1f} s  ->  {len(frames) / dt:.0f} frames per second  (body found in {found})")
