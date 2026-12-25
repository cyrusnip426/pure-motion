"""
Universal pose extraction layer.
Wraps YOLOv8-pose. All sport modules consume the output of this.

COCO 17-keypoint layout:
  0: nose       1: left_eye   2: right_eye
  3: left_ear   4: right_ear
  5: left_shoulder   6: right_shoulder
  7: left_elbow      8: right_elbow
  9: left_wrist     10: right_wrist
 11: left_hip       12: right_hip
 13: left_knee      14: right_knee
 15: left_ankle     16: right_ankle
"""

import os
import queue
import threading

import cv2
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Generator


# COCO keypoint indices — use these names in metric modules, not raw numbers
KP = {
    "nose": 0,
    "left_eye": 1, "right_eye": 2,
    "left_ear": 3, "right_ear": 4,
    "left_shoulder": 5, "right_shoulder": 6,
    "left_elbow": 7, "right_elbow": 8,
    "left_wrist": 9, "right_wrist": 10,
    "left_hip": 11, "right_hip": 12,
    "left_knee": 13, "right_knee": 14,
    "left_ankle": 15, "right_ankle": 16,
}


@dataclass
class PoseFrame:
    frame_idx: int
    timestamp_ms: float
    keypoints: np.ndarray   # (17, 3) — [x, y, confidence]
    bbox: tuple             # (x1, y1, x2, y2)
    detection_confidence: float


_MODELS = {}
_DEVICE = None


def compute_device():
    """('cuda:0', True, 'NVIDIA …') when a CUDA GPU and a CUDA build of PyTorch are present,
    else ('cpu', False, 'CPU'). Set PURE_MOTION_DEVICE=cpu to force the processor."""
    global _DEVICE
    if _DEVICE is None:
        _DEVICE = ("cpu", False, "CPU")
        if os.environ.get("PURE_MOTION_DEVICE", "").lower() != "cpu":
            try:
                import torch
                if torch.cuda.is_available():
                    # a real operation, not just detection: a PyTorch build without kernels for this
                    # card (e.g. a brand-new GPU generation) fails here and we stay on the CPU
                    x = torch.ones(8, 8, device="cuda:0")
                    _ = (x @ x).sum().item()
                    _DEVICE = ("cuda:0", True, torch.cuda.get_device_name(0))
            except Exception as e:     # noqa: BLE001 — no torch / broken driver / unsupported card: stay on CPU
                print(f"Pure Motion: GPU found but not usable with this PyTorch build ({type(e).__name__}); using the CPU. "
                      "See README > Speed.")
    return _DEVICE


def _model(model_path=None):
    """Load the YOLO pose model once per process."""
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ImportError("pip install ultralytics")
    path = model_path or _find_model()
    if path not in _MODELS:
        _MODELS[path] = YOLO(path)
    return _MODELS[path]


# Downscaled JPEGs of the frames analysed in the last full pass, per video, so the
# annotated video can be drawn without decoding the (slow, HEVC) source again.
FRAME_STORE: dict = {}


def open_video(path):
    """cv2.VideoCapture with hardware video decoding when the platform offers it (NVIDIA/Intel/AMD
    decoders via D3D11 on Windows), falling back to software decoding. PURE_MOTION_HWDEC=0 disables it."""
    if os.environ.get("PURE_MOTION_HWDEC", "1") != "0" and hasattr(cv2, "CAP_PROP_HW_ACCELERATION"):
        try:
            cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG,
                                   [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY])
            if cap.isOpened():
                ok = cap.grab()
                if ok:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    return cap
            cap.release()
        except Exception:          # noqa: BLE001
            pass
    return cv2.VideoCapture(str(path))


def _frame_times(cap, fps, want, start_idx=0, stop_ms=None):
    """Walk every frame; decode to an image only when want(idx, ts) is true.
    grab() without retrieve() skips colour conversion (~1/3 of decode time).
    Timestamps come from the decoder (real presentation time), not frame / fps:
    iPhone slow-motion files are variable-frame-rate (mostly 1/240 s apart with
    regular 1/80 s gaps). Falls back to frame / fps if the container has no times."""
    idx, last, use_pos = start_idx, -1.0, True
    while cap.grab():
        ts = cap.get(cv2.CAP_PROP_POS_MSEC) if use_pos else None
        if ts is None or (ts <= last and idx > start_idx):
            use_pos = False
            ts = idx / fps * 1000
        last = ts
        if stop_ms is not None and ts > stop_ms:
            break
        if want(idx, ts):
            ok, frame = cap.retrieve()
            if ok:
                yield idx, ts, frame
        idx += 1


def extract_poses(video_path: str, model_path: str = None, stride: int = None,
                  windows: list = None, imgsz: int = 640, keep_frames: bool = False) -> list[PoseFrame]:
    """
    Run YOLOv8-pose on the frames of a video.

    stride: analyse every n-th frame. Default: 2 for footage at 110 fps or more
            (still ~80–120 poses per second, plenty for golf timing), else 1.
    windows: optional [(start_ms, end_ms), ...]; frames outside are skipped
            (used to analyse only the swings in a long range clip).
    keep_frames: keep a downscaled JPEG of each analysed frame in FRAME_STORE.
    PoseFrame.frame_idx keeps the frame's number in the original video.
    """
    model = _model(model_path)
    cap = open_video(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if stride is None:
        stride = 2 if fps >= 110 else 1
    want = lambda i, t: i % stride == 0 and (not windows or any(a <= t <= b for a, b in windows))
    device, half, _ = compute_device()
    batch_n = 16 if device != "cpu" else 1
    frames, store = [], {}

    # decode in a background thread so the GPU never waits for the (CPU-bound) video decoder
    q = queue.Queue(maxsize=64)
    def produce():
        try:
            if windows:
                # jump to each swing instead of decoding the whole file up to it
                last_idx = -1
                for a, b in sorted(windows):
                    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, a - 400))
                    idx0 = int(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)
                    for item in _frame_times(cap, fps, lambda i, t: t >= a and want(i, t), start_idx=max(idx0, last_idx + 1),
                                             stop_ms=b):
                        last_idx = item[0]
                        q.put(item)
            else:
                for item in _frame_times(cap, fps, want):
                    q.put(item)
        finally:
            q.put(None)
    worker = threading.Thread(target=produce, daemon=True)
    worker.start()

    def run(batch):
        res = model([f for _, _, f in batch], verbose=False, imgsz=imgsz, device=device)
        for (idx, ts, frame), r in zip(batch, res):
            frames.append(_parse_result([r], idx, ts))
            if keep_frames:
                h, w = frame.shape[:2]
                sc = min(1.0, 1280 / max(h, w))
                small = cv2.resize(frame, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA) if sc < 1 else frame
                store[idx] = (cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes(), sc)

    batch = []
    while True:
        item = q.get()
        if item is None:
            break
        batch.append(item)
        if len(batch) >= batch_n:
            run(batch); batch = []
    if batch:
        run(batch)
    worker.join()
    cap.release()
    if keep_frames:
        FRAME_STORE.clear()                      # one video at a time
        FRAME_STORE[str(video_path)] = store
    return frames


def scan_poses(video_path: str, model_path: str = None, per_second: float = 12.0) -> list[PoseFrame]:
    """Quick low-detail pass: ~12 poses per second at a small image size. Enough to
    see where the hands move fast (the swings), several times cheaper than a full pass."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    step = max(1, int(round(fps / per_second)))
    return extract_poses(video_path, model_path, stride=step, imgsz=320)


def _parse_result(results, frame_idx: int, ts_ms: float) -> PoseFrame:
    if not results or results[0].keypoints is None:
        return PoseFrame(frame_idx, ts_ms, None, None, 0.0)

    r = results[0]
    if len(r.keypoints.data) == 0:
        return PoseFrame(frame_idx, ts_ms, None, None, 0.0)

    # Take the highest-confidence person if multiple detected
    confs = r.boxes.conf.cpu().numpy()
    best = int(np.argmax(confs))

    kps = r.keypoints.data[best].cpu().numpy()   # (17, 3)
    box = r.boxes.xyxy[best].cpu().numpy()
    conf = float(confs[best])

    return PoseFrame(frame_idx, ts_ms, kps, tuple(box), conf)


def _find_model() -> str:
    """Look for a yolo pose model in common locations."""
    candidates = [
        Path(__file__).resolve().parent.parent / "yolov8n-pose.pt",
        Path("yolov8n-pose.pt"),
        Path.home() / "yolov8n-pose.pt",
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    # Will auto-download
    return "yolov8n-pose.pt"


# ── Geometry helpers shared by all sport modules ─────────────────────────────

def angle_2d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """
    Angle at vertex b formed by points a-b-c, in degrees.
    Works on (x, y) arrays.
    """
    ba = a[:2] - b[:2]
    bc = c[:2] - b[:2]
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))


def line_angle_from_vertical(p1: np.ndarray, p2: np.ndarray) -> float:
    """
    Angle in degrees between the line p1→p2 and the vertical axis.
    Useful for spine tilt, shoulder tilt, etc.
    """
    dx = float(p2[0] - p1[0])
    dy = float(p2[1] - p1[1])  # positive = down in image coords
    return float(np.degrees(np.arctan2(abs(dx), abs(dy))))


def midpoint(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    return (p1[:2] + p2[:2]) / 2.0


def kp(frame: PoseFrame, name: str) -> np.ndarray:
    """Convenience: get a named keypoint (x, y, conf) from a PoseFrame."""
    return frame.keypoints[KP[name]]


def kp_visible(frame: PoseFrame, name: str, min_conf: float = 0.3) -> bool:
    return frame.keypoints is not None and frame.keypoints[KP[name]][2] >= min_conf
