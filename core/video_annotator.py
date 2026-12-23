"""
core/video_annotator.py
Draws pose skeleton, phase labels, angle measurements, and metric HUD
onto a copy of the swing video for visual biomechanical feedback.
"""
import cv2
import numpy as np
from pathlib import Path

# COCO 17-keypoint skeleton connections
SKELETON_CONNECTIONS = [
    (5, 6),   # shoulders
    (5, 11),  # left shoulder → left hip
    (6, 12),  # right shoulder → right hip
    (11, 12), # hips
    (5, 7), (7, 9),   # left arm
    (6, 8), (8, 10),  # right arm
    (11, 13), (13, 15),  # left leg
    (12, 14), (14, 16),  # right leg
    (0, 5), (0, 6),   # head → shoulders
]

PHASE_COLORS = {
    "address":          (0, 220, 255),   # cyan
    "top_of_backswing": (0, 140, 255),   # orange-ish
    "impact":           (50, 220, 60),   # green
    "finish":           (200, 80, 255),  # purple
    "stance":           (0, 220, 255),
    "load":             (0, 140, 255),
    "contact":          (50, 220, 60),
    "follow_through":   (200, 80, 255),
    "ready_position":   (0, 220, 255),
    "unit_turn":        (0, 140, 255),
}

PHASE_DISPLAY_NAMES = {
    "address":          "ADDRESS",
    "top_of_backswing": "TOP OF BACKSWING",
    "impact":           "IMPACT",
    "finish":           "FINISH",
    "stance":           "STANCE",
    "load":             "LOAD",
    "contact":          "CONTACT",
    "follow_through":   "FOLLOW THROUGH",
    "ready_position":   "READY POSITION",
    "unit_turn":        "UNIT TURN",
}

KP_IDX = {
    "nose": 0,
    "left_shoulder": 5, "right_shoulder": 6,
    "left_elbow": 7,    "right_elbow": 8,
    "left_wrist": 9,    "right_wrist": 10,
    "left_hip": 11,     "right_hip": 12,
    "left_knee": 13,    "right_knee": 14,
    "left_ankle": 15,   "right_ankle": 16,
}

# Interpolated zone labels between detected phases
INTER_ZONE_MAP = {
    ("address",          "top_of_backswing"): "BACKSWING",
    ("top_of_backswing", "impact"):           "DOWNSWING",
    ("impact",           "finish"):           "FOLLOW-THROUGH",
    ("stance",           "load"):             "LOADING",
    ("load",             "contact"):          "SWING",
    ("contact",          "finish"):           "FOLLOW-THROUGH",
    ("contact",          "follow_through"):   "FOLLOW-THROUGH",
    ("ready_position",   "unit_turn"):        "UNIT TURN",
    ("unit_turn",        "contact"):          "FORWARD SWING",
}


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def annotate_video(input_path, output_path, frames, phases, metrics_out, sport="golf"):
    """
    Draw overlays on the analysed frames of *input_path* and write *output_path*.

    Only frames that have a pose (PoseFrame.frame_idx = their number in the source
    video) are written, so frame k of the output is frames[k] — phase numbers in the
    report line up with the output video. High-frame-rate footage is written at
    30 fps, which plays back as slow motion; tall video is scaled to 1280 px.
    Returns the output's frame rate (use it to seek), or None on failure.
    """
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        return False

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ok0, first = cap.read()                      # real (auto-rotated) frame size
    if not ok0:
        cap.release()
        return None
    h, w = first.shape[:2]
    total = len(frames)
    # poses per second of real time (stride and variable frame rate included)
    span = (frames[-1].timestamp_ms - frames[0].timestamp_ms) / 1000 if len(frames) > 1 else 0
    eff_fps = (len(frames) - 1) / span if span > 0 else src_fps
    fps = 30.0 if eff_fps > 50 else eff_fps      # fast footage → slow-motion playback
    scale = min(1.0, 1280 / max(h, w))
    ow, oh = int(round(w * scale / 2) * 2), int(round(h * scale / 2) * 2)

    # Scale factor relative to 720p reference height
    fs = max(0.42, h / 900.0)

    # Sort phases chronologically
    phase_sorted  = sorted(phases, key=lambda p: p.frame_idx)
    phase_by_name = {p.name: p for p in phase_sorted}

    # Build frame→zone text map
    zone_map = _build_zone_map(phase_sorted, total)

    # Build highlight window (±8 frames around each phase)
    WINDOW = 8
    highlight: dict[int, tuple] = {}  # frame_idx → (phase_name, is_exact_frame)
    for ph in phase_sorted:
        for d in range(-WINDOW, WINDOW + 1):
            fi = ph.frame_idx + d
            if 0 <= fi < total:
                if fi not in highlight or d == 0:
                    highlight[fi] = (ph.name, d == 0)

    # Colour per metric key
    metric_colors: dict[str, tuple] = {}
    for m in metrics_out:
        if m.get("in_range"):
            metric_colors[m["key"]] = (50, 200, 60)
        elif m.get("score", 0) >= 60:
            metric_colors[m["key"]] = (50, 165, 255)
        else:
            metric_colors[m["key"]] = (60, 60, 230)

    # Build HUD chip list (bottom bar) — the 5 metrics that matter most for the goal
    _w = {"critical": 3, "high": 2, "medium": 1, "low": 0}
    hud_metrics = sorted(metrics_out, key=lambda m: -_w.get(m.get("priority", "medium"), 1))[:5]
    hud_items = []
    for m in hud_metrics:
        hud_items.append({
            "label":    m["label"].split("(")[0].strip()[:20],
            "value":    m["value"],
            "unit":     _ascii_unit(m.get("unit", "")),
            "in_range": m.get("in_range", False),
            "score":    m.get("score", 0),
            "color":    metric_colors.get(m["key"], (180, 180, 180)),
        })

    # Hand-path trail (baseball / softball): wrist midpoints over the ~60 ms before contact
    hand_trail = _build_hand_trail(frames, phase_by_name, metrics_out)

    # Golf guides: address hip line, head circle, backswing vs downswing hand path
    golf_guides = _build_golf_guides(frames, phase_by_name, metrics_out) if sport == "golf" else None

    # Open output writer — try H.264 first (browser-compatible), fallback mp4v
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out = None
    for fourcc_str in ("avc1", "mp4v", "xvid"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (ow, oh))
        if out.isOpened():
            break
        out = None

    if out is None:
        cap.release()
        return None

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fi = 0          # index into frames (= output frame number)
    vi = -1         # frame number in the source video
    while fi < len(frames):
        ret, img = cap.read()
        if not ret:
            break
        vi += 1
        if frames[fi].frame_idx is not None and vi < frames[fi].frame_idx:
            continue                              # frame skipped by the pose stride

        # --- Pose skeleton ---
        pose_frame = frames[fi] if fi < len(frames) else None
        kps = pose_frame.keypoints if pose_frame and pose_frame.keypoints is not None else None

        if kps is not None:
            hi_info = highlight.get(fi)
            if hi_info:
                ph_name, is_exact = hi_info
                skel_color = PHASE_COLORS.get(ph_name, (220, 220, 220))
                thickness  = 3 if is_exact else 2
            else:
                skel_color = (160, 160, 160)
                thickness  = 1

            _draw_skeleton(img, kps, skel_color, thickness, fs)

            # Exact phase frame → draw angle/axis overlays
            if kps is not None and hi_info and hi_info[1]:
                _draw_phase_overlays(
                    img, kps, hi_info[0], metrics_out, metric_colors, w, h, fs
                )

        # --- Golf guide lines (drawn under the skeleton labels) ---
        if golf_guides:
            _draw_golf_guides(img, golf_guides, fi, frames, metric_colors, fs)

        # --- Hand-path trail into contact ---
        if hand_trail and hand_trail["start"] <= fi <= hand_trail["contact"] + hand_trail["hold"]:
            _draw_hand_trail(img, hand_trail, fi, metric_colors, fs)

        # --- Zone banner (top) ---
        zone = zone_map.get(fi)
        if zone:
            _draw_zone_banner(img, zone, _zone_color(zone, phase_by_name), w, h, fs)

        # --- Metric HUD (bottom) ---
        _draw_metric_hud(img, hud_items, w, h, fs)

        if scale < 1.0:
            img = cv2.resize(img, (ow, oh), interpolation=cv2.INTER_AREA)
        out.write(img)
        fi += 1

    cap.release()
    out.release()
    return fps


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def _pt(kps, idx):
    return (int(kps[idx, 0]), int(kps[idx, 1]))

def _conf(kps, idx, min_c=0.25):
    return float(kps[idx, 2]) >= min_c

def _mid(p1, p2):
    return ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)


def _draw_skeleton(img, kps, color, thickness, fs):
    radius = max(4, int(6 * fs))
    for a, b in SKELETON_CONNECTIONS:
        if _conf(kps, a) and _conf(kps, b):
            cv2.line(img, _pt(kps, a), _pt(kps, b), color, thickness, cv2.LINE_AA)
    for idx in range(17):
        if _conf(kps, idx):
            cv2.circle(img, _pt(kps, idx), radius, color, -1, cv2.LINE_AA)
            cv2.circle(img, _pt(kps, idx), radius, (0, 0, 0), 1, cv2.LINE_AA)


def _text_shadow(img, text, pos, font, scale, color, thickness=1):
    x, y = int(pos[0]), int(pos[1])
    cv2.putText(img, text, (x + 1, y + 1), font, scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y),         font, scale, color,     thickness,     cv2.LINE_AA)


def _draw_zone_banner(img, zone_text, color, w, h, fs):
    banner_h = max(32, int(38 * fs))
    overlay  = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (8, 8, 12), -1)
    cv2.addWeighted(overlay, 0.60, img, 0.40, 0, img)
    # Coloured left accent bar
    cv2.rectangle(img, (0, 0), (5, banner_h), color, -1)
    _text_shadow(
        img, zone_text,
        (14, int(banner_h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.72 * fs, color, 2
    )


def _draw_metric_hud(img, hud_items, w, h, fs):
    if not hud_items:
        return
    hud_h   = max(28, int(32 * fs))
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h - hud_h), (w, h), (8, 8, 12), -1)
    cv2.addWeighted(overlay, 0.70, img, 0.30, 0, img)

    chip_w = w // len(hud_items)
    for i, item in enumerate(hud_items):
        cx   = i * chip_w
        clr  = item["color"]
        dot_r = max(5, int(5 * fs))
        dot_x = cx + dot_r + 7
        dot_y = h - hud_h // 2
        cv2.circle(img, (dot_x, dot_y), dot_r, clr, -1, cv2.LINE_AA)

        score_str = "OK" if item["in_range"] else f"{item['score']}%"
        txt = f"{item['label']}: {item['value']}{item['unit']} {score_str}"
        _text_shadow(
            img, txt,
            (dot_x + dot_r + 5, dot_y + int(5 * fs)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.37 * fs, clr
        )


def _draw_phase_overlays(img, kps, phase_name, metrics_out, metric_colors, w, h, fs):
    metric_map = {m["key"]: m for m in metrics_out}

    if phase_name == "address":
        _overlay_spine_tilt(img, kps, metric_map, metric_colors, fs)
        _overlay_knee_flex(img, kps, metric_map, metric_colors, fs)

    elif phase_name == "top_of_backswing":
        _overlay_x_factor(img, kps, metric_map, metric_colors, fs)

    elif phase_name in ("impact", "contact"):
        if _conf(kps, KP_IDX["left_hip"]) and _conf(kps, KP_IDX["right_hip"]):
            _draw_axis_line(img, kps, "left_hip",      "right_hip",      (180, 200, 220), fs, label="HIP AXIS")
        if _conf(kps, KP_IDX["left_shoulder"]) and _conf(kps, KP_IDX["right_shoulder"]):
            _draw_axis_line(img, kps, "left_shoulder", "right_shoulder", (220, 220, 180), fs, label="SHOULDER AXIS")

    elif phase_name in ("finish", "follow_through"):
        # Just highlight — no special overlays needed
        pass


def _overlay_spine_tilt(img, kps, metric_map, metric_colors, fs):
    needed = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
    if not all(_conf(kps, KP_IDX[n]) for n in needed):
        return

    ls = kps[KP_IDX["left_shoulder"],  :2]
    rs = kps[KP_IDX["right_shoulder"], :2]
    lh = kps[KP_IDX["left_hip"],       :2]
    rh = kps[KP_IDX["right_hip"],      :2]

    shoulder_mid = ((ls + rs) / 2).astype(int)
    hip_mid      = ((lh + rh) / 2).astype(int)

    m     = metric_map.get("spine_tilt_address")
    if not m:
        return
    color = metric_colors.get("spine_tilt_address", (200, 200, 200))

    dx = int(shoulder_mid[0] - hip_mid[0])
    dy = int(shoulder_mid[1] - hip_mid[1])
    ext = 1.5
    p_start = (int(hip_mid[0] - dx * 0.3), int(hip_mid[1] - dy * 0.3))
    p_end   = (int(hip_mid[0] + dx * ext), int(hip_mid[1] + dy * ext))
    cv2.line(img, p_start, p_end, color, 2, cv2.LINE_AA)

    # Vertical reference
    vert_top = (int(hip_mid[0]), max(0, int(hip_mid[1]) - 90))
    vert_bot = (int(hip_mid[0]), int(hip_mid[1]) + 20)
    cv2.line(img, vert_top, vert_bot, (140, 140, 140), 1, cv2.LINE_AA)

    # Angle arc
    _draw_angle_arc(
        img,
        (int(hip_mid[0]), int(hip_mid[1])),
        vert_top,
        tuple(shoulder_mid.tolist()),
        int(50 * fs), color,
        f"{m.get('value','?')} deg", fs
    )

    # Label chip
    lx = int(shoulder_mid[0]) + int(12 * fs)
    ly = int(shoulder_mid[1])
    _chip(
        img,
        f"SPINE TILT  {m.get('value','?')} deg",
        (lx, ly), color,
        "OK" if m.get("in_range") else f"{m.get('score', 0)}%",
        fs
    )


def _overlay_knee_flex(img, kps, metric_map, metric_colors, fs):
    needed = ["left_hip", "left_knee", "left_ankle"]
    if not all(_conf(kps, KP_IDX[n]) for n in needed):
        return

    lh    = _pt(kps, KP_IDX["left_hip"])
    lk    = _pt(kps, KP_IDX["left_knee"])
    la    = _pt(kps, KP_IDX["left_ankle"])
    m     = metric_map.get("knee_flex_address")
    if not m:
        return
    color = metric_colors.get("knee_flex_address", (200, 200, 200))

    _draw_angle_arc(img, lk, lh, la, int(45 * fs), color, f"{m.get('value','?')} deg", fs)
    _chip(
        img,
        f"KNEE FLEX  {m.get('value','?')} deg",
        (lk[0] + 15, lk[1] - 10), color,
        "OK" if m.get("in_range") else f"{m.get('score', 0)}%",
        fs
    )


def _overlay_x_factor(img, kps, metric_map, metric_colors, fs):
    needed = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
    if not all(_conf(kps, KP_IDX[n]) for n in needed):
        return

    m     = metric_map.get("x_factor")
    if not m:
        return
    color = metric_colors.get("x_factor", (200, 200, 200))

    _draw_axis_line(img, kps, "left_hip",      "right_hip",      (100, 200, 255), fs, label="HIP AXIS")
    _draw_axis_line(img, kps, "left_shoulder", "right_shoulder", color,           fs, label="SHOULDER AXIS")

    ls  = _pt(kps, KP_IDX["left_shoulder"])
    rs  = _pt(kps, KP_IDX["right_shoulder"])
    mid = _mid(ls, rs)
    _chip(
        img,
        f"X-FACTOR  {m.get('value','?')} deg",
        (mid[0] - 60, mid[1] - 55), color,
        "OK" if m.get("in_range") else f"{m.get('score', 0)}%",
        fs
    )


def _draw_axis_line(img, kps, kp_a, kp_b, color, fs, label=""):
    if not (_conf(kps, KP_IDX[kp_a]) and _conf(kps, KP_IDX[kp_b])):
        return
    pa = np.array(kps[KP_IDX[kp_a], :2], dtype=float)
    pb = np.array(kps[KP_IDX[kp_b], :2], dtype=float)
    d  = pb - pa
    ext = 0.5
    p1 = (int(pa[0] - d[0] * ext), int(pa[1] - d[1] * ext))
    p2 = (int(pb[0] + d[0] * ext), int(pb[1] + d[1] * ext))
    cv2.line(img, p1, p2, color, 2, cv2.LINE_AA)
    if label:
        mid = (int((p1[0] + p2[0]) / 2), int((p1[1] + p2[1]) / 2 - 10))
        _text_shadow(img, label, mid, cv2.FONT_HERSHEY_SIMPLEX, 0.38 * fs, color)


def _draw_angle_arc(img, vertex, p1, p2, radius, color, label, fs):
    vx, vy = int(vertex[0]), int(vertex[1])
    a1 = float(np.degrees(np.arctan2(int(p1[1]) - vy, int(p1[0]) - vx)))
    a2 = float(np.degrees(np.arctan2(int(p2[1]) - vy, int(p2[0]) - vx)))

    start_a = min(a1, a2)
    end_a   = max(a1, a2)
    if end_a - start_a > 180:
        start_a, end_a = end_a, end_a + (360 - (end_a - start_a))

    cv2.ellipse(img, (vx, vy), (radius, radius), 0,
                start_a, end_a, color, 2, cv2.LINE_AA)

    mid_a = (start_a + end_a) / 2
    lx = int(vx + (radius + 16) * np.cos(np.radians(mid_a)))
    ly = int(vy + (radius + 16) * np.sin(np.radians(mid_a)))
    _text_shadow(img, label, (lx - 14, ly + 5),
                 cv2.FONT_HERSHEY_SIMPLEX, 0.55 * fs, color, 2)


def _chip(img, label, pos, bg_color, status, fs):
    x, y = int(pos[0]), int(pos[1])
    text  = f"{label}  {status}"
    font  = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48 * fs
    (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
    pad     = max(5, int(6 * fs))
    overlay = img.copy()
    cv2.rectangle(overlay, (x - pad, y - th - pad), (x + tw + pad, y + pad), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.80, img, 0.20, 0, img)
    cv2.rectangle(img, (x - pad, y - th - pad), (x + tw + pad, y + pad), bg_color, 1)
    _text_shadow(img, text, (x, y), font, scale, (240, 240, 240))


def _ascii_unit(unit):
    """OpenCV's Hershey fonts can't draw '°' — spell units in ASCII for the video."""
    return {"degrees": " deg", "°": " deg"}.get(unit, unit if unit.isascii() else "")


def _wrist_mid(k, min_c=0.3):
    lw, rw = k[KP_IDX["left_wrist"]], k[KP_IDX["right_wrist"]]
    if lw[2] < min_c or rw[2] < min_c:
        return None
    return (int((lw[0] + rw[0]) / 2), int((lw[1] + rw[1]) / 2))


def _build_golf_guides(frames, phase_by_name, metrics_out):
    """
    Persistent coaching guides for golf, each shown only when its metric exists:
      early_extension      → vertical line through the hips at address
      head_movement        → circle around the head at address
      transition_hand_path → backswing hand path (grey) vs downswing (metric colour)
    """
    keys = {m["key"]: m for m in metrics_out}
    addr, top, imp = (phase_by_name.get(n) for n in ("address", "top_of_backswing", "impact"))
    if addr is None or imp is None or addr.frame_idx >= len(frames):
        return None
    ka = frames[addr.frame_idx].keypoints
    if ka is None:
        return None
    end = imp.frame_idx + 20
    g = {"start": addr.frame_idx, "end": end, "impact": imp.frame_idx}

    ls, rs = ka[KP_IDX["left_shoulder"]], ka[KP_IDX["right_shoulder"]]
    lh, rh = ka[KP_IDX["left_hip"]], ka[KP_IDX["right_hip"]]
    torso = float(np.hypot((ls[0] + rs[0] - lh[0] - rh[0]) / 2, (ls[1] + rs[1] - lh[1] - rh[1]) / 2)) or 1.0

    if "early_extension" in keys:
        g["hip_x"] = int((lh[0] + rh[0]) / 2)
        g["hip_y"] = int((lh[1] + rh[1]) / 2)
        g["torso"] = torso
    if "head_movement" in keys and ka[KP_IDX["nose"]][2] > 0.25:
        g["head"] = (int(ka[KP_IDX["nose"]][0]), int(ka[KP_IDX["nose"]][1]))
        g["head_r"] = max(12, int(0.15 * torso))
    if "transition_hand_path" in keys and top is not None:
        back, down = [], []
        for i in range(addr.frame_idx, min(top.frame_idx + 1, len(frames))):
            k = frames[i].keypoints
            p = _wrist_mid(k) if k is not None else None
            if p:
                back.append((i, p))
        for i in range(top.frame_idx, min(imp.frame_idx + 1, len(frames))):
            k = frames[i].keypoints
            p = _wrist_mid(k) if k is not None else None
            if p:
                down.append((i, p))
        g["back"], g["down"] = back, down
    return g


def _draw_golf_guides(img, g, fi, frames, metric_colors, fs):
    if not (g["start"] <= fi <= g["end"]):
        return
    th = max(2, int(2 * fs))
    if "hip_x" in g:
        color = metric_colors.get("early_extension", (200, 200, 200))
        x, y0, y1 = g["hip_x"], int(g["hip_y"] - 0.9 * g["torso"]), int(g["hip_y"] + 0.9 * g["torso"])
        for y in range(y0, y1, 18):                     # dashed vertical line
            cv2.line(img, (x, y), (x, min(y + 10, y1)), color, th, cv2.LINE_AA)
        k = frames[fi].keypoints if fi < len(frames) else None
        if k is not None:
            hx = int((k[KP_IDX["left_hip"]][0] + k[KP_IDX["right_hip"]][0]) / 2)
            hy = int((k[KP_IDX["left_hip"]][1] + k[KP_IDX["right_hip"]][1]) / 2)
            cv2.circle(img, (hx, hy), max(5, int(6 * fs)), color, -1, cv2.LINE_AA)
        _text_shadow(img, "ADDRESS HIP LINE", (x + 8, y0 + int(14 * fs)),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.42 * fs, color)
    if "head" in g and fi <= g["impact"] + 8:
        color = metric_colors.get("head_movement", (200, 200, 200))
        cv2.circle(img, g["head"], g["head_r"], color, th, cv2.LINE_AA)
    if "back" in g:
        pts = [p for (i, p) in g["back"] if i <= fi]
        if len(pts) >= 2:
            cv2.polylines(img, [np.array(pts, np.int32)], False, (170, 170, 170), th, cv2.LINE_AA)
        color = metric_colors.get("transition_hand_path", (200, 200, 200))
        pts = [p for (i, p) in g["down"] if i <= fi]
        if len(pts) >= 2:
            cv2.polylines(img, [np.array(pts, np.int32)], False, color, th + 1, cv2.LINE_AA)
        if fi >= g["impact"] and g["down"]:
            x, y = g["down"][len(g["down"]) // 2][1]
            _text_shadow(img, "DOWNSWING HAND PATH", (x + 10, y),
                         cv2.FONT_HERSHEY_SIMPLEX, 0.42 * fs, color)


def _build_hand_trail(frames, phase_by_name, metrics_out, window_ms=60.0):
    """Collect wrist-midpoint positions from ~window_ms before contact up to contact."""
    metric = next((m for m in metrics_out if m["key"] == "hand_path_angle"), None)
    contact = phase_by_name.get("contact")
    if metric is None or contact is None or contact.frame_idx >= len(frames):
        return None
    ci = contact.frame_idx
    t_c = frames[ci].timestamp_ms
    start = ci
    while start > 0 and t_c - frames[start - 1].timestamp_ms <= window_ms:
        start -= 1
    # Show a slightly longer lead-in so the trail is visible on screen
    start = max(0, start - max(3, 2 * (ci - start)))
    pts = []
    for i in range(start, ci + 1):
        k = frames[i].keypoints
        if k is None:
            continue
        lw, rw = k[KP_IDX["left_wrist"]], k[KP_IDX["right_wrist"]]
        if lw[2] < 0.3 or rw[2] < 0.3:
            continue
        pts.append((i, (int((lw[0] + rw[0]) / 2), int((lw[1] + rw[1]) / 2))))
    if len(pts) < 2:
        return None
    return {"start": start, "contact": ci, "hold": 12, "pts": pts, "metric": metric}


def _draw_hand_trail(img, trail, fi, metric_colors, fs):
    m = trail["metric"]
    color = metric_colors.get(m["key"], (200, 200, 200))
    pts = [p for (i, p) in trail["pts"] if i <= fi]
    if len(pts) >= 2:
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, color,
                      max(2, int(4 * fs)), cv2.LINE_AA)
        # Arrow head on the last segment shows direction of travel
        cv2.arrowedLine(img, pts[-2], pts[-1], color, max(2, int(4 * fs)),
                        cv2.LINE_AA, tipLength=0.5)
    for p in pts:
        cv2.circle(img, p, max(3, int(4 * fs)), color, -1, cv2.LINE_AA)
    if fi >= trail["contact"] and pts:
        status = "OK" if m.get("in_range") else ("CLOSE" if m.get("score", 0) >= 60 else "FIX")
        # Label sits below the trail so it never covers the path itself
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        x = min(xs)
        y = max(ys) + int(40 * fs)
        _chip(img, f"HAND PATH {m['value']:+.1f} deg", (x, y), color, status, fs)


# ---------------------------------------------------------------------------
# Zone map helpers
# ---------------------------------------------------------------------------

def _build_zone_map(phase_sorted, n_frames):
    zone_map = {}
    if not phase_sorted:
        return zone_map

    # Pre-swing frames
    for fi in range(phase_sorted[0].frame_idx):
        zone_map[fi] = "PRE-SWING"

    for i, ph in enumerate(phase_sorted):
        zone_map[ph.frame_idx] = PHASE_DISPLAY_NAMES.get(ph.name, ph.name.upper())
        if i + 1 < len(phase_sorted):
            next_ph = phase_sorted[i + 1]
            key = (ph.name, next_ph.name)
            inter_label = INTER_ZONE_MAP.get(
                key, f"{PHASE_DISPLAY_NAMES.get(ph.name, ph.name.upper())} > {PHASE_DISPLAY_NAMES.get(next_ph.name, next_ph.name.upper())}"
            )
            for fi in range(ph.frame_idx + 1, next_ph.frame_idx):
                zone_map[fi] = inter_label

    last = phase_sorted[-1]
    for fi in range(last.frame_idx + 1, n_frames):
        zone_map[fi] = PHASE_DISPLAY_NAMES.get(last.name, last.name.upper())

    return zone_map


def _zone_color(zone, phase_by_name):
    for ph_name, ph_disp in PHASE_DISPLAY_NAMES.items():
        if zone == ph_disp and ph_name in phase_by_name:
            return PHASE_COLORS.get(ph_name, (220, 220, 220))
    return (180, 155, 110)  # warm amber for transition zones
