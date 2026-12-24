"""
core/coach_overlay.py
Golf "coach" video: the analysed swings only, with clear right/wrong callouts.

What it draws
  • a light skeleton so the body is easy to follow
  • the HAND path of the current swing: backswing in blue, downswing in orange
    (the wrists — the clubhead itself isn't tracked)
  • reference lines that make faults visible: the hip line from address (early
    extension), the spine line, a head circle from address
  • at address, top and impact the video pauses ~1 s and shows the numbers
    measured at that moment, each with a tick (in the target range) or a cross
  • a banner with the swing number and phase
  • down-the-line: a ball tracer — solid where the ball was actually tracked, dashed where its
    start line is projected (no curve: we can't see it) — then a pause with start line and launch

Output: only the frames that were analysed (two-pass extraction already dropped
the time between swings), written at 30 fps — high-frame-rate footage plays as
slow motion. Returns {"fps", "times", "swings"} so the app can seek: times[k]
is the second at which analysed frame k first appears.
"""

from pathlib import Path

import cv2
import numpy as np

K = {"nose": 0, "l_ear": 3, "r_ear": 4, "l_sh": 5, "r_sh": 6, "l_el": 7, "r_el": 8, "l_wr": 9, "r_wr": 10,
     "l_hip": 11, "r_hip": 12, "l_kn": 13, "r_kn": 14, "l_an": 15, "r_an": 16}
BONES = [(5, 6), (5, 11), (6, 12), (11, 12), (5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16)]

# BGR
WHITE, INK = (245, 245, 245), (24, 22, 18)
GOOD, BAD, WARN = (90, 200, 60), (60, 70, 235), (40, 170, 240)
BACK_C, DOWN_C = (235, 170, 40), (31, 91, 255)      # blue backswing, tracer-orange downswing
REF_C = (255, 255, 255)

HOLD_S = 1.1            # pause at each key position
OUT_FPS = 30.0

PHASE_KEYS = {
    "address": ["spine_tilt_address", "knee_flex_address"],
    "top_of_backswing": ["shoulder_turn_top", "hip_turn_top", "x_factor"],
    "impact": ["early_extension", "posture_retention", "head_movement", "posture_stability",
               "transition_hand_path", "tempo_ratio", "x_factor_stretch", "shoulder_arc",
               "tempo_putt", "stroke_ratio", "hip_sway", "arm_triangle"],
}
SHORT = {
    "spine_tilt_address": "Spine tilt", "knee_flex_address": "Knee flex", "shoulder_turn_top": "Shoulder turn",
    "hip_turn_top": "Hip turn", "x_factor": "X-factor", "early_extension": "Early extension",
    "posture_retention": "Posture held", "head_movement": "Head movement", "posture_stability": "Posture wobble",
    "transition_hand_path": "Hand path (OTT)", "tempo_ratio": "Tempo", "x_factor_stretch": "X-factor stretch",
    "shoulder_arc": "Shoulder arc", "tempo_putt": "Putt tempo", "stroke_ratio": "Through / back",
    "hip_sway": "Lower body", "arm_triangle": "Arm triangle",
}
PHASE_TITLE = {"address": "ADDRESS", "top_of_backswing": "TOP", "impact": "IMPACT", "finish": "FINISH",
               "ball": "BALL FLIGHT"}
TRACER, PROJ = (60, 225, 255), (120, 235, 255)     # BGR: tracked ball (yellow), projected start line (pale)


def _u(unit):
    if not unit:
        return ""
    if unit in ("degrees", "°"):
        return " deg"
    if unit in (":1",):
        return ":1"
    if unit.startswith("%"):
        return "%"
    return " " + unit


def _p(k, i, s, c=.3):
    if k is None or k[i, 2] < c:
        return None
    return (float(k[i, 0] * s), float(k[i, 1] * s))


def _mid(a, b):
    return None if a is None or b is None else ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def _ip(p):
    return (int(round(p[0])), int(round(p[1])))


def _line(img, a, b, color, t, outline=True):
    if a is None or b is None:
        return
    if outline:
        cv2.line(img, _ip(a), _ip(b), INK, t + 3, cv2.LINE_AA)
    cv2.line(img, _ip(a), _ip(b), color, t, cv2.LINE_AA)


def _dashed(img, a, b, color, t, dash=14):
    a, b = np.array(a, float), np.array(b, float)
    d = np.linalg.norm(b - a)
    if d < 1:
        return
    u = (b - a) / d
    for s0 in np.arange(0, d, dash * 2):
        p, q = a + u * s0, a + u * min(d, s0 + dash)
        cv2.line(img, _ip(p), _ip(q), INK, t + 2, cv2.LINE_AA)
        cv2.line(img, _ip(p), _ip(q), color, t, cv2.LINE_AA)


def _text(img, txt, org, scale, color=WHITE, thick=1):
    cv2.putText(img, txt, _ip(org), cv2.FONT_HERSHEY_DUPLEX, scale, INK, thick + 3, cv2.LINE_AA)
    cv2.putText(img, txt, _ip(org), cv2.FONT_HERSHEY_DUPLEX, scale, color, thick, cv2.LINE_AA)


def _icon(img, c, r, ok, color):
    cv2.circle(img, _ip(c), int(r), color, -1, cv2.LINE_AA)
    x, y = c
    if ok:
        pts = np.array([[x - r * .45, y + r * .02], [x - r * .1, y + r * .38], [x + r * .5, y - r * .35]], np.int32)
        cv2.polylines(img, [pts], False, WHITE, max(2, int(r * .28)), cv2.LINE_AA)
    else:
        d = r * .38
        cv2.line(img, _ip((x - d, y - d)), _ip((x + d, y + d)), WHITE, max(2, int(r * .28)), cv2.LINE_AA)
        cv2.line(img, _ip((x - d, y + d)), _ip((x + d, y - d)), WHITE, max(2, int(r * .28)), cv2.LINE_AA)


def _pill(img, x, y, txt, fs, color, ok=None):
    """Rounded label with an optional tick/cross icon. Returns its height."""
    scale = .55 * fs
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, scale, 1)
    pad, icon = int(8 * fs), (int(th * 1.15) if ok is not None else 0)
    w, h = tw + pad * 2 + (icon * 2 + pad // 2 if icon else 0), th + pad * 2
    ov = img.copy()
    cv2.rectangle(ov, (x, y), (x + w, y + h), INK, -1)
    cv2.addWeighted(ov, .78, img, .22, 0, img)
    cv2.rectangle(img, (x, y), (x + 4, y + h), color, -1)
    tx = x + pad + 4
    if icon:
        _icon(img, (tx + icon, y + h / 2), icon, ok, color)
        tx += icon * 2 + pad // 2
    cv2.putText(img, txt, (tx, y + pad + th), cv2.FONT_HERSHEY_DUPLEX, scale, WHITE, 1, cv2.LINE_AA)
    return h


def _pill_w(img, x, y, txt, fs, color):
    """Small legend chip; returns its width."""
    scale = .45 * fs
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, scale, 1)
    pad = int(6 * fs)
    ov = img.copy()
    cv2.rectangle(ov, (x, y), (x + tw + pad * 2 + 6, y + th + pad * 2), INK, -1)
    cv2.addWeighted(ov, .72, img, .28, 0, img)
    cv2.rectangle(img, (x, y), (x + 5, y + th + pad * 2), color, -1)
    cv2.putText(img, txt, (x + pad + 6, y + pad + th), cv2.FONT_HERSHEY_DUPLEX, scale, WHITE, 1, cv2.LINE_AA)
    return tw + pad * 2 + 6


def _status(m, value):
    lo, hi = m["pro_range"]
    ok = lo <= value <= hi
    low = m.get("priority") == "low"
    return ok, (GOOD if ok else (WARN if low else BAD))


def _fmt(m, v):
    return f"{SHORT.get(m['key'], m['label'])} {v:+.1f}{_u(m['unit'])}" if m["key"] in ("early_extension", "posture_retention", "transition_hand_path") \
        else f"{SHORT.get(m['key'], m['label'])} {v:.2f}{_u(m['unit'])}" if m["unit"] == ":1" \
        else f"{SHORT.get(m['key'], m['label'])} {v:.1f}{_u(m['unit'])}"


def annotate_golf(input_path, output_path, frames, swings, metrics_out, view):
    """
    frames:  analysed PoseFrames (frame_idx = number in the source video)
    swings:  [{"n", "start", "end", "phases": {name: list index}, "values": {key: value}}]
    metrics_out: report metrics for this video (ranges, units, priorities)
    """
    from core.pose_extractor import FRAME_STORE
    store = FRAME_STORE.get(str(input_path))
    if store and all(f.frame_idx in store for f in frames):
        cap = None
        sample = cv2.imdecode(np.frombuffer(store[frames[0].frame_idx][0], np.uint8), cv2.IMREAD_COLOR)
        sc0 = store[frames[0].frame_idx][1]
        h0, w0 = int(round(sample.shape[0] / sc0)), int(round(sample.shape[1] / sc0))
    else:
        store = None
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened() or not frames:
            return None
        ok0, first = cap.read()
        if not ok0:
            cap.release(); return None
        h0, w0 = first.shape[:2]
    s = min(1.0, 1280 / max(h0, w0))
    W, H = int(round(w0 * s / 2) * 2), int(round(h0 * s / 2) * 2)
    fs = max(.75, H / 900)

    span = (frames[-1].timestamp_ms - frames[0].timestamp_ms) / 1000 if len(frames) > 1 else 0
    eff = (len(frames) - 1) / span if span > 0 else OUT_FPS
    fps = OUT_FPS if eff > 50 else max(10.0, eff)
    hold = int(round(HOLD_S * fps))
    mby = {m["key"]: m for m in metrics_out}

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out = None
    for cc in ("avc1", "mp4v"):
        out = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*cc), fps, (W, H))
        if out.isOpened():
            break
        out = None
    if out is None:
        if cap: cap.release()
        return None

    # which swing each analysed frame belongs to
    owner = [None] * len(frames)
    for sw in swings:
        for i in range(max(0, sw["start"]), min(len(frames), sw["end"])):
            owner[i] = sw
    key_at = {}
    for sw in swings:
        for name in ("address", "top_of_backswing", "impact"):
            i = sw["phases"].get(name)
            if i is not None:
                key_at[i] = (sw, name)

    def ball_rel(sw_, i):
        b = sw_.get("ball") if sw_ else None
        if not b or not b.get("found") or b.get("t0_ms") is None:
            return None
        return (frames[i].timestamp_ms - b["t0_ms"]) / 1000

    for sw in swings:
        b = sw.get("ball")
        if not b or not b.get("found"):
            continue
        for i in range(max(0, sw["phases"].get("impact") or sw["start"]), min(len(frames), sw["end"])):
            r = ball_rel(sw, i)
            if r is not None and r >= b["tracked_s"] + 0.08:
                key_at.setdefault(i, (sw, "ball"))
                break

    def draw_ball(img, sw_, i):
        r = ball_rel(sw_, i)
        if r is None or r < 0:
            return
        b = sw_["ball"]
        pts = [(x * s, y * s) for t, x, y in b["path"] if t <= r]
        if len(pts) >= 2:
            arr = np.array(pts, np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [arr], False, INK, max(4, int(7 * fs)), cv2.LINE_AA)
            cv2.polylines(img, [arr], False, TRACER, max(2, int(4 * fs)), cv2.LINE_AA)
        if r > b["tracked_s"]:
            m = b["model"]
            ts_ = np.linspace(b["tracked_s"], b["tracked_s"] + min(3.0, (r - b["tracked_s"]) * 4 + 0.3), 30)
            q = [((m["x0"] + m["b"] * t) / (1 + m["c"] * t) * s, (m["y0"] + m["d"] * t) / (1 + m["c"] * t) * s) for t in ts_]
            for a, c in zip(q[:-1:2], q[1::2]):
                cv2.line(img, _ip(a), _ip(c), INK, max(3, int(5 * fs)), cv2.LINE_AA)
                cv2.line(img, _ip(a), _ip(c), PROJ, max(2, int(3 * fs)), cv2.LINE_AA)

    def wrists(i):
        k = frames[i].keypoints
        return _mid(_p(k, 9, s), _p(k, 10, s))

    def hipmid(i):
        k = frames[i].keypoints
        return _mid(_p(k, 11, s, .4), _p(k, 12, s, .4))

    def shmid(i):
        k = frames[i].keypoints
        return _mid(_p(k, 5, s), _p(k, 6, s))

    def torso(i):
        a, b = hipmid(i), shmid(i)
        return None if a is None or b is None else float(np.hypot(a[0] - b[0], a[1] - b[1]))

    def source():
        """(list index, image) for each analysed frame, from the stored JPEGs or the video."""
        if store is not None:
            for i, f in enumerate(frames):
                yield i, cv2.imdecode(np.frombuffer(store[f.frame_idx][0], np.uint8), cv2.IMREAD_COLOR)
            return
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        i, vi = 0, -1
        while i < len(frames) and cap.grab():
            vi += 1
            if vi < (frames[i].frame_idx or 0):
                continue
            ok, im = cap.retrieve()
            if not ok:
                break
            yield i, im
            i += 1

    times, written = [], 0
    for fi, img in source():
        if img.shape[1] != W or img.shape[0] != H:
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        k = frames[fi].keypoints
        sw = owner[fi]
        base = img.copy()

        def draw(img, callouts=None):
            # skeleton
            if k is not None:
                for a, b in BONES:
                    pa, pb = _p(k, a, s), _p(k, b, s)
                    if pa and pb:
                        cv2.line(img, _ip(pa), _ip(pb), INK, int(5 * fs), cv2.LINE_AA)
                        cv2.line(img, _ip(pa), _ip(pb), WHITE, max(1, int(2 * fs)), cv2.LINE_AA)
            if sw is None:
                return
            ph = sw["phases"]
            a_i, t_i, i_i, f_i = ph.get("address"), ph.get("top_of_backswing"), ph.get("impact"), ph.get("finish")
            # reference lines from address
            if a_i is not None and fi >= a_i:
                tor = torso(a_i) or 100 * fs
                hp = hipmid(a_i)
                if view == "down_the_line" and hp is not None:
                    # where the hips started: hips crossing this line toward the ball = early extension
                    _dashed(img, (hp[0], hp[1] - 1.1 * tor), (hp[0], hp[1] + 1.3 * tor), REF_C, max(2, int(3 * fs)))
                ka = frames[a_i].keypoints
                nz = _p(ka, 0, s)
                if nz is not None:
                    cv2.circle(img, _ip(nz), int(.15 * tor), INK, int(4 * fs), cv2.LINE_AA)
                    cv2.circle(img, _ip(nz), int(.15 * tor), REF_C, max(1, int(2 * fs)), cv2.LINE_AA)
            # hand path, address → now (until finish)
            if a_i is not None and fi >= a_i:
                end = min(fi, f_i if f_i is not None else fi)
                for j0 in range(a_i, end):
                    p, q = wrists(j0), wrists(j0 + 1)
                    if p is None or q is None:
                        continue
                    col = BACK_C if (t_i is None or j0 < t_i) else DOWN_C
                    cv2.line(img, _ip(p), _ip(q), INK, int(7 * fs), cv2.LINE_AA)
                for j0 in range(a_i, end):
                    p, q = wrists(j0), wrists(j0 + 1)
                    if p is None or q is None:
                        continue
                    col = BACK_C if (t_i is None or j0 < t_i) else DOWN_C
                    cv2.line(img, _ip(p), _ip(q), col, max(2, int(4 * fs)), cv2.LINE_AA)
            draw_ball(img, sw, fi)
            # banner
            phase = ("ADDRESS" if a_i is not None and fi <= a_i else
                     "BACKSWING" if t_i is not None and fi < t_i else
                     "DOWNSWING" if i_i is not None and fi < i_i else "FOLLOW-THROUGH")
            if callouts:
                phase = PHASE_TITLE.get(callouts, phase)
            label = f"SWING {sw['n']}  /  {phase}" if len(swings) > 1 else phase
            _pill(img, int(14 * fs), int(14 * fs), label, fs * 1.25, DOWN_C if phase in ("DOWNSWING", "IMPACT") else BACK_C)
            # legend
            ly = H - int(44 * fs)
            x0 = int(14 * fs)
            x0 += _pill_w(img, x0, ly, "Backswing", fs, BACK_C) + int(6 * fs)
            x0 += _pill_w(img, x0, ly, "Downswing", fs, DOWN_C) + int(6 * fs)
            if view == "down_the_line":
                _pill_w(img, x0, ly, "- - start hip line", fs, REF_C)
            _pill_w(img, int(14 * fs), ly - int(34 * fs), "Coloured line = path of your hands (club not tracked)", fs, REF_C)
            if (sw.get("ball") or {}).get("found"):
                _pill_w(img, int(14 * fs), ly - int(68 * fs), "Ball: solid = tracked, dashed = projected start line", fs, TRACER)

        draw(img)
        out.write(img)
        times.append(written / fps)
        written += 1

        # freeze at key positions with callouts
        if fi in key_at:
            sw_k, name = key_at[fi]
            frz = base.copy()
            sw = sw_k
            draw(frz, callouts=name)
            vals = sw_k.get("values") or {}
            y = int(70 * fs)
            tor = torso(fi) or 100 * fs
            # geometry for this moment
            if name == "address":
                hp, sh = hipmid(fi), shmid(fi)
                m = mby.get("spine_tilt_address")
                if m and hp and sh and m["key"] in vals:
                    ok, col = _status(m, vals[m["key"]])
                    _line(frz, hp, sh, col, max(3, int(5 * fs)))
                kn = mby.get("knee_flex_address")
                if kn and kn["key"] in vals and k is not None:
                    ok, col = _status(kn, vals[kn["key"]])
                    for side in ((11, 13, 15), (12, 14, 16)):
                        pa, pb, pc = (_p(k, side[0], s), _p(k, side[1], s), _p(k, side[2], s))
                        if pa and pb and pc:
                            _line(frz, pa, pb, col, max(3, int(4 * fs))); _line(frz, pb, pc, col, max(3, int(4 * fs)))
                            break
            if name == "impact":
                a_i = sw_k["phases"].get("address")
                m = mby.get("early_extension")
                if m and a_i is not None and m["key"] in vals:
                    hp0, hp1 = hipmid(a_i), hipmid(fi)
                    if hp0 and hp1:
                        ok, col = _status(m, vals[m["key"]])
                        cv2.arrowedLine(frz, _ip((hp0[0], hp1[1])), _ip(hp1), INK, int(9 * fs), cv2.LINE_AA, tipLength=.35)
                        cv2.arrowedLine(frz, _ip((hp0[0], hp1[1])), _ip(hp1), col, max(3, int(5 * fs)), cv2.LINE_AA, tipLength=.35)
                        cv2.circle(frz, _ip(hp1), int(7 * fs), col, -1, cv2.LINE_AA)
                        v_ee = vals[m["key"]]
                        _text(frz, f"hips {v_ee:+.1f}%", (hp1[0] + 12 * fs, hp1[1] + 26 * fs), .55 * fs, col)
                m = mby.get("posture_retention")
                if m and a_i is not None and m["key"] in vals:
                    ok, col = _status(m, vals[m["key"]])
                    _line(frz, hipmid(fi), shmid(fi), col, max(3, int(5 * fs)))
                    h0p, s0p = hipmid(a_i), shmid(a_i)
                    if h0p and s0p:
                        _dashed(frz, h0p, s0p, REF_C, max(1, int(2 * fs)))
                m = mby.get("head_movement")
                if m and m["key"] in vals and k is not None:
                    ok, col = _status(m, vals[m["key"]])
                    nz = _p(k, 0, s)
                    if nz:
                        cv2.circle(frz, _ip(nz), int(8 * fs), col, -1, cv2.LINE_AA)
            if name == "ball":
                b = sw_k["ball"]
                x = int(14 * fs)
                vs = b.get("vs_stock_deg")
                if vs is not None:
                    side = "right of" if vs > 0.4 else "left of" if vs < -0.4 else "on"
                    txt = f"Started {abs(vs):.1f} deg {side} your stock line" if side != "on" else "Started on your stock line"
                    y += _pill(frz, x, y, txt, fs, TRACER) + int(6 * fs)
                y += _pill(frz, x, y, f"Launch {b['launch_deg']:.0f} deg" + ("  (low - possible thin)" if b.get("low_launch") else ""),
                           fs, WARN if b.get("low_launch") else TRACER) + int(6 * fs)
                c = b.get("club") or {}
                if c.get("found"):
                    y += _pill(frz, x, y, f"Club path {abs(c['path_deg']):.1f} deg {c['path_word']}  /  attack {c['attack_deg']:+.0f} deg", fs, REF_C) + int(6 * fs)
                    y += _pill(frz, x, y, f"Face {abs(c['face_to_path']):.0f} deg {c['face_word']}: likely {c['curve']} (estimate)", fs,
                               WARN if c["curve"] in ("slice", "hook") else TRACER) + int(6 * fs)
                if b.get("start_range_deg") is not None:
                    sr = b["start_range_deg"]
                    y += _pill(frz, x, y, f"{abs(sr):.0f} deg {'right' if sr > 0 else 'left'} of straight down the range", fs, REF_C) + int(6 * fs)
            # callout list
            x = int(14 * fs)
            for key in PHASE_KEYS.get(name, []):
                m = mby.get(key)
                if not m or key not in vals:
                    continue
                v = vals[key]
                ok, col = _status(m, v)
                lo, hi = m["pro_range"]
                y += _pill(frz, x, y, f"{_fmt(m, v)}   target {lo:g} to {hi:g}", fs, col, ok) + int(6 * fs)
            for _ in range(hold):
                out.write(frz)
                written += 1
            sw = owner[fi]

    if cap: cap.release()
    out.release()
    sw_times = [{"n": sw["n"], "t0": times[max(0, sw["start"])] if sw["start"] < len(times) else 0.0,
                 "t1": times[min(len(times) - 1, sw["end"] - 1)] if times else 0.0} for sw in swings]
    return {"fps": fps, "times": times, "swings": sw_times}
