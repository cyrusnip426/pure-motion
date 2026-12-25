"""Pure Motion trailer: beat-synced cuts of real app recordings, 1920x1080, 30 fps, 35 s."""
import math, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 30
TOTAL = 35.0
UP = "/mnt/user-data/uploads/"
V1 = UP + "20261225-0444-05.3910112.mp4"
V2 = UP + "20261225-0445-37.4372162.mp4"
V3 = UP + "1f22efb0-20261225-0447-22.4640268.mp4"
TR = "/home/claude/run/sport-biomech/data/annotated/0a29f8f01f.mp4"
PLAN = "/home/claude/demo/08_plan.png"
FD = "/home/claude/trailer/fonts/"
BIG = FD + "package/files/big-shoulders-display-latin-900-normal.woff"
MONO = FD + "mm/package/files/martian-mono-latin-500-normal.woff"
BODY = FD + "sg/package/files/schibsted-grotesk-latin-700-normal.woff"
PAPER, INK, TRACER, MUTED = (239, 235, 225), (18, 22, 20), (255, 91, 31), (150, 156, 150)

_fonts = {}
def font(path, size):
    k = (path, size)
    if k not in _fonts: _fonts[k] = ImageFont.truetype(path, size)
    return _fonts[k]

# ------------------------------------------------------------------ source frames
def read_frames(path, t0, t1, n=None):
    """Frames of a source between t0 and t1 s (decoded from the start: seeking in screen
    recordings lands off-target), scaled to cover 1920x1080. With n, only n evenly spread frames."""
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    i0, i1 = int(round(t0 * fps)), int(round(t1 * fps))
    want = list(range(i0, i1 + 1)) if n is None else [int(round(i0 + k * (i1 - i0) / max(1, n - 1))) for k in range(n)]
    wset = set(want); out = {}; i = 0
    while i <= i1:
        if not cap.grab(): break
        if i in wset:
            ok, f = cap.retrieve()
            if ok: out[i] = cover(f)
        i += 1
    cap.release()
    return [out[k] for k in want if k in out]

def cover(f):
    h, w = f.shape[:2]; s = max(W / w, H / h)
    f = cv2.resize(f, (int(w * s + .5), int(h * s + .5)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    y, x = (f.shape[0] - H) // 2, (f.shape[1] - W) // 2
    return cv2.cvtColor(f[y:y + H, x:x + W], cv2.COLOR_BGR2RGB)

def sample(frames, u):
    """frame at fraction u (0..1) of a clip"""
    return frames[min(len(frames) - 1, max(0, int(u * (len(frames) - 1) + .5)))]

# ------------------------------------------------------------------ effects
def ease_out(x): x = min(1, max(0, x)); return 1 - (1 - x) ** 3
def zoom(img, z, cx=.5, cy=.5, dx=0, dy=0):
    if abs(z - 1) < 1e-3 and not dx and not dy: return img
    M = cv2.getRotationMatrix2D((W * cx, H * cy), 0, z); M[0, 2] += dx; M[1, 2] += dy
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def punch(t, amount=.14, speed=10): return 1 + amount * math.exp(-t * speed)
def shake(t, amp=14, decay=9):
    a = amp * math.exp(-t * decay); return a * math.sin(t * 90), a * math.cos(t * 77)

def flash(img, a, color=(255, 255, 255)):
    if a <= 0.01: return img
    return cv2.addWeighted(img, 1 - a, np.full_like(img, color), a, 0)

def darken(img, a=.55, blur=0):
    if blur: img = cv2.GaussianBlur(img, (0, 0), blur)
    return cv2.addWeighted(img, 1 - a, np.full_like(img, INK), a, 0)

def whip(img, k, direction=1):
    """k in 0..1: how strong the whip is (motion blur + slide)."""
    if k <= 0: return img
    ks = int(3 + 160 * k) | 1
    b = cv2.blur(img, (ks, 1))
    return zoom(b, 1 + .05 * k, dx=-direction * 260 * k)

GRID = None
def ink_bg():
    global GRID
    if GRID is None:
        g = np.full((H, W, 3), INK, np.uint8)
        for x in range(0, W, 60): g[:, x] = (28, 33, 30)
        for y in range(0, H, 60): g[y, :] = (28, 33, 30)
        GRID = g
    return GRID.copy()

# ------------------------------------------------------------------ text sprites
_spr = {}
def sprite(text, path, size, color, track=0):
    k = (text, path, size, color, track)
    if k in _spr: return _spr[k]
    f = font(path, size)
    if track:
        widths = [f.getlength(c) + track for c in text]; tw = int(sum(widths)) + 20
    else:
        tw = int(f.getlength(text)) + 20
    bb = f.getbbox("ÅgH" + text)
    th = bb[3] - bb[1] + 20
    im = Image.new("RGBA", (tw, th), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    if track:
        x = 10
        for c, w_ in zip(text, widths): d.text((x, 10 - bb[1]), c, font=f, fill=color + (255,)); x += w_
    else:
        d.text((10, 10 - bb[1]), text, font=f, fill=color + (255,))
    arr = np.array(im); _spr[k] = arr
    return arr

def paste(img, spr, x, y, scale=1.0, alpha=1.0, anchor="lt"):
    """Composite an RGBA sprite onto img at (x, y); anchor lt / c / lb / rb."""
    if alpha <= 0.01: return img
    s = spr
    if abs(scale - 1) > 1e-3:
        s = cv2.resize(spr, (max(1, int(spr.shape[1] * scale)), max(1, int(spr.shape[0] * scale))), interpolation=cv2.INTER_LINEAR)
    h, w = s.shape[:2]
    if anchor == "c": x, y = x - w // 2, y - h // 2
    elif anchor == "lb": y = y - h
    elif anchor == "rb": x, y = x - w, y - h
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0: return img
    part = s[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32)
    a = part[..., 3:4] / 255 * alpha
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * (1 - a) + part[..., :3] * a).astype(np.uint8)
    return img

def pop(t, dur=.14):
    """(scale, alpha) for a word that slams in at t=0"""
    if t < 0: return 1, 0
    u = ease_out(t / dur); return 1.35 - .35 * u, min(1, t / (dur * .6))

def label(img, text, x=70, y=H - 70, color=TRACER, size=30, alpha=1.0, anchor="lb", box=True):
    spr = sprite(text, MONO, size, color, track=2)
    if box and alpha > 0.01:
        h, w = spr.shape[:2]
        bx = {"lb": x, "lt": x, "c": x - w // 2, "rb": x - w}[anchor]
        by = {"lb": y - h, "lt": y, "c": y - h // 2, "rb": y - h}[anchor]
        ov = img.copy(); cv2.rectangle(ov, (bx - 12, by - 2), (bx + w + 8, by + h + 2), INK, -1)
        img[:] = cv2.addWeighted(ov, .82 * alpha, img, 1 - .82 * alpha, 0)
    return paste(img, spr, x, y, alpha=alpha, anchor=anchor)

def tag_box(img, word, t, x=70, y=H - 90, right=False):
    """Big word in a tracer box, slams in."""
    sc, a = pop(t)
    spr = sprite(word, BIG, 120, PAPER)
    h, w = spr.shape[:2]
    bw, bh = int((w + 40) * sc), int((h - 10) * sc)
    if right: x, y = W - 70 - bw, 90 + bh
    if a > 0:
        ov = img.copy(); cv2.rectangle(ov, (x, y - bh), (x + bw, y), TRACER, -1)
        img = cv2.addWeighted(ov, a, img, 1 - a, 0)
        paste(img, spr, x + bw // 2, y - bh // 2 + 4, sc, a, "c")
    return img

# ------------------------------------------------------------------ timeline
segments = []          # (t0, t1, render(t_local, dur) -> frame)
def seg(t0, t1):
    def deco(fn): segments.append((t0, t1, fn)); return fn
    return deco

# A 0-3: cold open
@seg(0.0, 3.0)
def A(t, d):
    img = ink_bg()
    words = [(0.5, "ONE PHONE.", PAPER, 260), (1.5, "ONE SWING.", PAPER, 260), (2.25, "ZERO GUESSWORK.", TRACER, 200)]
    cur = [w for w in words if t >= w[0]]
    if cur:
        t0, text, col, size = cur[-1]
        sc, a = pop(t - t0)
        dx, dy = shake(t - t0, 10, 12)
        paste(img, sprite(text, BIG, size, col), W // 2 + int(dx), H // 2 + int(dy), sc, a, "c")
        img = flash(img, .35 * math.exp(-(t - t0) * 14))
    if t < 0.5:
        label(img, "PURE MOTION  /  A GOLF SWING ANALYSER", W // 2, H // 2 + 20, MUTED, 26, min(1, t / .3), "c")
    return img

# B 3-5: hero
hero = None
@seg(3.0, 5.0)
def B(t, d):
    global hero
    if hero is None: hero = read_frames(V1, 0.3, 2.4, 60)
    img = zoom(sample(hero, t / d), punch(t, .18) * (1 + .05 * t / d), .3, .45)
    img = flash(img, .9 * math.exp(-t * 9))
    label(img, "FILM ONE SWING ON YOUR PHONE", alpha=min(1, max(0, (t - .3) / .2)))
    return img

# C 5-8: the flow, one shot per beat
flow = [(2.25, "SPORT", .3, .35), (5.75, "CLUB", .3, .6, True), (8.4, "GOAL", .3, .5),
        (10.9, "FILM", .4, .5), (18.6, "DROP", .35, .45), (19.4, "ANALYZE", .85, .82)]
flow_frames = None
@seg(5.0, 8.0)
def C(t, d):
    global flow_frames
    if flow_frames is None: flow_frames = [read_frames(V1, s, s + .55, 15) for s, *_ in flow]
    i = min(len(flow) - 1, int(t / .5)); tl = t - i * .5
    _, word, cx, cy, *rest = flow[i]
    img = zoom(sample(flow_frames[i], tl / .5), punch(tl, .22, 12) * 1.12, cx, cy)
    return tag_box(img, word, tl - .04, right=bool(rest and rest[0]))

# D 8-10: processing
proc = None
@seg(8.0, 10.0)
def D(t, d):
    global proc
    if proc is None: proc = (read_frames(V1, 29.5, 33.0, 30), read_frames(V2, 0.3, 7.6, 30))
    img = sample(proc[0], t / 1.0) if t < 1.0 else sample(proc[1], (t - 1) / 1.0)
    img = zoom(img, 1.25 + .25 * ease_out((t - 1.2) / .8) if t > 1.2 else 1.25, .45, .3)
    label(img, "TRACKING 17 BODY POINTS, FRAME BY FRAME", alpha=min(1, t / .2))
    label(img, "YOLOv8 · ON THE GPU", y=H - 120, color=PAPER, size=24, alpha=min(1, max(0, (t - .5) / .2)))
    return img

# E 10-13: score reveal
score = None
@seg(10.0, 13.0)
def E(t, d):
    global score
    if score is None: score = read_frames(V2, 8.3, 12.2, 80)
    img = sample(score, min(1, t / 2.6))
    z = 1.55 - .4 * ease_out(t / 2.2)
    dx, dy = shake(t, 22, 7)
    img = zoom(img, z, .36, .32, dx, dy)
    img = flash(img, math.exp(-t * 7))
    label(img, "SCORED AGAINST 1,046 TOUR-PRO SWINGS", alpha=min(1, max(0, (t - .6) / .25)))
    return img

# F 13-19: coaching video
face_on, trace = None, None
@seg(13.0, 15.0)
def F1(t, d):
    global face_on
    if face_on is None: face_on = read_frames(V2, 30.5, 37.5, 60)
    img = zoom(sample(face_on, t / d), 1.55 * punch(t, .1), .5, .45)
    img = tag_box(img, "FACE-ON", t - .05)
    return img

@seg(15.0, 19.0)
def F2(t, d):
    global trace
    if trace is None:
        cap = cv2.VideoCapture(TR); trace = []; i = 0
        while True:
            ok, f = cap.read()
            if not ok: break
            if 4598 <= i <= 4762: trace.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            if i > 4762: break
            i += 1
    img = ink_bg()
    v = sample(trace, t / d)
    s = (H - 80) / v.shape[0]
    v = cv2.resize(v, (int(v.shape[1] * s), H - 80), interpolation=cv2.INTER_CUBIC)
    x0 = 260
    z = punch(t, .08)
    img[40:40 + v.shape[0], x0:x0 + v.shape[1]] = v
    cv2.rectangle(img, (x0 - 3, 37), (x0 + v.shape[1] + 2, 40 + v.shape[0] + 2), TRACER, 3)
    tx = x0 + v.shape[1] + 120
    label(img, "DOWN THE LINE · 240 FPS", tx, 230, TRACER, 30, min(1, t / .2), "lt")
    lines = [(0.5, "HAND PATH"), (1.5, "BALL TRACER"), (2.5, "START LINE"), (3.0, "+ LAUNCH")]
    y = 300
    for t0, text in lines:
        sc, a = pop(t - t0)
        paste(img, sprite(text, BIG, 150, PAPER), tx, y, sc, a, "lt")
        y += 150
    return img

# G 19-24: why it curves
why = None
@seg(19.0, 24.0)
def G(t, d):
    global why
    if why is None: why = read_frames(V2, 66.2, 66.9, 1)[0]
    if t < 3.5:
        img = darken(zoom(why, 1.15 + .05 * t / 3.5, .45, .6), .84, 8)
        label(img, "WHY IT CURVES", W // 2, 210, TRACER, 34, min(1, t / .2), "c")
        lines = [(0.5, "PATH 2° IN-TO-OUT", PAPER, 170), (1.5, "FACE 13° OPEN", PAPER, 170)]
        y = 330
        for t0, text, col, size in lines:
            sc, a = pop(t - t0)
            paste(img, sprite(text, BIG, size, col), W // 2, y + 80, sc, a, "c"); y += 190
        if t >= 2.5:
            img = darken(img, .0)
            sc, a = pop(t - 2.5, .1)
            dx, dy = shake(t - 2.5, 26, 8)
            paste(img, sprite("= SLICE.", BIG, 300, TRACER), W // 2 + int(dx), 870 + int(dy), sc, a, "c")
            img = flash(img, .55 * math.exp(-(t - 2.5) * 10), TRACER)
        return img
    tl = t - 3.5
    img = zoom(why, 1.9 - .25 * ease_out(tl / 1.5), .3, .62)
    img = flash(img, .5 * math.exp(-tl * 12))
    img = tag_box(img, "FIX THE FACE", tl - .05)
    return img

# H 24-28: one fix + drills
plan_img, drill = None, None
@seg(24.0, 26.0)
def H1(t, d):
    global plan_img
    if plan_img is None:
        p = cv2.imread(PLAN)
        p = p[0:int(p.shape[0] * .75), 0:int(p.shape[1] * .52)]
        plan_img = cover(p)
    img = zoom(plan_img, punch(t, .12) * (1.0 + .04 * t / d), .4, .45)
    img = tag_box(img, "ONE FIX. TWO WEEKS.", t - .05)
    return img

@seg(26.0, 28.0)
def H2(t, d):
    global drill
    if drill is None: drill = read_frames(V3, 10.2, 14.4, 60)
    img = zoom(sample(drill, t / d), 2.1 * punch(t, .08), .25, .5)
    img = tag_box(img, "16 DRILLS IN 3D", t - .05)
    return img

# I 28-30: every metric
ledger = None
@seg(28.0, 30.0)
def I(t, d):
    global ledger
    if ledger is None: ledger = read_frames(V2, 68.2, 72.4, 60)
    img = zoom(sample(ledger, t / d), 1.3 * punch(t, .1), .5, .4)
    img = tag_box(img, "EVERY SWING. EVERY METRIC.", t - .05)
    return img

# J 30-35: end card
@seg(30.0, 35.0)
def J(t, d):
    img = ink_bg()
    sc, a = pop(t, .18)
    dx, dy = shake(t, 18, 7)
    p1 = sprite("PURE", BIG, 300, PAPER); p2 = sprite("MOTION", BIG, 300, TRACER)
    gap = 50
    total = p1.shape[1] + p2.shape[1] + gap
    x = W // 2 - int(total * sc) // 2 + int(dx)
    paste(img, p1, x, 300 + int(dy), sc, a, "lt")
    paste(img, p2, x + int((p1.shape[1] + gap) * sc), 300 + int(dy), sc, a, "lt")
    label(img, "MEASURE THE SWING. NOT THE GUESS.", W // 2, 700, PAPER, 34, min(1, max(0, (t - .6) / .3)), "c")
    label(img, "github.com/cyrusnip426/pure-motion", W // 2, 790, TRACER, 34, min(1, max(0, (t - 1.1) / .3)), "c")
    label(img, "PYTHON · OPENCV · YOLOv8 · FASTAPI · 3D GEOMETRY", W // 2, 870, MUTED, 22, min(1, max(0, (t - 1.5) / .3)), "c")
    img = flash(img, math.exp(-t * 8))
    if t > d - .9: img = (img * max(0, (d - t) / .9)).astype(np.uint8)
    return img

WHIPS = [5.0, 13.0, 19.0, 24.0, 28.0]
CACHES = ["hero", "flow_frames", "proc", "score", "face_on", "trace", "why", "plan_img", "drill", "ledger"]
_last_seg = [None]
def free_on_change(fn):
    if _last_seg[0] is not fn:
        keep = {"B": "hero", "C": "flow_frames", "D": "proc", "E": "score", "F1": "face_on", "F2": "trace",
                "G": "why", "H1": "plan_img", "H2": "drill", "I": "ledger"}.get(fn.__name__)
        for c in CACHES:
            if c != keep: globals()[c] = None
        _last_seg[0] = fn

# ------------------------------------------------------------------ render
import os, sys
if os.environ.get("PREVIEW"):
    times = [float(x) for x in os.environ["PREVIEW"].split(",")]
    tiles = []
    for T in times:
        t0, t1, fn = next(s for s in segments if s[0] <= T < s[1])
        free_on_change(fn)
        im = cv2.resize(fn(T - t0, t1 - t0), (640, 360)); cv2.putText(im, f"{T:.2f}", (8, 30), 0, .9, (255, 0, 0), 2)
        tiles.append(cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite("/tmp/preview.jpg", np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
    sys.exit()
proc_ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-i", "/home/claude/trailer/build/music.wav",
                            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", "-b:a", "192k", "-af", "volume=0.7", "-shortest", "-movflags", "+faststart",
                            "/home/claude/trailer/build/pure_motion_trailer.mp4"], stdin=subprocess.PIPE)
n = int(TOTAL * FPS)
for k in range(n):
    T = k / FPS
    t0, t1, fn = next(s for s in segments if s[0] <= T < s[1] or (s is segments[-1]))
    free_on_change(fn)
    img = fn(T - t0, t1 - t0)
    for wt in WHIPS:
        if wt - .15 <= T < wt: img = whip(img, (T - (wt - .15)) / .15, 1)
        elif wt <= T < wt + .12: img = whip(img, 1 - (T - wt) / .12, -1)
    proc_ff.stdin.write(np.ascontiguousarray(img, dtype=np.uint8).tobytes())
    if k % 150 == 0: print("frame", k, "/", n, flush=True)
proc_ff.stdin.close(); proc_ff.wait()
print("done")
