"""Pure Motion walkthrough demo from the user's screen recordings: calm pacing, numbered captions,
crossfades between steps. 1920x1080, 30 fps, no audio."""
import subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 30
UP = "/mnt/user-data/uploads/"
V1 = UP + "20261225-0444-05.3910112.mp4"
V2 = UP + "20261225-0445-37.4372162.mp4"
V3 = UP + "1f22efb0-20261225-0447-22.4640268.mp4"
PLAN = "/home/claude/demo/08_plan.png"
FD = "/home/claude/trailer/fonts/"
BIG = FD + "package/files/big-shoulders-display-latin-900-normal.woff"
MONO = FD + "mm/package/files/martian-mono-latin-500-normal.woff"
BODY_B = FD + "sg/package/files/schibsted-grotesk-latin-700-normal.woff"
BODY_M = FD + "sg/package/files/schibsted-grotesk-latin-500-normal.woff"
PAPER, INK, TRACER, MUTED = (239, 235, 225), (18, 22, 20), (255, 91, 31), (150, 156, 150)
XF = int(0.6 * FPS)          # crossfade length
_f = {}
def font(p, s):
    if (p, s) not in _f: _f[(p, s)] = ImageFont.truetype(p, s)
    return _f[(p, s)]

def cover(f):
    h, w = f.shape[:2]; s = max(W / w, H / h)
    f = cv2.resize(f, (int(w * s + .5), int(h * s + .5)), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    y, x = (f.shape[0] - H) // 2, (f.shape[1] - W) // 2
    return cv2.cvtColor(f[y:y + H, x:x + W], cv2.COLOR_BGR2RGB)

def read(path, t0, t1, n):
    """Yield n frames evenly spread from t0 to t1 s, decoded from the start (exact timing)."""
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    i0, i1 = int(round(t0 * fps)), int(round(t1 * fps))
    want = [int(round(i0 + k * (i1 - i0) / max(1, n - 1))) for k in range(n)]
    i, k, last = 0, 0, None
    while k < n:
        if i > i1 or not cap.grab():
            break
        while k < n and want[k] == i:
            ok, f = cap.retrieve()
            if ok: last = cover(f)
            yield last; k += 1
        i += 1
    cap.release()
    while k < n and last is not None:
        yield last; k += 1

def zoom(img, z, cx=.5, cy=.5):
    if abs(z - 1) < 1e-3: return img
    M = cv2.getRotationMatrix2D((W * cx, H * cy), 0, z)
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def wrap(text, fnt, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if fnt.getlength(t) <= width: cur = t
        else: lines.append(cur); cur = w
    return lines + [cur]

def caption(img, step, title, text, alpha, badge=None):
    if alpha <= 0.01: return img
    im = Image.fromarray(img).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    ft, fb, fm = font(BODY_B, 44), font(BODY_M, 30), font(MONO, 26)
    lines = wrap(text, fb, W - 420)
    bh = 66 + 44 + 14 + 40 * len(lines)
    y0 = H - bh - 40
    a = int(235 * alpha)
    d.rounded_rectangle([60, y0, W - 60, H - 40], radius=14, fill=INK + (a,))
    d.rectangle([60, y0 + 14, 68, H - 54], fill=TRACER + (int(255 * alpha),))
    x = 110
    d.text((x, y0 + 30), step, font=fm, fill=TRACER + (int(255 * alpha),))
    d.text((x + 80, y0 + 20), title, font=ft, fill=PAPER + (int(255 * alpha),))
    y = y0 + 20 + 44 + 18
    for ln in lines:
        d.text((x + 80, y), ln, font=fb, fill=(205, 207, 200, int(255 * alpha))); y += 40
    if badge:
        bw = fm.getlength(badge) + 40
        d.rounded_rectangle([W - 100 - bw, y0 + 26, W - 100, y0 + 72], radius=8, fill=TRACER + (int(255 * alpha),))
        d.text((W - 80 - bw, y0 + 34), badge, font=fm, fill=PAPER + (int(255 * alpha),))
    return np.array(Image.alpha_composite(im, ov).convert("RGB"))

def card(lines, sub=None):
    im = Image.new("RGB", (W, H), PAPER); d = ImageDraw.Draw(im)
    for i in range(0, W, 60): d.line([(i, 0), (i, H)], fill=(228, 223, 211))
    for j in range(0, H, 60): d.line([(0, j), (W, j)], fill=(228, 223, 211))
    d.rectangle([140, 300, 230, 310], fill=TRACER)
    y = 350
    for text, fnt, col in lines:
        d.text((140, y), text, font=fnt, fill=col); y += int(fnt.size * 1.15) + 10
    return np.array(im)

# ------------------------------------------------------------------ the steps
# (source, t0, t1, seconds on screen, step, title, explanation, zoom (z0, z1, cx, cy), badge)
STEPS = [
    ("card", None, None, 3.5, None, None, None, None, None),
    (V1, 0.0, 4.4, 4.4, "01", "Choose a sport",
     "Golf is the focus; baseball and softball use the same engine as early prototypes.", None, None),
    (V1, 4.4, 7.0, 3.0, "02", "Pick the club",
     "Targets change with the club: a driver isn't judged like a wedge, and putting gets its own analysis.", None, None),
    (V1, 7.0, 10.0, 3.5, "03", "Choose what you're training for",
     "More distance, more consistency, fixing ball flight, or a full analysis. The score and fixes follow this goal.", None, None),
    ("upload", None, None, 5.5, "04", "Add your videos",
     "Drop a face-on clip, a down-the-line clip, or both. Filming tips and the slow-motion setting sit on the right.", None, None),
    ("proc", None, None, 5.0, "05", "Analysis",
     "It finds every swing, tracks 17 body points frame by frame on the GPU, then measures and scores each swing.", None, "sped up"),
    (V2, 8.3, 16.0, 7.5, "06", "Your score and the one thing to fix",
     "A score out of 100 against 1,046 tour-pro swings, the priority fix for your goal, and what you're already doing well.", (1.0, 1.04, .5, .35), None),
    (V2, 16.0, 18.4, 3.5, "07", "Consistency",
     "How much each measurement changes from swing to swing, compared with how much tour pros vary.", (1.0, 1.04, .3, .4), None),
    (V2, 22.0, 38.4, 11.0, "08", "Coaching video: face-on",
     "Your swing slowed down with the skeleton and hand path. It pauses at address, top and impact with ticks and crosses against the targets.", None, "1.5× speed"),
    (V2, 40.0, 64.0, 12.0, "09", "Coaching video: down the line",
     "Posture, the start-hip line for early extension, and the ball tracer. Swing tabs below the video replay any single swing.", None, "2× speed"),
    (V2, 64.0, 66.0, 5.0, "10", "Ball flight",
     "For each shot: where the ball started (against straight down the range and your usual shot) and how high it launched.", (1.0, 1.06, .35, .45), None),
    (V2, 66.2, 67.6, 5.5, "11", "Why it curves (experimental)",
     "Club path and the face angle at impact explain the curve: here the face is 13° open to the path, which makes a slice.", (1.12, 1.22, .32, .5), None),
    (V2, 67.8, 74.0, 6.5, "12", "Every measurement",
     "Each metric with its value, where it sits among tour pros, and a score. Tap any row for why it matters and how to fix it.", None, None),
    (V3, 1.5, 24.5, 11.5, "13", "Drill library",
     "16 drills with 3D demonstrations, grouped by fault (setup, hips, path, clubface, tempo, putting) and linked from your report.", None, "2× speed"),
    ("plan", None, None, 5.5, "14", "Progress and practice plan",
     "Your history per club, and a two-week plan with one focus picked from your own data, checked again every time you film.", (1.0, 1.05, .4, .45), None),
    ("end", None, None, 4.5, None, None, None, None, None),
]

def frames_for(step):
    src, t0, t1, secs, num, title, text, zm, badge = step
    n = int(secs * FPS)
    if src == "card":
        img = card([("PURE MOTION", font(BIG, 170), INK),
                    ("Golf swing analysis from one phone video", font(BODY_B, 54), INK),
                    ("A walkthrough of the app", font(BODY_M, 40), TRACER)])
        yield from [img] * n; return
    if src == "end":
        img = card([("PURE MOTION", font(BIG, 170), INK),
                    ("github.com/cyrusnip426/pure-motion", font(BODY_B, 54), TRACER),
                    ("Python · OpenCV · YOLOv8 pose · FastAPI · three.js", font(BODY_M, 36), (107, 115, 110)),
                    ("Personal project by Cyrus", font(BODY_M, 36), (107, 115, 110))])
        yield from [img] * n; return
    if src == "proc":
        import itertools
        base = itertools.chain(read(V1, 20.0, 38.4, n // 2), read(V2, 0.0, 8.2, n - n // 2))
    elif src == "upload":           # skip the Windows file-picker window (12.0-16.4 s)
        import itertools
        base = itertools.chain(read(V1, 10.0, 11.5, int(n * .4)), read(V1, 16.9, 19.9, n - int(n * .4)))
    elif src == "plan":
        p = cv2.imread(PLAN); p = p[0:int(p.shape[0] * .75), 0:int(p.shape[1] * .52)]
        base = [cover(p)] * n
    else:
        base = read(src, t0, t1, n)
    for k, f in enumerate(base):
        u = k / max(1, n - 1)
        if zm:
            z0, z1, cx, cy = zm
            f = zoom(f, z0 + (z1 - z0) * u, cx, cy)
        a = min(1, max(0, (k - 8) / 9)) * min(1, max(0, (n - k - 4) / 9))
        yield caption(f, num, title, text, a, badge)

ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                       "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-pix_fmt", "yuv420p",
                       "-movflags", "+faststart", "/home/claude/trailer/build/pure_motion_demo.mp4"], stdin=subprocess.PIPE)
from collections import deque
prev_tail, total = None, 0
for si, st in enumerate(STEPS):
    n = int(st[3] * FPS)
    last = si == len(STEPS) - 1
    hold = deque()
    for k, f in enumerate(frames_for(st)):
        if prev_tail and k < len(prev_tail):
            a = (k + 1) / (len(prev_tail) + 1)
            f = cv2.addWeighted(prev_tail[k], 1 - a, f, a, 0)
        if last and k >= n - 20:
            f = (f * ((n - k) / 20)).astype(np.uint8)
        hold.append(f)
        if not last and len(hold) <= XF:
            continue                          # keep the last XF frames back for the crossfade
        out = hold.popleft() if not last else hold.pop()
        ff.stdin.write(np.ascontiguousarray(out).tobytes()); total += 1
    prev_tail = list(hold) if not last else None
    print("step", si, "done", round(total / FPS, 1), "s", flush=True)
ff.stdin.close(); ff.wait()
print("total", total / FPS)
