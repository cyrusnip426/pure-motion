"""
Calibration: run many swings through the pipeline and see what the numbers look like.

Two modes.

1) Your own clips, described in a CSV:

   python scripts/calibrate.py clips --labels data/calib/labels.csv --out data/calib/report

   labels.csv columns (header row required; only `file` is mandatory):
     file          path to the video (relative to the CSV is fine)
     group         e.g. pro / low_hcp / high_hcp / beginner   (default: all)
     club          driver | fairway | iron | wedge | putter      (default: driver)
     view          face_on | down_the_line | auto               (default: auto)
     capture_fps   real capture rate for slow-mo clips (blank = auto-detect)
     handicap      number, optional — used for the skill correlation
     ball_speed    mph, optional — used for the speed correlation

2) GolfDB (McNally et al. 2019, github.com/wmcnally/golfdb — research use only):

   python scripts/calibrate.py golfdb --pkl golfdb/data/golfDB.pkl \
       --videos golfdb/data/videos_160 --out data/calib/golfdb [--limit 200]

   Uses GolfDB's labels for club, camera view and slow-motion, and its hand-labelled
   events to measure how many frames our address / top / impact / finish are off.
   videos_160 clips are cropped to the swing, so their events are shifted to start at 0.

Outputs (in --out):
   swings.csv        one row per swing: labels, slow-mo factor, phase frames, every metric value
   summary.csv       per club × view × group × metric: n, mean, SD, median, 10th/90th percentile
   report.md         readable summary: suggested ranges vs current targets, which metrics
                     separate skill groups, phase-timing error (GolfDB)
Pose results are cached in <out>/poses/ so re-runs only re-measure.
"""

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.pipeline import run_pipeline  # noqa: E402

GOLFDB_VIEWS = {"down-the-line": "down_the_line", "face-on": "face_on"}
GOLFDB_CLUBS = {"driver": "driver", "fairway": "fairway", "hybrid": "fairway",
                "iron": "iron", "wedge": "wedge", "putter": "putter"}
# GolfDB events: [start, address, toe-up, mid-backswing, top, mid-downswing, impact,
#                 mid-follow-through, finish, end]
GOLFDB_EVENT = {"address": 1, "top_of_backswing": 4, "impact": 6, "finish": 8}


# ── Inputs ──────────────────────────────────────────────────────────────────
def rows_from_csv(path):
    base = Path(path).parent
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            f = Path(r["file"])
            yield {
                "file": str(f if f.is_absolute() else base / f),
                "group": (r.get("group") or "all").strip(),
                "club": (r.get("club") or "driver").strip(),
                "view": (r.get("view") or "auto").strip(),
                "capture_fps": _num(r.get("capture_fps")),
                "handicap": _num(r.get("handicap")),
                "ball_speed": _num(r.get("ball_speed")),
                "truth": None, "slow_label": None,
            }


def rows_from_golfdb(pkl, videos, limit=None):
    import pandas as pd
    df = pd.read_pickle(pkl)
    n = 0
    for _, r in df.iterrows():
        view = GOLFDB_VIEWS.get(str(r["view"]))
        club = GOLFDB_CLUBS.get(str(r["club"]).lower())
        if view is None or club is None:
            continue                        # "other" camera angles, unknown clubs
        path = Path(videos) / f"{int(r['id'])}.mp4"
        if not path.exists():
            continue
        ev = np.asarray(r["events"], dtype=int)
        ev = ev - ev[0]                     # videos_160 clips start at the first event
        yield {
            "file": str(path), "group": "pro", "club": club, "view": view,
            "capture_fps": None, "handicap": None, "ball_speed": None,
            "truth": {k: int(ev[i]) for k, i in GOLFDB_EVENT.items()},
            "slow_label": int(r["slow"]),
            "player": str(r.get("player", "")),
        }
        n += 1
        if limit and n >= limit:
            break


def _num(v):
    try:
        return float(v) if v not in (None, "") else None
    except ValueError:
        return None


# ── Run ─────────────────────────────────────────────────────────────────────
def measure(rows, out):
    out.mkdir(parents=True, exist_ok=True)
    swings, keys = [], set()
    rows = list(rows)
    for i, r in enumerate(rows, 1):
        name = Path(r["file"]).name
        print(f"[{i}/{len(rows)}] {name} ({r['club']}, {r['view']}, {r['group']})", flush=True)
        rec = {k: r[k] for k in ("file", "group", "club", "view", "capture_fps", "handicap", "ball_speed")}
        rec["slow_label"] = r.get("slow_label")
        try:
            run = run_pipeline(r["file"], "golf", r["club"], "full",
                               None if r["view"] == "auto" else r["view"],
                               r["capture_fps"], cache_dir=out / "poses")
        except Exception as exc:          # noqa: BLE001 — one bad clip shouldn't stop the batch
            rec["status"] = f"error: {exc}"
            swings.append(rec)
            continue
        t = run["time"]
        rec.update(status="ok" if run["ok"] else "rejected: " + " ".join(run.get("reasons", [])),
                   time_factor=round(t["factor"], 2), time_inferred=t["inferred"],
                   capture_fps=t["capture_fps"])
        if run["ok"]:
            res = run["result"]
            ex = getattr(res, "extras", {}) or {}
            rec["view_used"] = ex.get("view")
            ph = {p.name: p.frame_idx for p in res.phases}
            for k, fi in ph.items():
                rec[f"phase_{k}"] = fi
            if r.get("truth"):
                rec["true_downswing_frames"] = r["truth"]["impact"] - r["truth"]["top_of_backswing"]
                for k, true_i in r["truth"].items():
                    if k in ph:
                        rec[f"err_{k}"] = ph[k] - true_i
            for m in res.metrics:
                rec[f"m_{m.key}"] = m.value
                keys.add(m.key)
                rec[f"range_{m.key}"] = f"{m.pro_range[0]}–{m.pro_range[1]}"
        swings.append(rec)
    return swings, sorted(keys)


# ── Summaries ───────────────────────────────────────────────────────────────
def summarise(swings, keys):
    cells = defaultdict(list)
    for s in swings:
        if s.get("status") != "ok":
            continue
        for k in keys:
            v = s.get(f"m_{k}")
            if v is not None:
                cells[(s["club"], s.get("view_used") or s["view"], s["group"], k)].append(float(v))
    out = []
    for (club, view, group, k), vals in sorted(cells.items()):
        a = np.array(vals)
        out.append({"club": club, "view": view, "group": group, "metric": k, "n": len(a),
                    "mean": round(a.mean(), 2), "sd": round(a.std(ddof=1), 2) if len(a) > 1 else None,
                    "median": round(float(np.median(a)), 2),
                    "p10": round(float(np.percentile(a, 10)), 2), "p90": round(float(np.percentile(a, 90)), 2)})
    return out


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 5:
        return None
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    r = np.corrcoef(rx, ry)[0, 1]
    return None if math.isnan(r) else round(float(r), 2)


def auc(a, b):
    """Probability a random value from a is higher than one from b (0.5 = no separation)."""
    if len(a) < 3 or len(b) < 3:
        return None
    wins = sum((x > y) + 0.5 * (x == y) for x in a for y in b)
    return round(wins / (len(a) * len(b)), 2)


def write_csv(path, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def report(swings, keys, summary, out, title):
    ok = [s for s in swings if s.get("status") == "ok"]
    L = [f"# {title}", "",
         f"{len(swings)} clips · {len(ok)} measured · "
         f"{sum(1 for s in swings if str(s.get('status', '')).startswith('rejected'))} rejected by the quality check · "
         f"{sum(1 for s in swings if str(s.get('status', '')).startswith('error'))} errors", ""]

    # Slow motion
    sl = [s for s in ok if s.get("slow_label") is not None]
    if sl:
        hit = sum((s["slow_label"] == 1) == (s.get("time_factor", 1) > 1.05) for s in sl)
        L += ["## Slow-motion detection vs GolfDB's label", "",
              f"Agreed on {hit}/{len(sl)} clips ({hit / len(sl):.0%}). Factors picked: "
              + ", ".join(f"{f}×: {sum(1 for s in sl if s.get('time_factor') == f)}"
                          for f in sorted({s.get('time_factor') for s in sl})), ""]
        ds = [s for s in sl if s.get("true_downswing_frames")]
        if ds:   # GolfDB's slow flag is occasionally wrong; a labelled downswing of 15+ frames at 30 fps is slow-mo
            hit2 = sum((s["true_downswing_frames"] >= 15) == (s.get("time_factor", 1) > 1.05) for s in ds)
            fp = sum(s["true_downswing_frames"] < 15 and s.get("time_factor", 1) > 1.05 for s in ds)
            L += [f"Against the labelled downswing length instead (15+ frames = slow-mo): {hit2}/{len(ds)} "
                  f"({hit2 / len(ds):.0%}); real-time clips wrongly treated as slow-mo: {fp}.", ""]

    # Phase timing
    errs = {k: [s[f"err_{k}"] for s in ok if f"err_{k}" in s] for k in GOLFDB_EVENT}
    if any(errs.values()):
        L += ["## Phase timing vs hand labels (frames in the file)", "",
              "| Phase | n | median abs error | within 2 frames | within 5 frames |", "|---|---|---|---|---|"]
        for k, e in errs.items():
            if e:
                a = np.abs(e)
                L.append(f"| {k} | {len(a)} | {np.median(a):.1f} | {np.mean(a <= 2):.0%} | {np.mean(a <= 5):.0%} |")
        L += ["", "Slow-motion clips have more frames per swing, so a frame of error there is less time.", ""]

    # Ranges
    L += ["## Measured spread vs current targets", "",
          "Suggested range = 10th–90th percentile of the group. Only replace a provisional target "
          "once n ≥ 20 for that club and view.", "",
          "| Club | View | Group | Metric | n | median | p10–p90 | current target |", "|---|---|---|---|---|---|---|---|"]
    current = {}
    for s in ok:
        for k in keys:
            if f"range_{k}" in s:
                current[(s["club"], k)] = s[f"range_{k}"]
    for row in summary:
        L.append(f"| {row['club']} | {row['view']} | {row['group']} | `{row['metric']}` | {row['n']} | "
                 f"{row['median']} | {row['p10']}–{row['p90']} | {current.get((row['club'], row['metric']), '—')} |")

    # Skill
    groups = sorted({s["group"] for s in ok})
    skill = [s for s in ok if s.get("handicap") is not None or s.get("ball_speed") is not None]
    if skill or len(groups) > 1:
        L += ["", "## Does the metric separate skill?", "",
              "Spearman r with handicap (negative = lower handicap goes with higher value) and ball speed; "
              "AUC between the first and last group listed (0.5 = no separation, 0.7+ = useful).", "",
              "| Metric | r vs handicap | r vs ball speed | AUC " + f"{groups[0]} vs {groups[-1]} |", "|---|---|---|---|"]
        for k in keys:
            hc = [(s["handicap"], s[f"m_{k}"]) for s in ok if s.get("handicap") is not None and f"m_{k}" in s]
            bs = [(s["ball_speed"], s[f"m_{k}"]) for s in ok if s.get("ball_speed") is not None and f"m_{k}" in s]
            g0 = [s[f"m_{k}"] for s in ok if s["group"] == groups[0] and f"m_{k}" in s]
            g1 = [s[f"m_{k}"] for s in ok if s["group"] == groups[-1] and f"m_{k}" in s]
            L.append(f"| `{k}` | {spearman(*zip(*hc)) if len(hc) >= 5 else '—'} | "
                     f"{spearman(*zip(*bs)) if len(bs) >= 5 else '—'} | "
                     f"{auc(g0, g1) or '—'} |")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("clips")
    a.add_argument("--labels", required=True)
    a.add_argument("--out", default="data/calib/report")
    b = sub.add_parser("golfdb")
    b.add_argument("--pkl", required=True)
    b.add_argument("--videos", required=True)
    b.add_argument("--out", default="data/calib/golfdb")
    b.add_argument("--limit", type=int)
    args = ap.parse_args()

    out = Path(args.out)
    if args.mode == "clips":
        rows, title = rows_from_csv(args.labels), "Calibration report — own clips"
    else:
        rows, title = rows_from_golfdb(args.pkl, args.videos, args.limit), "Calibration report — GolfDB"
    swings, keys = measure(rows, out)
    summary = summarise(swings, keys)
    write_csv(out / "swings.csv", swings)
    write_csv(out / "summary.csv", summary) if summary else None
    report(swings, keys, summary, out, title)
    print(f"\nDone → {out / 'report.md'}")


if __name__ == "__main__":
    main()
