"""
CLI entry point.

Usage:
  python scripts/analyze.py --video path/to/swing.mp4 --sport golf
  python scripts/analyze.py --video path/to/batting.mp4 --sport baseball
  python scripts/analyze.py --video path/to/forehand.mp4 --sport tennis

Outputs a comparison image + JSON report to data/output/.
"""

import argparse
import json
import sys
from pathlib import Path

# Make sure core/ and sports/ are importable
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.pose_extractor import extract_poses

SPORT_MAP = {
    "golf":     "sports.golf.metrics",
    "baseball": "sports.baseball.metrics",
    "softball": "sports.softball.metrics",
    "tennis":   "sports.tennis.metrics",
}


def run(video_path: str, sport: str, output_dir: str = "data/output"):
    import importlib

    if sport not in SPORT_MAP:
        print(f"Unknown sport '{sport}'. Choose from: {list(SPORT_MAP)}")
        sys.exit(1)

    print(f"[1/3] Extracting poses from {video_path}...")
    frames = extract_poses(video_path)
    detected = sum(1 for f in frames if f.keypoints is not None)
    print(f"      {len(frames)} frames | {detected} with pose detected ({detected/len(frames)*100:.0f}%)")

    print(f"[2/3] Running {sport} biomechanics analysis...")
    module = importlib.import_module(SPORT_MAP[sport])
    analyzer = module.ANALYZER
    result = analyzer.analyze(frames)

    print(f"      Detected phases: {[p.name for p in result.phases]}")
    print(f"      Computed {len(result.metrics)} metrics")

    print("[3/3] Generating report...")
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # JSON report
    report = {
        "sport": result.sport,
        "summary": result.summary,
        "phases": [{"name": p.name, "frame": p.frame_idx, "conf": p.confidence}
                   for p in result.phases],
        "metrics": [
            {
                "key":           m.key,
                "label":         m.label,
                "value":         m.value,
                "unit":          m.unit,
                "pro_avg":       m.pro_avg,
                "pro_range":     list(m.pro_range),
                "delta":         round(m.value - m.pro_avg, 1),
                "in_range":      m.pro_range[0] <= m.value <= m.pro_range[1],
                "explanation":   m.explanation,
                "fix":           m.fix,
            }
            for m in result.metrics
        ],
    }

    stem = Path(video_path).stem
    json_out = out_path / f"{stem}_{sport}_report.json"
    with open(json_out, "w") as f:
        json.dump(report, f, indent=2)

    # Print summary to terminal
    print(f"\n{'─'*60}")
    print(f"  {sport.upper()} ANALYSIS REPORT")
    print(f"  {result.summary}")
    print(f"{'─'*60}")
    for m in result.metrics:
        status = "✓" if m.pro_range[0] <= m.value <= m.pro_range[1] else "✗"
        delta = m.value - m.pro_avg
        sign = "+" if delta >= 0 else ""
        print(f"  {status} {m.label:<35} {m.value:>6.1f}{m.unit:<4}  "
              f"(pro avg {m.pro_avg:.1f}, {sign}{delta:.1f})")
    print(f"{'─'*60}")
    print(f"\n  Full report → {json_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-sport biomechanics analyzer")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--sport", required=True, choices=list(SPORT_MAP))
    parser.add_argument("--output", default="data/output", help="Output directory")
    args = parser.parse_args()

    run(args.video, args.sport, args.output)
