"""Run the full pipeline on a video.

  python scripts/run_pipeline.py clip.mp4 --config configs/default.yaml --out runs/demo
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pitchradar.pipeline import run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="runs/demo")
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    summary = run(args.video, cfg, args.out, max_frames=args.max_frames)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
