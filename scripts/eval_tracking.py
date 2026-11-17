"""Evaluate tracking output against MOTChallenge-format ground truth.

Single sequence:
  python scripts/eval_tracking.py --gt path/gt.txt --pred runs/demo/mot.txt

Whole split (pred_dir/<seq>.txt vs gt_dir/<seq>/gt/gt.txt):
  python scripts/eval_tracking.py --gt-dir data/sportsmot/val --pred-dir runs/e2_bytetrack
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pitchradar.eval_mot import evaluate, evaluate_many  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt")
    ap.add_argument("--pred")
    ap.add_argument("--gt-dir")
    ap.add_argument("--pred-dir")
    ap.add_argument("--iou", type=float, default=0.5)
    args = ap.parse_args()

    pd.set_option("display.width", 200)
    if args.gt and args.pred:
        res = evaluate(args.gt, args.pred, args.iou)
        print(pd.Series(res).to_string())
    elif args.gt_dir and args.pred_dir:
        pairs = {}
        for p in sorted(Path(args.pred_dir).glob("*.txt")):
            gt = Path(args.gt_dir) / p.stem / "gt" / "gt.txt"
            if gt.exists():
                pairs[p.stem] = (str(gt), str(p))
        if not pairs:
            sys.exit("No matching <seq>.txt / <seq>/gt/gt.txt pairs found.")
        print(evaluate_many(pairs, args.iou).to_string())
    else:
        ap.error("give --gt and --pred, or --gt-dir and --pred-dir")


if __name__ == "__main__":
    main()
