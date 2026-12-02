#!/usr/bin/env python
"""D1-7 抽查核对：从 scores.csv 里挑高分/低分/中间样本，渲染成带分数的拼图。

用来人工确认「高分 = 确有篡改」「低分 = 模型确实没看到」，而不是分数方向反了。

用法：
  .venv/bin/python scripts/spotcheck.py --csv outputs/scores_tampered_300.csv \
      --lmdb data/DocTamperV1-TestingSet --top 2 --bottom 2 --mid 1 \
      --out reports/spotcheck_5.png
"""
import argparse
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from peek import draw, grid, load_lmdb_item  # noqa: E402

import lmdb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--lmdb", required=True)
    ap.add_argument("--top", type=int, default=2)
    ap.add_argument("--bottom", type=int, default=2)
    ap.add_argument("--mid", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv)))
    for r in rows:
        r["score"] = float(r["score"])
        r["label"] = int(r["label"])
    rows.sort(key=lambda r: r["score"])
    n = len(rows)
    picks = rows[:args.bottom] + rows[n // 2 - args.mid // 2: n // 2 - args.mid // 2 + args.mid] + rows[-args.top:]

    env = lmdb.open(args.lmdb, readonly=True, lock=False, readahead=False, meminit=False,
                    max_readers=64)
    cells = []
    print(f"{'id':>6} {'type':>4} {'score':>8} {'mask%':>7} {'label':>5}")
    for r in picks:
        i = int(r["image_id"])
        item = load_lmdb_item(env, i)
        if item is None:
            print(f"{i:>6} <missing>")
            continue
        im, mask = item
        frac = mask.mean()
        print(f"{i:>6} {r['tamper_type']:>4} {r['score']:>8.3f} {frac:>6.2%} {r['label']:>5}")
        cells.append((im, mask, f"id={i} {r['tamper_type']} score={r['score']:.2f} mask={frac:.1%}"))
    grid(cells, args.out, cols=min(3, len(cells)))


if __name__ == "__main__":
    main()
