#!/usr/bin/env python
"""分层配图：类型×面积、质量×面积的拦截率热力图（读全量 scores.csv）。

用法：
  .venv/bin/python scripts/plot_heatmap.py --csv outputs/scores_testingset.csv \
      --out reports/heatmap_type_area.png
"""
import argparse
import csv
import os
from collections import defaultdict

import numpy as np

AREA = [(0, 0.003, "tiny\n<0.3%"), (0.003, 0.01, "small\n0.3-1%"),
        (0.01, 0.03, "medium\n1-3%"), (0.03, 1.01, "large\n>3%")]


def bucket(frac):
    for lo, hi, name in AREA:
        if lo <= frac < hi:
            return name
    return "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    args = ap.parse_args()

    rows = []
    with open(args.csv) as f:
        for r in csv.DictReader(f):
            frac = int(r["mask_px"]) / (int(r["W"]) * int(r["H"]))
            rows.append({"score": float(r["score"]), "type": r["tamper_type"],
                         "quality": r["quality_bucket"], "area": bucket(frac)})

    def grid(key, row_order):
        cells = defaultdict(list)
        for r in rows:
            cells[(r[key], r["area"])].append(r["score"])
        mat = np.full((len(row_order), len(AREA)), np.nan)
        cnt = np.zeros_like(mat)
        for i, rk in enumerate(row_order):
            for j, (_, _, ak) in enumerate(AREA):
                v = cells.get((rk, ak), [])
                if v:
                    mat[i, j] = float(np.mean(np.array(v) >= args.thr))
                    cnt[i, j] = len(v)
        return mat, cnt

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6))
    fig.subplots_adjust(right=0.86, wspace=0.25)
    specs = [(("type", ["CM", "SP", "GE"]), "by tamper type"),
             (("quality", ["high", "mid", "low"]), "by image quality (lapvar tercile)")]
    for ax, ((key, order), title) in zip(axes, specs):
        mat, cnt = grid(key, order)
        im = ax.imshow(mat, cmap="RdYlGn", vmin=0.5, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(AREA)), [a[2] for a in AREA], fontsize=8)
        ax.set_yticks(range(len(order)), order, fontsize=9)
        ax.set_title(f"recall@0.5 {title}", fontsize=9)
        for i in range(len(order)):
            for j in range(len(AREA)):
                if not np.isnan(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.0%}\nn={int(cnt[i, j])}",
                            ha="center", va="center", fontsize=7)
        ax.set_xlabel("tampered area", fontsize=8)
    cax = fig.add_axes([0.885, 0.16, 0.015, 0.68])
    fig.colorbar(im, cax=cax, label="recall@0.5")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(f"[save] {args.out}")


if __name__ == "__main__":
    main()
