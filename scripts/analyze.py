#!/usr/bin/env python
"""Day2 分层分析：scores.csv -> 热力表（类型 / 质量 / 压缩质量 / 篡改面积 / 来源）。

- 每层给：样本量、均分、P50/P90、拦截率@阈值、平均篡改面积
- --bootstrap N：给每层拦截率算 95% 置信区间（百分位法）
- 若 CSV 里有 label=0，则同时给误伤率；没有就明确标注 NA

用法：
  .venv/bin/python scripts/analyze.py --csv outputs/scores_testingset.csv \
      --out-md reports/day2_heatmap.md --out-json reports/day2_stats.json --bootstrap 1000
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

AREA_BINS = [(0, 0.003, "tiny(<0.3%)"), (0.003, 0.01, "small(0.3-1%)"),
             (0.01, 0.03, "medium(1-3%)"), (0.03, 1.01, "large(>3%)")]


def area_bucket(frac):
    for lo, hi, name in AREA_BINS:
        if lo <= frac < hi:
            return name
    return "unknown"


def recall_ci(scores, thr, n_boot, rng):
    s = np.asarray(scores, dtype=float)
    if len(s) < 2 or n_boot <= 0:
        return None
    stats = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(s), len(s))
        stats.append(float((s[idx] >= thr).mean()))
    return [round(float(np.percentile(stats, 2.5)), 4), round(float(np.percentile(stats, 97.5)), 4)]


def slice_stats(rows, n_boot, rng):
    if not rows:
        return None
    pos = [r for r in rows if r["label"] == 1]
    neg = [r for r in rows if r["label"] == 0]
    out = {"n": len(rows), "n_pos": len(pos), "n_neg": len(neg)}
    if pos:
        s = np.array([r["score"] for r in pos])
        out.update({
            "mean": round(float(s.mean()), 4),
            "p50": round(float(np.percentile(s, 50)), 4),
            "p90": round(float(np.percentile(s, 90)), 4),
            "mask_frac_mean": round(float(np.mean([r["mask_frac"] for r in pos])), 5),
        })
        for t in (0.3, 0.5, 0.7, 0.9):
            out[f"recall@{t}"] = round(float((s >= t).mean()), 4)
        out["recall@0.5_ci"] = recall_ci(s, 0.5, n_boot, rng)
    if neg:
        s = np.array([r["score"] for r in neg])
        out["fpr@0.5"] = round(float((s >= 0.5).mean()), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--min-n", type=int, default=50, help="判定最弱层时的最小样本量")
    args = ap.parse_args()

    rows = []
    with open(args.csv) as f:
        for r in csv.DictReader(f):
            r["score"] = float(r["score"])
            r["label"] = int(r["label"])
            W, H = int(r["W"]), int(r["H"])
            r["mask_frac"] = int(r["mask_px"]) / (W * H)
            r["area_bucket"] = area_bucket(r["mask_frac"])
            rows.append(r)
    if not rows:
        raise SystemExit("空 CSV")

    rng = np.random.RandomState(0)
    facets = {}
    for key in ("tamper_type", "quality_bucket", "q_last", "area_bucket", "source"):
        if key not in rows[0]:
            continue
        g = defaultdict(list)
        for r in rows:
            g[str(r[key])].append(r)
        facets[key] = {k: slice_stats(v, args.bootstrap, rng) for k, v in sorted(g.items())}

    # 最弱层：n>=min_n 的层里 recall@0.5 最低
    weakest = None
    for key, d in facets.items():
        for k, v in d.items():
            if v and v["n"] >= args.min_n and "recall@0.5" in v:
                cand = (v["recall@0.5"], key, k, v)
                if weakest is None or cand[0] < weakest[0]:
                    weakest = cand
    total_pos = sum(1 for r in rows if r["label"] == 1)
    summary = {"n": len(rows), "n_pos": total_pos, "n_neg": len(rows) - total_pos}
    if weakest:
        rec, key, k, v = weakest
        summary["weakest"] = {"facet": key, "layer": k, "recall@0.5": rec,
                              "n": v["n"], "share_of_pos": round(v["n"] / max(1, total_pos), 4)}

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump({"summary": summary, "facets": facets}, f, ensure_ascii=False, indent=2)

    # Markdown
    lines = ["# Day2 分层热力表", "",
             f"样本 {len(rows)}（篡改 {total_pos}，真实 {len(rows)-total_pos}）。"
             f"置信区间：bootstrap {args.bootstrap} 次。", ""]
    if len(rows) == total_pos:
        lines += ["> ⚠️ 本文件没有 label=0，误伤率 / 通过率记为 NA。", ""]

    names = {"tamper_type": "按篡改类型", "quality_bucket": "按图像质量（lapvar 三分位）",
             "q_last": "按最后一次压缩质量 q", "area_bucket": "按篡改面积", "source": "按来源"}
    for key, d in facets.items():
        lines += [f"## {names.get(key, key)}", "",
                  "| 层 | 样本量 | 均分 | P50 | P90 | 拦截率@0.5 (95%CI) | @0.7 | @0.9 | 平均篡改面积 | 误伤率@0.5 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for k, v in d.items():
            if not v:
                continue
            ci = v.get("recall@0.5_ci")
            ci_s = f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "NA"
            lines.append(
                f"| {k} | {v['n']} | {v.get('mean', float('nan')):.3f} | {v.get('p50', float('nan')):.3f} | "
                f"{v.get('p90', float('nan')):.3f} | {v.get('recall@0.5', float('nan')):.1%} {ci_s} | "
                f"{v.get('recall@0.7', float('nan')):.1%} | {v.get('recall@0.9', float('nan')):.1%} | "
                f"{v.get('mask_frac_mean', 0):.2%} | {v.get('fpr@0.5', 'NA')} |")
        lines.append("")

    if "weakest" in summary:
        w = summary["weakest"]
        lines += ["## 一句话结论", "",
                  f"**最弱层：{names.get(w['facet'], w['facet'])} = {w['layer']}**，"
                  f"拦截率仅 {w['recall@0.5']:.1%}，占全部篡改样本 {w['share_of_pos']:.1%}"
                  f"（n={w['n']}）。", ""]

    os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
    with open(args.out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[save] {args.out_md}\n[save] {args.out_json}")


if __name__ == "__main__":
    main()
