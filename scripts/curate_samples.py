#!/usr/bin/env python
"""阶段 C：风险样本治理。

1) 用 2000 张有 IoU 标签的样本训练"漏检概率"模型，外推到 30k；
2) 取难度 top 10%，看它在 2000 子集上的真实漏检率，以及在 30k 上的构成；
3) KMeans 聚 5 簇，给每簇画像与漏检率；
4) 给出复核池的抽样配比建议。

用法：
  .venv/bin/python scripts/curate_samples.py --scores outputs/scores_testingset.csv \
      --features outputs/features_2000.csv --out-json reports/sample_curation.json \
      --out-md reports/sample_curation.md
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

FEATS = ["score_max", "score_mean", "frac@0.5", "lapvar", "q_last", "area_frac"]


def area_bucket(f):
    if f < 0.003:
        return "tiny"
    if f < 0.01:
        return "small"
    if f < 0.03:
        return "medium"
    return "large"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    d30 = pd.read_csv(args.scores)
    d30["area_frac"] = d30["mask_px"] / (d30["W"] * d30["H"])
    d30["area_bucket"] = d30["area_frac"].map(area_bucket)

    d2 = pd.read_csv(args.features)
    d2 = d2.merge(d30[["image_id", "frac@0.5", "quality_bucket"]], on="image_id", how="left")
    d2 = d2[d2["frac@0.5"].notna()]
    d2["area_frac"] = d2["gt_area_frac"]

    # 1) 难度模型（在 2000 上训练）
    X2, y2 = d2[FEATS].values, d2["label_miss"].values
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    m = make_pipeline(StandardScaler(),
                      LogisticRegression(max_iter=2000, class_weight="balanced", random_state=0))
    p2 = cross_val_predict(m, X2, y2, cv=skf, method="predict_proba")[:, 1]
    auc = roc_auc_score(y2, p2)
    m.fit(X2, y2)
    d30["difficulty"] = m.predict_proba(d30[FEATS].values)[:, 1]

    # 2) top 10%
    thr = float(d30["difficulty"].quantile(0.90))
    top = d30[d30["difficulty"] >= thr]
    d2 = d2.merge(d30[["image_id", "difficulty"]].rename(columns={"difficulty": "difficulty_30"}),
                  on="image_id", how="left")
    d2["in_top"] = d2["difficulty_30"] >= thr
    top_miss = float(d2.loc[d2["in_top"], "label_miss"].mean()) if d2["in_top"].any() else float("nan")
    total_miss_2k = float(d2["label_miss"].sum())
    captured = float(d2.loc[d2["in_top"], "label_miss"].sum())
    rest_miss = float(d2.loc[~d2["in_top"], "label_miss"].mean())

    top_profile = {
        "n": int(len(top)),
        "share_of_all": round(float(len(top) / len(d30)), 4),
        "threshold_difficulty": round(thr, 4),
        "type_mix": top["tamper_type"].value_counts(normalize=True).round(4).to_dict(),
        "area_mix": top["area_bucket"].value_counts(normalize=True).round(4).to_dict(),
        "quality_mix": top["quality_bucket"].value_counts(normalize=True).round(4).to_dict(),
        "actual_miss_rate_on_2k": round(top_miss, 4),
        "rest_miss_rate_on_2k": round(rest_miss, 4),
        "lift": round(top_miss / max(1e-9, rest_miss), 2),
        "capture_rate_of_all_misses": round(captured / max(1e-9, total_miss_2k), 4),
    }

    # 3) 聚类画像（30k）
    Xc = d30[["score_max", "frac@0.5", "area_frac", "lapvar"]].values
    Xc = (Xc - Xc.mean(0)) / (Xc.std(0) + 1e-9)
    km = KMeans(n_clusters=args.k, n_init=10, random_state=0).fit(Xc)
    d30["cluster"] = km.labels_
    d2 = d2.merge(d30[["image_id", "cluster"]], on="image_id", how="left")
    clusters = []
    for c in range(args.k):
        sel30 = d30[d30["cluster"] == c]
        sel2 = d2[d2["cluster"] == c]
        clusters.append({
            "cluster": c, "n": int(len(sel30)), "share": round(float(len(sel30) / len(d30)), 4),
            "mean_area_frac": round(float(sel30["area_frac"].mean()), 5),
            "mean_score": round(float(sel30["score_max"].mean()), 4),
            "mean_lapvar": round(float(sel30["lapvar"].mean()), 1),
            "type_mix": sel30["tamper_type"].value_counts(normalize=True).round(3).to_dict(),
            "actual_miss_rate_on_2k": round(float(sel2["label_miss"].mean()), 4) if len(sel2) else None,
        })
    clusters.sort(key=lambda x: -(x["actual_miss_rate_on_2k"] or 0))

    out = {"n_30k": len(d30), "n_labeled": len(d2), "difficulty_model_auc_cv": round(float(auc), 4),
           "top10": top_profile, "clusters": clusters}
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    lines = ["# 风险样本治理", "",
             f"难度模型（5-fold）AUC **{auc:.3f}**（主要由模型分数驱动，仅用于排序），在 2,000 张有标签样本上训练，外推到 30,000 张。", "",
             "## 1. 难样本池（难度 top 10%）", "",
             f"- 阈值 difficulty ≥ {thr:.3f}，共 {len(top):,} 张（{len(top)/len(d30):.1%}）",
             f"- 在 2,000 子集上的**真实漏检率：{top_miss:.1%}**（其余样本 {rest_miss:.1%}，提升 {top_miss/max(1e-9,rest_miss):.1f}×）",
             f"- **覆盖率：10% 的复核量能覆盖全部漏检的 {captured/max(1e-9,total_miss_2k):.1%}**",
             f"- 构成：类型 {top_profile['type_mix']}；面积 {top_profile['area_mix']}", "",
             "## 2. 样本簇画像（30k）", "",
             "| 簇 | 样本量 | 占比 | 平均面积 | 平均分 | 漏检率(2k) | 类型构成 |",
             "|---|---|---|---|---|---|---|"]
    for c in clusters:
        lines.append(f"| {c['cluster']} | {c['n']:,} | {c['share']:.1%} | {c['mean_area_frac']:.2%} | "
                     f"{c['mean_score']:.3f} | {c['actual_miss_rate_on_2k']:.1%} | {c['type_mix']} |")
    lines += ["", "## 3. 复核池抽样建议", "",
              "- 不要随机抽；按下表配额抽，能覆盖绝大部分漏检：", ""]
    total_miss = sum((c["actual_miss_rate_on_2k"] or 0) * c["n"] for c in clusters)
    for c in clusters:
        contrib = (c["actual_miss_rate_on_2k"] or 0) * c["n"] / max(1e-9, total_miss)
        lines.append(f"- 簇 {c['cluster']}：占全部漏检约 {contrib:.0%}，配额按此比例给")
    os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
    with open(args.out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[save] {args.out_json}\n[save] {args.out_md}")


if __name__ == "__main__":
    main()
