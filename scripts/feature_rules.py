#!/usr/bin/env python
"""阶段 B（分析部分）：用已提取的特征训练两套模型，输出可解释规则。

- 路由模型（部署可用）：分数 + 预测面积 + 图像质量 -> 预测漏检
- 归因模型（去掉模型输出）：只用图像侧特征 -> 看画质能否解释漏检
- 描述性：GT 面积分档的漏检率（仅分析，不作规则）

用法：
  .venv/bin/python scripts/feature_rules.py --csv outputs/features_2000.csv \
      --out-json reports/feature_mining.json --out-md reports/feature_mining.md
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier, export_text

ROUTE = ["score_max", "score_mean", "pred_area_frac", "pred_components",
         "pred_max_comp_frac", "q_last", "lapvar", "edge_mean"]
IMAGE_ONLY = ["lapvar", "edge_mean", "q_last"]
MODEL_ONLY = ["score_max", "score_mean", "pred_area_frac", "pred_components",
              "pred_max_comp_frac"]


def cv_auc(X, y, feats):
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    m = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=300, random_state=0)
    p = cross_val_predict(m, X[feats], y, cv=skf, method="predict_proba")[:, 1]
    return roc_auc_score(y, p), average_precision_score(y, p)


def tree_rules(df, feats, y, depth=3):
    t = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=40, random_state=0)
    t.fit(df[feats].values, y)
    txt = export_text(t, feature_names=feats, decimals=3)
    leaf = t.apply(df[feats].values)
    rows = []
    for lf in np.unique(leaf):
        sel = leaf == lf
        rows.append({"leaf": int(lf), "n": int(sel.sum()),
                     "coverage": round(float(sel.mean()), 4),
                     "miss_rate": round(float(y[sel].mean()), 4)})
    rows.sort(key=lambda r: -r["miss_rate"])
    return txt, rows


def rule_stat(df, cond, name):
    sel = cond
    return {"rule": name, "n": int(sel.sum()), "coverage": round(float(sel.mean()), 4),
            "miss_rate": round(float(df.loc[sel, "label_miss"].mean()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    y = df["label_miss"].values
    base = float(y.mean())

    auc_route, ap_route = cv_auc(df, y, ROUTE)
    auc_img, ap_img = cv_auc(df, y, IMAGE_ONLY)
    auc_model, ap_model = cv_auc(df, y, MODEL_ONLY)
    txt_route, leaves_route = tree_rules(df, ROUTE, y)
    txt_img, leaves_img = tree_rules(df, IMAGE_ONLY, y, depth=2)

    rules = [
        rule_stat(df, df["score_max"] < 0.50, "score_max < 0.50"),
        rule_stat(df, (df["score_max"] >= 0.50) & (df["score_max"] < 0.70), "0.50 ≤ score_max < 0.70"),
        rule_stat(df, df["pred_area_frac"] < 0.001, "预测篡改面积 < 0.1%"),
        rule_stat(df, (df["score_max"] < 0.70) & (df["pred_area_frac"] < 0.001),
                  "score_max < 0.70 且 预测面积 < 0.1%"),
    ]

    bins = [(0, 0.003, "tiny <0.3%"), (0.003, 0.01, "small 0.3-1%"),
            (0.01, 0.03, "medium 1-3%"), (0.03, 1.01, "large >3%")]
    area_rows = []
    for lo, hi, name in bins:
        sel = (df["gt_area_frac"] >= lo) & (df["gt_area_frac"] < hi)
        area_rows.append({"bin": name, "n": int(sel.sum()),
                          "miss_rate": round(float(df.loc[sel, "label_miss"].mean()), 4)})

    out = {"n": len(df), "base_miss_rate": round(base, 4),
           "route_model": {"features": ROUTE, "auc": round(float(auc_route), 4),
                           "pr_auc": round(float(ap_route), 4), "tree": txt_route,
                           "leaves": leaves_route},
           "image_only_model": {"features": IMAGE_ONLY, "auc": round(float(auc_img), 4),
                                "pr_auc": round(float(ap_img), 4), "tree": txt_img,
                                "leaves": leaves_img},
           "model_only_model": {"features": MODEL_ONLY, "auc": round(float(auc_model), 4),
                                "pr_auc": round(float(ap_model), 4)},
           "rules": rules, "gt_area": area_rows}
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    lines = ["# 特征挖掘：哪类样本会被漏检", "",
             f"样本 {len(df)}，基准漏检率 **{base:.1%}**。", "",
             "## 1. 三套模型", "",
             "| 模型 | 特征 | AUC | PR-AUC | 解读 |",
             "|---|---|---|---|---|",
             f"| 路由模型（全部 8 特征） | 模型输出 + 图像侧 | **{auc_route:.3f}** | {ap_route:.3f} | 部署时可用 |",
             f"| 模型侧（5 特征） | 只用分数/预测面积/连通域 | **{auc_model:.3f}** | {ap_model:.3f} | 与全部特征几乎相同 → 图像侧无增量 |",
             f"| 归因模型（图像侧 3 特征） | 清晰度/边缘/压缩质量 | {auc_img:.3f} | {ap_img:.3f} | 画质本身解释力弱 |",
             "", "## 2. 可执行规则（路由用）", "",
             "| 规则 | 命中样本 | 覆盖率 | 漏检率 |", "|---|---|---|---|"]
    for r in rules:
        lines.append(f"| {r['rule']} | {r['n']} | {r['coverage']:.1%} | **{r['miss_rate']:.1%}** |")
    lines += ["", "## 3. 归因：GT 面积分档（只用于解释，不作规则）", "",
              "| 面积档 | 样本量 | 漏检率 |", "|---|---|---|"]
    for r in area_rows:
        lines.append(f"| {r['bin']} | {r['n']} | {r['miss_rate']:.1%} |")
    lines += ["", "## 4. 路由树（depth=3）", "", "```", txt_route, "```"]
    os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
    with open(args.out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:24]))
    print(f"[save] {args.out_json}\n[save] {args.out_md}")


if __name__ == "__main__":
    main()
