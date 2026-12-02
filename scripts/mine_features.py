#!/usr/bin/env python
"""阶段 B：特征挖掘 —— 找出「哪类样本会被漏检」的可解释规则。

特征只取**推理时可得**的（图像质量 + 模型输出），GT mask 只用于分析、不进规则。
标签：IoU@0.5 < 0.3（与失效分析口径一致）。

用法：
  .venv/bin/python scripts/mine_features.py --lmdb data/DocTamperV1-TestingSet \
      --name DocTamperV1-TestingSet --stride 15 \
      --pixel-eval outputs/pixel_eval_2000.csv --scores outputs/scores_testingset.csv \
      --out-csv outputs/features_2000.csv --out-json reports/feature_mining.json \
      --out-md reports/feature_mining.md
"""
import argparse
import csv
import json
import os
import pickle
import sys
import tempfile

import cv2
import lmdb
import numpy as np
import six
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "code", "repo", "models"))


def mask_stats(m):
    n = int(m.sum())
    if n == 0:
        return dict(gt_area_frac=0.0, gt_components=0, gt_max_comp_frac=0.0)
    num, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    areas = stats[1:, cv2.CC_STAT_AREA] if num > 1 else np.array([n])
    return dict(gt_area_frac=n / m.size, gt_components=int(num - 1),
                gt_max_comp_frac=float(areas.max() / n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmdb", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--types", default=None)
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--pixel-eval", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()

    for k in ("lmdb", "pixel_eval", "scores", "out_csv", "out_json", "out_md"):
        setattr(args, k, os.path.abspath(getattr(args, k)))
    if args.types:
        args.types = os.path.abspath(args.types)

    import torch
    import jpegio
    from smoke_infer import build_model

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = build_model(device)

    # 已评测的样本（有 IoU 标签）
    ev = {int(r["image_id"]): r for r in csv.DictReader(open(args.pixel_eval))}
    sc = {int(r["image_id"]): r for r in csv.DictReader(open(args.scores))}
    record = pickle.load(open(os.path.join(ROOT, "code/repo/pks", f"{args.name}_75.pk"), "rb"))
    qt = pickle.load(open(os.path.join(ROOT, "code/repo/qt_table.pk"), "rb"))
    env = lmdb.open(args.lmdb, readonly=True, lock=False, readahead=False, meminit=False, max_readers=32)
    mean = torch.tensor([0.485, 0.455, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    idxs = sorted(ev.keys())
    print(f"[scan] {len(idxs)} 张", flush=True)
    rows = []
    for k, i in enumerate(idxs):
        with env.begin(write=False) as txn:
            imgbuf = txn.get(("image-%09d" % i).encode())
            lblbuf = txn.get(("label-%09d" % i).encode())
        im = Image.open(six.BytesIO(imgbuf))
        mask = (cv2.imdecode(np.frombuffer(lblbuf, dtype=np.uint8), 0) != 0)
        gray = np.array(im.convert("L"), dtype=np.uint8)
        lapvar = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        edge = float(cv2.Canny(gray, 50, 150).mean())
        qchain = record[i]
        im_l = im.convert("L")
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=True) as tmp:
            for q in qchain:
                im_l.save(tmp, "JPEG", quality=int(q))
                im_l = Image.open(tmp)
            dct = jpegio.read(tmp.name).coef_arrays[0].copy()
            rgb = np.asarray(im_l.convert("RGB"))
        x = torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
        x = (x - mean) / std
        d = torch.from_numpy(np.clip(np.abs(dct), 0, 20)).long().unsqueeze(0).to(device)
        q = torch.LongTensor(np.asarray(qt[int(qchain[-1])])).unsqueeze(0).unsqueeze(1).to(device)
        with torch.no_grad():
            prob = torch.softmax(model(x, d, q), 1)[0, 1].cpu().numpy()
        pred = prob >= 0.5
        pnum, plab, pstats, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), 8)
        pareas = pstats[1:, cv2.CC_STAT_AREA] if pnum > 1 else np.array([0])
        st = mask_stats(mask)

        r = {
            "image_id": i,
            "type": ev[i]["type"],
            "iou": float(ev[i]["iou@0.5"]),
            "label_miss": int(float(ev[i]["iou@0.5"]) < 0.3),
            # 推理时可得：图像侧
            "lapvar": lapvar, "edge_mean": edge,
            "q_last": int(qchain[-1]),
            # 推理时可得：模型侧
            "score_max": float(prob.max()), "score_mean": float(prob.mean()),
            "pred_area_frac": float(pred.mean()),
            "pred_components": int(pnum - 1),
            "pred_max_comp_frac": float(pareas.max() / max(1, pred.sum())),
            # GT（只用于分析）
            **st,
        }
        rows.append(r)
        if (k + 1) % 100 == 0:
            print(f"[{k+1}/{len(idxs)}]", flush=True)

    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- 建模 ----
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import roc_auc_score, average_precision_score
    from sklearn.tree import DecisionTreeClassifier, export_text

    df = pd.DataFrame(rows)
    feats = ["lapvar", "edge_mean", "q_last", "score_max", "score_mean",
             "pred_area_frac", "pred_components", "pred_max_comp_frac"]
    X, y = df[feats].values, df["label_miss"].values
    skf = StratifiedKFold(5, shuffle=True, random_state=0)

    gb = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=300, random_state=0)
    p_gb = cross_val_predict(gb, X, y, cv=skf, method="predict_proba")[:, 1]
    auc = roc_auc_score(y, p_gb)
    ap = average_precision_score(y, p_gb)

    # 可解释树（浅树，用于抽规则）
    dt = DecisionTreeClassifier(max_depth=3, min_samples_leaf=40, random_state=0)
    dt.fit(X, y)
    tree_text = export_text(dt, feature_names=feats, decimals=3)

    # 叶子规则
    rules = []
    leaf = dt.apply(X)
    for lf in np.unique(leaf):
        sel = leaf == lf
        rules.append({"leaf": int(lf), "n": int(sel.sum()),
                      "miss_rate": round(float(y[sel].mean()), 4),
                      "coverage": round(float(sel.mean()), 4)})
    rules.sort(key=lambda r: -r["miss_rate"])

    out = {"n": len(df), "base_miss_rate": round(float(y.mean()), 4),
           "gbdt_auc_cv": round(float(auc), 4), "gbdt_pr_auc_cv": round(float(ap), 4),
           "features": feats, "tree_rules_text": tree_text, "leaves": rules}
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    lines = ["# 特征挖掘：哪类样本会被漏检", "",
             f"样本 {len(df)}，基准漏检率 {y.mean():.1%}。", "",
             f"- GBDT 5-fold AUC：**{auc:.3f}**，PR-AUC：{ap:.3f}", "",
             "## 浅树规则（depth=3）", "", "```", tree_text, "```", "",
             "| 叶子 | 样本量 | 覆盖率 | 漏检率 |", "|---|---|---|---|"]
    for r in rules:
        lines.append(f"| {r['leaf']} | {r['n']} | {r['coverage']:.1%} | {r['miss_rate']:.1%} |")
    os.makedirs(os.path.dirname(args.out_md), exist_ok=True)
    with open(args.out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"AUC={auc:.3f} PR-AUC={ap:.3f}")
    print(tree_text)
    print(f"[save] {args.out_csv}\n[save] {args.out_json}\n[save] {args.out_md}")


if __name__ == "__main__":
    main()
