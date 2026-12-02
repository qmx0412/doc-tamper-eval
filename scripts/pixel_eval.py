#!/usr/bin/env python
"""像素级评测：用 mask 的补集当"真实像素"负样本，算误报与定位质量。

对每张图：
  - prob = softmax(class 1)，512×512
  - 在阈值 t 下：TP/FP/FN、precision/recall/IoU
  - 误报率 fp_rate = FP / 真实像素数（mask 外）
  - 额外给"边界容忍"版本：mask 膨胀 2px 的边界带不计入 FP
再按篡改类型聚合（macro 与 micro 两套）。

用法：
  .venv/bin/python scripts/pixel_eval.py --lmdb data/DocTamperV1-TestingSet \
     --name DocTamperV1-TestingSet --limit 30000 --stride 60 --batch 8 \
     --out-csv outputs/pixel_eval_500.csv --out-json reports/pixel_eval_500.json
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmdb", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--types", default=None)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--q", type=int, default=75)
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    ap.add_argument("--tolerance", type=int, default=2, help="边界容忍像素")
    args = ap.parse_args()

    args.lmdb = os.path.abspath(args.lmdb)
    args.out_csv = os.path.abspath(args.out_csv)
    args.out_json = os.path.abspath(args.out_json)
    if args.types:
        args.types = os.path.abspath(args.types)

    import torch
    import jpegio
    from smoke_infer import build_model

    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"
    model = build_model(device)

    env = lmdb.open(args.lmdb, readonly=True, lock=False, readahead=False, meminit=False,
                    max_readers=64)
    with env.begin(write=False) as txn:
        n = int(txn.get(b"num-samples"))
    limit = args.limit or n
    types = pickle.load(open(args.types, "rb")) if args.types and os.path.exists(args.types) else {}
    record = pickle.load(open(os.path.join(ROOT, "code/repo/pks", f"{args.name}_{args.q}.pk"), "rb"))
    qt_table = pickle.load(open(os.path.join(ROOT, "code/repo/qt_table.pk"), "rb"))

    mean = torch.tensor([0.485, 0.455, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.tolerance + 1,) * 2)

    def load_one(i):
        with env.begin(write=False) as txn:
            imgbuf = txn.get(("image-%09d" % i).encode())
            lblbuf = txn.get(("label-%09d" % i).encode())
        im = Image.open(six.BytesIO(imgbuf))
        mask = (cv2.imdecode(np.frombuffer(lblbuf, dtype=np.uint8), 0) != 0)
        qchain = record[i]
        im = im.convert("L")
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=True) as tmp:
            for q in qchain:
                im.save(tmp, "JPEG", quality=int(q))
                im = Image.open(tmp)
            dct = jpegio.read(tmp.name).coef_arrays[0].copy()
            rgb = np.asarray(im.convert("RGB"))
        return rgb, np.clip(np.abs(dct), 0, 20), mask, int(qchain[-1])

    idxs = list(range(limit))[::max(1, args.stride)]
    rows = []
    thr = [0.3, 0.5, 0.7]
    for b0 in range(0, len(idxs), args.batch):
        chunk = idxs[b0:b0 + args.batch]
        items = [load_one(i) for i in chunk]
        X = torch.from_numpy(np.stack([it[0] for it in items]).transpose(0, 3, 1, 2)).float().to(device) / 255.0
        X = (X - mean) / std
        D = torch.from_numpy(np.stack([it[1] for it in items])).long().to(device)
        QT = torch.stack([torch.LongTensor(np.asarray(qt_table[it[3]])) for it in items]).unsqueeze(1).to(device)
        with torch.no_grad():
            prob = torch.softmax(model(X, D, QT), 1)[:, 1].cpu().numpy()

        for j, (rgb, dct, mask, q) in enumerate(items):
            m = mask.astype(np.uint8)
            m_dil = cv2.dilate(m, k)
            neg = m == 0
            neg_tol = m_dil == 0
            row = {"image_id": chunk[j], "type": types.get(chunk[j], "NA"),
                   "mask_px": int(m.sum()), "neg_px": int(neg.sum())}
            p = prob[j]
            for t in thr:
                pred = p >= t
                tp = int((pred & (m == 1)).sum())
                fp = int((pred & neg).sum())
                fn = int(((~pred) & (m == 1)).sum())
                fp_tol = int((pred & neg_tol).sum())
                row[f"fp_rate@{t}"] = round(fp / max(1, int(neg.sum())), 6)
                row[f"fp_rate_tol@{t}"] = round(fp_tol / max(1, int(neg_tol.sum())), 6)
                row[f"precision@{t}"] = round(tp / max(1, tp + fp), 4)
                row[f"recall@{t}"] = round(tp / max(1, tp + fn), 4)
                row[f"iou@{t}"] = round(tp / max(1, tp + fp + fn), 4)
            rows.append(row)
        done = min(b0 + args.batch, len(idxs))
        if done % 40 == 0 or done == len(idxs):
            print(f"[{done}/{len(idxs)}]", flush=True)

    def agg(rs, key):
        v = np.array([r[key] for r in rs], dtype=float)
        return {"macro_mean": round(float(v.mean()), 4),
                "macro_median": round(float(np.median(v)), 4),
                "p90": round(float(np.percentile(v, 90)), 4)}

    summary = {"n_images": len(rows), "tolerance_px": args.tolerance, "thresholds": thr,
               "overall": {k: agg(rows, k) for k in rows[0] if k.endswith(("0.3", "0.5", "0.7"))}}
    by_type = {}
    for t in sorted({r["type"] for r in rows}):
        rs = [r for r in rows if r["type"] == t]
        by_type[t] = {"n": len(rs),
                      **{k: agg(rs, k) for k in ("fp_rate@0.5", "fp_rate_tol@0.5",
                                                  "precision@0.5", "recall@0.5", "iou@0.5")}}
    summary["by_type"] = by_type

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary["overall"], indent=2))
    print(json.dumps(by_type, indent=2))
    print(f"[save] {args.out_csv}\n[save] {args.out_json}")


if __name__ == "__main__":
    main()
