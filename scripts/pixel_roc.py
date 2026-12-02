#!/usr/bin/env python
"""像素级 ROC + 三态策略（用 mask 补集当干净像素负样本）。

对每张图统计两类像素的概率直方图（200 档）：
  pos = mask 内（篡改像素），neg = mask 外（干净像素）
据此得到像素级 ROC、各误报预算下的拦截率，以及双阈值三态表。

用法：
  .venv/bin/python scripts/pixel_roc.py --lmdb data/DocTamperV1-TestingSet \
    --name DocTamperV1-TestingSet --limit 30000 --stride 60 \
    --out-npz outputs/pixel_hist_500.npz --out-json reports/pixel_roc.json \
    --out-png reports/pixel_roc.png
"""
import argparse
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

BINS = 200
EDGES = np.linspace(0, 1, BINS + 1)
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmdb", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--types", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--q", type=int, default=75)
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-png", required=True)
    args = ap.parse_args()

    args.lmdb = os.path.abspath(args.lmdb)
    args.out_npz = os.path.abspath(args.out_npz)
    args.out_json = os.path.abspath(args.out_json)
    args.out_png = os.path.abspath(args.out_png)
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
    hist_pos = np.zeros((len(idxs), BINS), dtype=np.float32)
    hist_neg = np.zeros((len(idxs), BINS), dtype=np.float32)
    meta = []

    import time
    t0 = time.time()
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
            p = prob[j]
            hist_pos[b0 + j], _ = np.histogram(p[mask], bins=BINS, range=(0, 1))
            hist_neg[b0 + j], _ = np.histogram(p[~mask], bins=BINS, range=(0, 1))
            meta.append({"i": chunk[j], "type": types.get(chunk[j], "NA"),
                         "pos_px": int(mask.sum()), "neg_px": int((~mask).sum())})
        done = min(b0 + args.batch, len(idxs))
        if done % 40 == 0 or done == len(idxs):
            print(f"[{done}/{len(idxs)}] {(done/(time.time()-t0)):.2f} img/s", flush=True)

    np.savez_compressed(args.out_npz, hist_pos=hist_pos, hist_neg=hist_neg,
                        centers=CENTERS, meta=json.dumps(meta))

    # ---- 分析 ----
    tot_pos = hist_pos.sum(1)
    tot_neg = hist_neg.sum(1)
    cum_pos = np.cumsum(hist_pos[:, ::-1], axis=1)[:, ::-1]  # cum[:, b] = 像素数(prob>=center[b])
    cum_neg = np.cumsum(hist_neg[:, ::-1], axis=1)[:, ::-1]

    fpr_all = cum_neg.sum(0) / tot_neg.sum()
    tpr_all = cum_pos.sum(0) / tot_pos.sum()
    order = np.argsort(fpr_all)
    fpr_s, tpr_s, thr_s = fpr_all[order], tpr_all[order], CENTERS[order]
    auc = float(np.trapz(tpr_s, fpr_s))

    def point_at(target):
        idx = min(int(np.searchsorted(fpr_s, target, side="right")), len(fpr_s) - 1)
        return float(thr_s[idx]), float(fpr_s[idx]), float(tpr_s[idx])

    def bin_of(thr):
        return int(np.clip(np.searchsorted(CENTERS, thr), 0, BINS - 1))

    policies = {}
    for name, (fp_auto, fp_review) in {
        "安全优先": (0.0005, 0.02),
        "平衡": (0.002, 0.05),
        "体验优先": (0.005, 0.10),
    }.items():
        thr_hi, fpr_hi, tpr_hi = point_at(fp_auto)   # 自动拒绝阈值（严格）
        thr_lo, fpr_lo, tpr_lo = point_at(fp_review)  # 灰区下界（宽松）
        i_hi, i_lo = bin_of(thr_hi), bin_of(thr_lo)
        i_lo, i_hi = min(i_lo, i_hi), max(i_lo, i_hi)
        gray = (cum_neg[:, i_lo] - cum_neg[:, i_hi]) + (cum_pos[:, i_lo] - cum_pos[:, i_hi])
        gray_frac = gray / (tot_pos + tot_neg)
        policies[name] = {
            "reject_threshold": round(thr_hi, 4),
            "review_low_threshold": round(thr_lo, 4),
            "clean_auto_reject_rate": round(fpr_hi, 6),
            "tamper_auto_reject_rate": round(tpr_hi, 4),
            "review_area_median": round(float(np.median(gray_frac)), 5),
            "review_area_p90": round(float(np.percentile(gray_frac, 90)), 5),
        }

    curve = []
    for t in (0.0001, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05):
        thr, fp, tp = point_at(t)
        curve.append({"clean_fp_target": t, "threshold": round(thr, 4),
                      "clean_fp": round(fp, 6), "tamper_recall": round(tp, 4)})

    result = {"n_images": len(idxs), "n_pos_px": int(tot_pos.sum()), "n_neg_px": int(tot_neg.sum()),
              "pixel_auc": round(auc, 4), "curve": curve, "policies": policies}
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # 画图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr_s, tpr_s, lw=2, label=f"pixel ROC (AUC={auc:.3f})")
    ax.set_xscale("log")
    ax.set_xlabel("clean-pixel false positive rate (log)")
    ax.set_ylabel("tampered-pixel recall")
    ax.grid(True, which="both", alpha=0.3)
    for name, v in policies.items():
        ax.scatter([v["clean_auto_reject_rate"]], [v["tamper_auto_reject_rate"]], s=40, label=name)
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out_png), exist_ok=True)
    fig.savefig(args.out_png, dpi=140)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[save] {args.out_json}\n[save] {args.out_png}")


def _idx(cum_neg, tot_neg, target):
    rate = cum_neg.sum(0) / tot_neg.sum()
    return min(int(np.searchsorted(rate, target, side="right")), cum_neg.shape[1] - 1)


if __name__ == "__main__":
    main()
