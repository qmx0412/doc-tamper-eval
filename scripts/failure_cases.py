#!/usr/bin/env python
"""D4-3 失效归因：挑出定位失败的样本，渲染「原图+mask」与「模型概率图」，找共同点。

用法：
  .venv/bin/python scripts/failure_cases.py --csv outputs/pixel_eval_500.csv \
      --lmdb data/DocTamperV1-TestingSet --name DocTamperV1-TestingSet \
      --types code/repo/tampering_types/DocTamperV1-TestingSet.pk \
      --n 10 --out reports/failure_cases.png --out-json reports/failure_cases.json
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
    ap.add_argument("--csv", required=True, help="pixel_eval 输出")
    ap.add_argument("--lmdb", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--types", default=None)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--iou-thr", type=float, default=0.3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--q", type=int, default=75)
    args = ap.parse_args()

    args.csv = os.path.abspath(args.csv)
    args.out = os.path.abspath(args.out)
    args.out_json = os.path.abspath(args.out_json)
    args.lmdb = os.path.abspath(args.lmdb)
    if args.types:
        args.types = os.path.abspath(args.types)

    import torch
    import jpegio
    from smoke_infer import build_model

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = build_model(device)

    rows = [r for r in csv.DictReader(open(args.csv)) if float(r["iou@0.5"]) < args.iou_thr]
    rows.sort(key=lambda r: int(r["mask_px"]))
    print(f"[failures] {len(rows)} 张 IoU<{args.iou_thr}")

    by_type = {}
    for r in rows:
        by_type.setdefault(r["type"], []).append(r)
    picks = []
    quota = {"CM": 4, "SP": 3, "GE": 3}
    for t, q in quota.items():
        picks += by_type.get(t, [])[:q]
    picks = picks[:args.n]

    types = pickle.load(open(args.types, "rb")) if args.types else {}
    record = pickle.load(open(os.path.join(ROOT, "code/repo/pks", f"{args.name}_{args.q}.pk"), "rb"))
    qt_table = pickle.load(open(os.path.join(ROOT, "code/repo/qt_table.pk"), "rb"))
    env = lmdb.open(args.lmdb, readonly=True, lock=False, readahead=False, meminit=False,
                    max_readers=64)
    mean = torch.tensor([0.485, 0.455, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def infer(i):
        with env.begin(write=False) as txn:
            imgbuf = txn.get(("image-%09d" % i).encode())
            lblbuf = txn.get(("label-%09d" % i).encode())
        im = Image.open(six.BytesIO(imgbuf))
        mask = (cv2.imdecode(np.frombuffer(lblbuf, dtype=np.uint8), 0) != 0)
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
        qt = torch.LongTensor(np.asarray(qt_table[int(qchain[-1])])).unsqueeze(0).unsqueeze(1).to(device)
        with torch.no_grad():
            prob = torch.softmax(model(x, d, qt), 1)[0, 1].cpu().numpy()
        return rgb, mask, prob, int(qchain[-1])

    results = []
    panels = []
    print(f"{'id':>6} {'type':>4} {'mask_px':>8} {'iou':>5} {'p_in':>6} {'p_out':>6} {'q':>3}")
    for r in picks:
        i = int(r["image_id"])
        rgb, mask, prob, ql = infer(i)
        p_in = float(prob[mask].mean()) if mask.any() else 0.0
        p_out = float(prob[~mask].mean())
        rec = {"id": i, "type": r["type"], "mask_px": int(r["mask_px"]),
               "iou": float(r["iou@0.5"]), "prob_in": round(p_in, 4),
               "prob_out": round(p_out, 4), "q_last": ql}
        results.append(rec)
        print(f"{i:>6} {r['type']:>4} {int(r['mask_px']):>8} {float(r['iou@0.5']):>5.2f} "
              f"{p_in:>6.3f} {p_out:>6.3f} {ql:>3}")
        panels.append((rgb, mask, prob, f"id={i} {r['type']} mask={r['mask_px']}px IoU={float(r['iou@0.5']):.2f}"))

    # 画图：每列一张图，上排原图+mask 轮廓，下排概率热图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(panels)
    fig, axes = plt.subplots(2, n, figsize=(3.1 * n, 6.2))
    for j, (rgb, mask, prob, title) in enumerate(panels):
        ys, xs = np.where(mask)
        if len(ys):
            y0, y1 = max(0, ys.min() - 30), min(mask.shape[0], ys.max() + 30)
            x0, x1 = max(0, xs.min() - 40), min(mask.shape[1], xs.max() + 40)
        else:
            y0, y1, x0, x1 = 0, mask.shape[0], 0, mask.shape[1]
        if y1 - y0 < 60:
            pad = (60 - (y1 - y0)) // 2
            y0, y1 = max(0, y0 - pad), min(mask.shape[0], y1 + pad)
        if x1 - x0 < 120:
            pad = (120 - (x1 - x0)) // 2
            x0, x1 = max(0, x0 - pad), min(mask.shape[1], x1 + pad)
        c_rgb = cv2.resize(rgb[y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        c_msk = cv2.resize(mask[y0:y1, x0:x1].astype(np.uint8), None, fx=3, fy=3,
                           interpolation=cv2.INTER_NEAREST).astype(bool)
        c_prb = cv2.resize(prob[y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_LINEAR)

        ax = axes[0, j]
        ax.imshow(c_rgb)
        cs, _ = cv2.findContours(c_msk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            ax.plot(c[:, 0, 0], c[:, 0, 1], color="red", lw=1.2)
        ax.set_title(title, fontsize=7)
        ax.axis("off")
        ax = axes[1, j]
        ax.imshow(c_rgb)
        ax.imshow(c_prb, cmap="jet", alpha=0.55, vmin=0, vmax=0.35)
        for c in cs:
            ax.plot(c[:, 0, 0], c[:, 0, 1], color="white", lw=0.8)
        ax.axis("off")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=130)
    with open(args.out_json, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[save] {args.out}\n[save] {args.out_json}")


if __name__ == "__main__":
    main()
