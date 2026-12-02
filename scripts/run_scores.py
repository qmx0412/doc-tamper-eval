#!/usr/bin/env python
"""DocTamper 批量打分：LMDB -> scores.csv（Day1 D1-5）。

特性：
  - 逐批追加写 raw CSV（中断不丢已完成部分）
  - --resume 跳过 raw 里已有的 image_id
  - 结束后按 lapvar 三分位回填 quality_bucket，输出最终 scores.csv
  - --finalize-only 只做回填（不跑模型）

用法：
  # 全量
  .venv/bin/python scripts/run_scores.py --lmdb data/DocTamperV1-TestingSet \
      --name DocTamperV1-TestingSet --types code/repo/tampering_types/DocTamperV1-TestingSet.pk \
      --limit 30000 --batch 8 --out outputs/scores_testingset.csv --resume
  # 只回填
  .venv/bin/python scripts/run_scores.py --finalize-only --out outputs/scores_testingset.csv
"""
import argparse
import csv
import os
import pickle
import sys
import tempfile
import time

import cv2
import lmdb
import numpy as np
import six
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "code", "repo", "models"))

RAW_COLS = ["image_id", "score_max", "score_mean", "score_p99", "top1pct_mean",
            "frac@0.3", "frac@0.5", "frac@0.7", "frac@0.9",
            "label", "mask_px", "tamper_type", "source", "W", "H", "lapvar", "q_last"]
FINAL_COLS = ["image_id", "score", "label", "tamper_type", "source", "quality_bucket",
              "score_max", "score_mean", "score_p99", "top1pct_mean",
              "frac@0.3", "frac@0.5", "frac@0.7", "frac@0.9",
              "mask_px", "W", "H", "lapvar", "q_last"]


def recompress_and_dct(im, qchain):
    """按 repo 的做法做多级 JPEG 重压缩，返回 (RGB array, DCT 系数)。"""
    import jpegio

    im = im.convert("L")
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=True) as tmp:
        for q in qchain:
            im.save(tmp, "JPEG", quality=int(q))
            im = Image.open(tmp)
        jpg = jpegio.read(tmp.name)
        dct = jpg.coef_arrays[0].copy()
        rgb = np.asarray(im.convert("RGB"))
    return rgb, dct


def finalize(raw_path, out_path):
    rows = list(csv.DictReader(open(raw_path)))
    if not rows:
        print("[finalize] raw 为空，跳过")
        return
    lap = np.array([float(r["lapvar"]) for r in rows])
    q1, q2 = np.quantile(lap, [1 / 3, 2 / 3])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FINAL_COLS)
        w.writeheader()
        for r in rows:
            r["quality_bucket"] = ("low" if float(r["lapvar"]) <= q1
                                   else ("mid" if float(r["lapvar"]) <= q2 else "high"))
            r["score"] = r["score_max"]
            w.writerow({k: r[k] for k in FINAL_COLS})
    print(f"[finalize] {out_path}  rows={len(rows)}  lapvar_q1={q1:.1f} q2={q2:.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmdb")
    ap.add_argument("--name", help="e.g. DocTamperV1-TestingSet")
    ap.add_argument("--types", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--q", type=int, default=75)
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--finalize-only", action="store_true")
    ap.add_argument("--flush-every", type=int, default=200)
    args = ap.parse_args()

    args.out = os.path.abspath(args.out)
    raw_path = args.out + ".raw.csv"

    if args.finalize_only:
        finalize(raw_path, args.out)
        return

    args.lmdb = os.path.abspath(args.lmdb)
    if args.types:
        args.types = os.path.abspath(args.types)

    from smoke_infer import build_model

    import torch

    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"
    model = build_model(device)

    env = lmdb.open(args.lmdb, readonly=True, lock=False, readahead=False, meminit=False,
                    max_readers=64)
    with env.begin(write=False) as txn:
        n = int(txn.get(b"num-samples"))
    limit = args.limit or (n - args.start)

    types = {}
    if args.types and os.path.exists(args.types):
        types = pickle.load(open(args.types, "rb"))
    record = pickle.load(open(os.path.join(ROOT, "code/repo/pks", f"{args.name}_{args.q}.pk"), "rb"))
    qt_table = pickle.load(open(os.path.join(ROOT, "code/repo/qt_table.pk"), "rb"))

    mean = torch.tensor([0.485, 0.455, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def load_one(i):
        with env.begin(write=False) as txn:
            imgbuf = txn.get(("image-%09d" % i).encode())
            lblbuf = txn.get(("label-%09d" % i).encode())
        im = Image.open(six.BytesIO(imgbuf))
        W, H = im.size
        gray = np.array(im.convert("L"), dtype=np.uint8)
        lapvar = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mask = (cv2.imdecode(np.frombuffer(lblbuf, dtype=np.uint8), 0) != 0)
        qchain = record[i]
        rgb, dct = recompress_and_dct(im, qchain)
        return {"i": i, "W": W, "H": H, "lapvar": lapvar, "q_last": int(qchain[-1]),
                "label": int(mask.any()), "mask_px": int(mask.sum()),
                "rgb": rgb, "dct": np.clip(np.abs(dct), 0, 20)}

    idxs = list(range(args.start, args.start + limit))[::max(1, args.stride)]
    done_ids = set()
    if args.resume and os.path.exists(raw_path):
        with open(raw_path) as f:
            done_ids = {int(r["image_id"]) for r in csv.DictReader(f)}
        before = len(idxs)
        idxs = [i for i in idxs if i not in done_ids]
        print(f"[resume] 已有 {len(done_ids)} 行，跳过 {before - len(idxs)} 张，剩 {len(idxs)}")

    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    new_file = not os.path.exists(raw_path) or os.path.getsize(raw_path) == 0
    fraw = open(raw_path, "a", newline="")
    writer = csv.DictWriter(fraw, fieldnames=RAW_COLS)
    if new_file:
        writer.writeheader()

    t_start = time.time()
    done = 0
    try:
        for b0 in range(0, len(idxs), args.batch):
            chunk = idxs[b0:b0 + args.batch]
            items = [load_one(i) for i in chunk]
            X = torch.from_numpy(np.stack([it["rgb"] for it in items]).transpose(0, 3, 1, 2)).float().to(device) / 255.0
            X = (X - mean) / std
            D = torch.from_numpy(np.stack([it["dct"] for it in items])).long().to(device)
            QT = torch.stack([torch.LongTensor(np.asarray(qt_table[it["q_last"]]))
                              for it in items]).unsqueeze(1).to(device)

            with torch.no_grad():
                prob = torch.softmax(model(X, D, QT), 1)[:, 1]
            flat = prob.flatten(1)
            mx = flat.max(1).values.cpu().numpy()
            mn = flat.mean(1).cpu().numpy()
            p99 = torch.quantile(flat.float().cpu(), 0.99, dim=1).numpy()
            fr = {t: (flat >= t).float().mean(1).cpu().numpy() for t in (0.3, 0.5, 0.7, 0.9)}
            top1 = torch.quantile(flat.float().cpu(), 0.99, dim=1)
            top1_mean = torch.stack([flat[i][flat[i] >= top1[i]].mean()
                                     for i in range(flat.shape[0])]).cpu().numpy()

            for j, it in enumerate(items):
                writer.writerow({
                    "image_id": it["i"],
                    "score_max": round(float(mx[j]), 6),
                    "score_mean": round(float(mn[j]), 6),
                    "score_p99": round(float(p99[j]), 6),
                    "top1pct_mean": round(float(top1_mean[j]), 6),
                    **{f"frac@{t}": round(float(fr[t][j]), 6) for t in fr},
                    "label": it["label"], "mask_px": it["mask_px"],
                    "tamper_type": types.get(it["i"], "NA") if types else "NA",
                    "source": args.name, "W": it["W"], "H": it["H"],
                    "lapvar": round(it["lapvar"], 2), "q_last": it["q_last"],
                })
            done += len(items)
            if done % args.flush_every < len(chunk):
                fraw.flush()
            el = time.time() - t_start
            if done % 40 == 0 or done == len(idxs):
                print(f"[{done}/{len(idxs)}] {done/el:.2f} img/s  eta {(len(idxs)-done)/(done/el)/60:.1f} min",
                      flush=True)
    finally:
        fraw.flush()
        fraw.close()

    finalize(raw_path, args.out)


if __name__ == "__main__":
    main()
