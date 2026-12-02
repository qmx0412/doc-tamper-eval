#!/usr/bin/env python
"""对普通图片目录打分（用于真实文档集的图像级误伤率估计）。

预处理：等比缩放 + 白底 letterbox 到 512×512 → 按 q 重存 JPEG → jpegio 取 DCT
（与 DocTamper 那侧的预处理保持一致，只是不重采样到裁切）。

用法：
  .venv/bin/python scripts/score_images.py --dir data/authentic/scanned/dataset \
     --per-cat 30 --out outputs/scores_authentic_300.csv
"""
import argparse
import csv
import os
import pickle
import sys
import tempfile
from glob import glob

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def letterbox(im, size=512):
    im = im.convert("RGB")
    w, h = im.size
    s = size / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    im = im.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--per-cat", type=int, default=30)
    ap.add_argument("--q", type=int, default=75)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--mode", default="letterbox", choices=["letterbox", "crop"],
                    help="crop=原分辨率随机 512 裁块（不缩放），用于判断是否尺度/重采样失配")
    args = ap.parse_args()

    args.dir = os.path.abspath(args.dir)
    args.out = os.path.abspath(args.out)

    import torch
    import jpegio
    from smoke_infer import build_model

    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"
    model = build_model(device)

    # 按子目录分层抽样
    cats = sorted(d for d in os.listdir(args.dir) if os.path.isdir(os.path.join(args.dir, d)))
    files = []
    rng = np.random.RandomState(0)
    if not cats:  # 扁平目录：当成单一类别
        cats = ["."]
    for c in cats:
        fs = sorted(glob(os.path.join(args.dir, c, "*.jpg")))
        if not fs:
            continue
        pick = rng.choice(len(fs), size=min(args.per_cat, len(fs)), replace=False)
        files += [(os.path.join(args.dir, c, fs[i]), c) for i in pick]
    print(f"[scan] {len(cats)} cats, {len(files)} images")

    qt_table = pickle.load(open(os.path.join(ROOT, "code/repo/qt_table.pk"), "rb"))
    qt = torch.LongTensor(np.asarray(qt_table[args.q])).unsqueeze(0).unsqueeze(1).to(device)
    mean = torch.tensor([0.485, 0.455, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    rows, t0 = [], None
    import time
    t0 = time.time()
    for b0 in range(0, len(files), args.batch):
        chunk = files[b0:b0 + args.batch]
        xs, ds = [], []
        for path, cat in chunk:
            src = Image.open(path).convert("RGB")
            if args.mode == "crop":
                w, h = src.size
                x0 = (w - args.size) // 2 if w >= args.size else 0
                y0 = (h - args.size) // 2 if h >= args.size else 0
                im = src.crop((x0, y0, x0 + min(args.size, w), y0 + min(args.size, h)))
                if im.size != (args.size, args.size):
                    im = letterbox(im, args.size)
            else:
                im = letterbox(src, args.size)
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=True) as tmp:
                im.save(tmp, "JPEG", quality=args.q)
                dct = jpegio.read(tmp.name).coef_arrays[0].copy()
                arr = np.asarray(im)
            xs.append(arr.transpose(2, 0, 1))
            ds.append(np.clip(np.abs(dct), 0, 20))
        X = torch.from_numpy(np.stack(xs)).float().to(device) / 255.0
        X = (X - mean) / std
        D = torch.from_numpy(np.stack(ds)).long().to(device)
        QT = qt.expand(len(chunk), -1, -1, -1)
        with torch.no_grad():
            prob = torch.softmax(model(X, D, QT), 1)[:, 1]
        flat = prob.flatten(1)
        mx = flat.max(1).values.cpu().numpy()
        mn = flat.mean(1).cpu().numpy()
        p99 = torch.quantile(flat.float().cpu(), 0.99, dim=1).numpy()
        fr = {t: (flat >= t).float().mean(1).cpu().numpy() for t in (0.3, 0.5, 0.7, 0.9)}
        top1 = torch.quantile(flat.float().cpu(), 0.99, dim=1)
        top1_mean = torch.stack([flat[i][flat[i] >= top1[i]].mean() for i in range(flat.shape[0])]).cpu().numpy()
        for j, (path, cat) in enumerate(chunk):
            rows.append({"image": os.path.relpath(path, args.dir), "category": cat,
                         "score_max": round(float(mx[j]), 6), "score_mean": round(float(mn[j]), 6),
                         "score_p99": round(float(p99[j]), 6),
                         "top1pct_mean": round(float(top1_mean[j]), 6),
                         **{f"frac@{t}": round(float(fr[t][j]), 6) for t in fr}})
        done = min(b0 + args.batch, len(files))
        if done % 40 == 0 or done == len(files):
            el = time.time() - t0
            print(f"[{done}/{len(files)}] {done/el:.2f} img/s", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[save] {args.out}")


if __name__ == "__main__":
    main()
