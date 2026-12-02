#!/usr/bin/env python
"""Day4-C 域内鲁棒性：对篡改图做「后处理扰动」，看拦截率掉多少。

变换（模拟黑产拿到图之后再处理一遍）：
  none       基准（仍按 q90 重存一次，保证与其它组编码一致）
  jpeg50     二次压缩 q50
  scale50    缩到 0.5 倍再放大回 512
  blur       高斯模糊 r=2
  noise      加高斯噪声 sigma=8

用法：
  .venv/bin/python scripts/robustness.py --lmdb data/DocTamperV1-TestingSet \
      --name DocTamperV1-TestingSet --types code/repo/tampering_types/DocTamperV1-TestingSet.pk \
      --limit 30000 --stride 300 --out-json reports/robustness.json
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
from PIL import Image, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "code", "repo", "models"))


def apply(im, name):
    if name == "none":
        return im
    if name == "jpeg50":
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=True) as t:
            im.save(t, "JPEG", quality=50)
            out = Image.open(t).convert("RGB")
            out.load()
            return out
    if name == "scale50":
        w, h = im.size
        small = im.resize((max(1, w // 2), max(1, h // 2)), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)
    if name == "blur":
        return im.filter(ImageFilter.GaussianBlur(2))
    if name == "noise":
        a = np.asarray(im).astype(np.float32)
        a += np.random.normal(0, 8, a.shape)
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmdb", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--types", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stride", type=int, default=300)
    ap.add_argument("--q", type=int, default=75)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()

    args.lmdb = os.path.abspath(args.lmdb)
    args.out_json = os.path.abspath(args.out_json)
    args.out_md = os.path.abspath(args.out_md)
    if args.types:
        args.types = os.path.abspath(args.types)

    import torch
    import jpegio
    from smoke_infer import build_model

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = build_model(device)

    env = lmdb.open(args.lmdb, readonly=True, lock=False, readahead=False, meminit=False,
                    max_readers=64)
    with env.begin(write=False) as txn:
        n = int(txn.get(b"num-samples"))
    record = pickle.load(open(os.path.join(ROOT, "code/repo/pks", f"{args.name}_{args.q}.pk"), "rb"))
    qt_table = pickle.load(open(os.path.join(ROOT, "code/repo/qt_table.pk"), "rb"))
    mean = torch.tensor([0.485, 0.455, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    idxs = list(range(args.limit or n))[::max(1, args.stride)]
    transforms = ["none", "jpeg50", "scale50", "blur", "noise"]
    stats = {t: {"score": [], "img_hit": [], "px_recall": [], "iou": []} for t in transforms}
    np.random.seed(0)

    for k, i in enumerate(idxs):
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
            base = im_l.convert("RGB")
            base.load()
            # 基准组的 DCT/像素直接取自标准管线的最后一层 JPEG，
            # 不再额外重编码，保证与全量评测口径一致
            dct_base = jpegio.read(tmp.name).coef_arrays[0].copy()
            rgb_base = np.asarray(base)

        for t in transforms:
            if t == "none":
                rgb, dct = rgb_base, dct_base
            else:
                x = apply(base, t)
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=True) as tmp:
                    x.save(tmp, "JPEG", quality=90)
                    dct = jpegio.read(tmp.name).coef_arrays[0].copy()
                    rgb = np.asarray(Image.open(tmp).convert("RGB"))
            X = torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
            X = (X - mean) / std
            D = torch.from_numpy(np.clip(np.abs(dct), 0, 20)).long().unsqueeze(0).to(device)
            QT = torch.LongTensor(np.asarray(qt_table[int(qchain[-1])])).unsqueeze(0).unsqueeze(1).to(device)
            with torch.no_grad():
                prob = torch.softmax(model(X, D, QT), 1)[0, 1].cpu().numpy()
            pred = prob >= 0.5
            tp = int((pred & mask).sum())
            fp = int((pred & ~mask).sum())
            fn = int((~pred & mask).sum())
            stats[t]["score"].append(float(prob.max()))
            stats[t]["img_hit"].append(float(prob.max() >= 0.5))
            stats[t]["px_recall"].append(tp / max(1, int(mask.sum())))
            stats[t]["iou"].append(tp / max(1, tp + fp + fn))
        if (k + 1) % 10 == 0:
            print(f"[{k+1}/{len(idxs)}]", flush=True)

    out = {}
    for t, v in stats.items():
        out[t] = {"n": len(v["score"]),
                  "mean_score": round(float(np.mean(v["score"])), 4),
                  "img_recall": round(float(np.mean(v["img_hit"])), 4),
                  "px_recall": round(float(np.mean(v["px_recall"])), 4),
                  "iou": round(float(np.mean(v["iou"])), 4)}
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    lines = ["# 域内鲁棒性（后处理扰动）", "",
             f"样本 {len(idxs)} 张，阈值 0.5。", "",
             "| 扰动 | 平均 max 分 | 图像级拦截率 | 像素级召回 | IoU |", "|---|---|---|---|---|"]
    for t, v in out.items():
        lines.append(f"| {t} | {v['mean_score']:.3f} | {v['img_recall']:.1%} | {v['px_recall']:.1%} | {v['iou']:.3f} |")
    os.makedirs(os.path.dirname(args.out_md), exist_ok=True)
    with open(args.out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[save] {args.out_json}\n[save] {args.out_md}")


if __name__ == "__main__":
    main()
