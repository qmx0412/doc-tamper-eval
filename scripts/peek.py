#!/usr/bin/env python
"""看一眼数据长什么样：LMDB（DocTamper）或图片目录（真实扫描件）。

用法：
  # DocTamper LMDB：随机 12 张，画 3×4 拼图
  .venv/bin/python scripts/peek.py --lmdb data/DocTamperV1-TestingSet \
      --types code/repo/tampering_types/DocTamperV1-TestingSet.pk \
      --n 12 --out reports/peek_testingset.png

  # 只看指定 id（逗号分隔），并输出单张大图
  .venv/bin/python scripts/peek.py --lmdb data/DocTamperV1-TestingSet --ids 0,1,2 --single 0 \
      --out reports/peek_ids.png

  # 真实扫描件目录
  .venv/bin/python scripts/peek.py --dir data/authentic/scanned/dataset \
      --n 12 --out reports/peek_authentic.png
"""
import argparse
import os
import pickle
import random

import cv2
import lmdb
import matplotlib
import numpy as np
import six
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_lmdb_item(env, i):
    with env.begin(write=False) as txn:
        imgbuf = txn.get(("image-%09d" % i).encode())
        lblbuf = txn.get(("label-%09d" % i).encode())
    if imgbuf is None:
        return None
    im = Image.open(six.BytesIO(imgbuf)).convert("RGB")
    mask = None
    if lblbuf is not None:
        mask = (cv2.imdecode(np.frombuffer(lblbuf, dtype=np.uint8), 0) != 0)
    return im, mask


def draw(ax, im, mask, title):
    ax.imshow(im)
    if mask is not None and mask.any():
        overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
        overlay[mask] = [1, 0, 0, 0.45]
        ax.imshow(overlay)
        # 画个轮廓更清楚
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        ax.imshow(im)
        for c in contours:
            ax.plot(c[:, 0, 0], c[:, 0, 1], color="red", lw=1.0)
        ax.imshow(overlay)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def grid(images, out, cols=4):
    n = len(images)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (im, mask, title) in zip(axes, images):
        draw(ax, im, mask, title)
    for ax in axes[len(images):]:
        ax.axis("off")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"[save] {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmdb")
    ap.add_argument("--dir")
    ap.add_argument("--types", default=None)
    ap.add_argument("--ids", default=None, help="逗号分隔的样本 id")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--single", type=int, default=None, help="额外输出这个 id 的单张大图")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.lmdb:
        env = lmdb.open(args.lmdb, readonly=True, lock=False, readahead=False,
                        meminit=False, max_readers=64)
        with env.begin(write=False) as txn:
            n = int(txn.get(b"num-samples"))
        types = {}
        if args.types and os.path.exists(args.types):
            types = pickle.load(open(args.types, "rb"))
        if args.ids:
            ids = [int(x) for x in args.ids.split(",")]
        else:
            random.seed(args.seed)
            ids = sorted(random.sample(range(n), min(args.n, n)))
        print(f"[lmdb] {args.lmdb}  num-samples={n}  展示 {len(ids)} 张")
        print(f"{'id':>6}  {'type':>4}  {'size':>9}  {'mask_px':>8}  {'mask%':>6}")
        cells = []
        for i in ids:
            item = load_lmdb_item(env, i)
            if item is None:
                print(f"{i:>6}  <missing>")
                continue
            im, mask = item
            npx = int(mask.sum()) if mask is not None else 0
            frac = npx / mask.size if mask is not None and mask.size else 0.0
            t = types.get(i, "NA")
            print(f"{i:>6}  {t:>4}  {im.size[0]}x{im.size[1]:<5}  {npx:>8}  {frac:>6.2%}")
            cells.append((im, mask, f"id={i} {t} mask={frac:.1%}"))
            if args.single is not None and i == args.single:
                fig, ax = plt.subplots(figsize=(6, 6))
                draw(ax, im, mask, f"id={i} {t}")
                fig.tight_layout()
                single = args.out.replace(".png", f"_single_{i}.png")
                fig.savefig(single, dpi=160)
                print(f"[save] {single}")
        grid(cells, args.out)

    elif args.dir:
        exts = (".jpg", ".jpeg", ".png")
        files = []
        for root, _, fs in os.walk(args.dir):
            files += [os.path.join(root, f) for f in fs if f.lower().endswith(exts)]
        files.sort()
        random.seed(args.seed)
        pick = random.sample(files, min(args.n, len(files)))
        print(f"[dir] {args.dir}  共 {len(files)} 张，展示 {len(pick)} 张")
        cells = []
        for p in pick:
            im = Image.open(p).convert("RGB")
            rel = os.path.relpath(p, args.dir)
            print(f"  {rel}  {im.size[0]}x{im.size[1]}")
            cells.append((im, None, rel))
        grid(cells, args.out)
    else:
        raise SystemExit("需要 --lmdb 或 --dir")


if __name__ == "__main__":
    main()
