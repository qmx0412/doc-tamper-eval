#!/usr/bin/env python
"""导出一个样本的「原图 + 标注 mask」，方便直接用图片浏览器看。

用法：
  .venv/bin/python scripts/export_sample.py --lmdb data/DocTamperV1-TestingSet \
      --types code/repo/tampering_types/DocTamperV1-TestingSet.pk --id 13781 \
      --out-dir outputs/samples
"""
import argparse
import json
import os
import pickle

import cv2
import lmdb
import numpy as np
import six
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmdb", required=True)
    ap.add_argument("--types", default=None)
    ap.add_argument("--id", type=int, required=True)
    ap.add_argument("--out-dir", default="outputs/samples")
    args = ap.parse_args()

    env = lmdb.open(args.lmdb, readonly=True, lock=False, readahead=False, meminit=False, max_readers=16)
    with env.begin(write=False) as txn:
        imgbuf = txn.get(("image-%09d" % args.id).encode())
        lblbuf = txn.get(("label-%09d" % args.id).encode())
    if imgbuf is None:
        raise SystemExit(f"id={args.id} 不存在")

    d = os.path.join(args.out_dir, f"id_{args.id:06d}")
    os.makedirs(d, exist_ok=True)

    # 原图：LMDB 里存的就是 JPEG 字节，直接落盘
    with open(os.path.join(d, "image.jpg"), "wb") as f:
        f.write(imgbuf)

    # 标注：LMDB 里存的是 mask 的 PNG 字节
    with open(os.path.join(d, "mask_raw.png"), "wb") as f:
        f.write(lblbuf)
    mask = cv2.imdecode(np.frombuffer(lblbuf, dtype=np.uint8), 0)
    binary = (mask != 0).astype(np.uint8) * 255
    cv2.imwrite(os.path.join(d, "mask_binary.png"), binary)

    # 叠加图：红色半透明
    im = np.array(Image.open(os.path.join(d, "image.jpg")).convert("RGB"))
    ov = im.copy()
    ov[binary > 0] = (0.4 * ov[binary > 0] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
    Image.fromarray(ov).save(os.path.join(d, "overlay.png"))

    t = "NA"
    if args.types and os.path.exists(args.types):
        t = pickle.load(open(args.types, "rb")).get(args.id, "NA")
    meta = {"id": args.id, "type": t, "size": im.shape[:2],
            "mask_px": int((binary > 0).sum()),
            "mask_frac": round(float((binary > 0).mean()), 6)}
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False))
    print(f"[save] {os.path.abspath(d)}")


if __name__ == "__main__":
    main()
