#!/usr/bin/env python
"""摸清 DocTamper LMDB 结构：样本数、图像尺寸、mask 是否有篡改、类型分布。

用法：
    .venv/bin/python scripts/inspect_lmdb.py --lmdb data/DocTamperV1-TestingSet \
        --types code/repo/tampering_types/DocTamperV1-TestingSet.pk \
        --out reports/inspect_testingset.json
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import cv2
import lmdb
import numpy as np
import six
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmdb", required=True, help="LMDB 目录（含 data.mdb）")
    ap.add_argument("--types", default=None, help="tampering_types/*.pk")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    env = lmdb.open(args.lmdb, readonly=True, lock=False, readahead=False, meminit=False,
                    max_readers=64)
    with env.begin(write=False) as txn:
        n = int(txn.get(b"num-samples"))
    print(f"[lmdb] {args.lmdb}  num-samples={n}")

    types = {}
    if args.types and os.path.exists(args.types):
        import pickle
        types = pickle.load(open(args.types, "rb"))
        print(f"[types] {len(types)} entries  {Counter(types.values())}")

    limit = args.limit or n
    sizes = Counter()
    tampered_by_type = defaultdict(int)
    authentic_by_type = defaultdict(int)
    mask_frac = []
    rows = []

    with env.begin(write=False) as txn:
        for i in range(limit):
            imgbuf = txn.get(("image-%09d" % i).encode())
            if imgbuf is None:
                print(f"[warn] missing image {i}")
                continue
            im = Image.open(six.BytesIO(imgbuf))
            W, H = im.size
            sizes[(W, H)] += 1
            lblbuf = txn.get(("label-%09d" % i).encode())
            mask = None
            if lblbuf is not None:
                mask = (cv2.imdecode(np.frombuffer(lblbuf, dtype=np.uint8), 0) != 0)
            else:
                print(f"[warn] missing label {i}")
            t = types.get(i, "NA") if types else "NA"
            npx = int(mask.sum()) if mask is not None else 0
            frac = npx / mask.size if mask is not None and mask.size else 0.0
            if npx > 0:
                tampered_by_type[t] += 1
                mask_frac.append(frac)
            else:
                authentic_by_type[t] += 1
            rows.append({"i": i, "W": W, "H": H, "type": t, "mask_px": npx,
                         "mask_frac": round(float(frac), 5)})

    summary = {
        "lmdb": args.lmdb,
        "num_samples": n,
        "checked": len(rows),
        "sizes": {f"{w}x{h}": c for (w, h), c in sizes.most_common()},
        "tampered_by_type": dict(tampered_by_type),
        "authentic_by_type": dict(authentic_by_type),
        "mask_frac_mean": round(float(np.mean(mask_frac)), 4) if mask_frac else None,
        "mask_frac_p10": round(float(np.percentile(mask_frac, 10)), 4) if mask_frac else None,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"summary": summary, "rows": rows}, f)
        print(f"[save] {args.out}")


if __name__ == "__main__":
    main()
