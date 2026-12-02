#!/usr/bin/env python
"""Day4 蓝军：从干净文档生成「变种篡改样本」（不做 OCR，用投影法找文本行）。

三种操作：
  erase_redraw  擦掉一段文字，用不同字体重绘（模拟换字体/改字）
  copy_paste    把一段文字块复制到同图另一处（模拟复制粘贴）
  digit_swap    只替换数字（在检测到的文本行里重绘数字）

输出：变种图 + manifest.jsonl（记录 base/op/bbox/font/q，供后续推理与归因）

用法：
  .venv/bin/python scripts/make_variants.py --input data/authentic/scanned/dataset \
      --out data/variants --n 60 --seed 0
"""
import argparse
import json
import os
import random
from glob import glob

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "/System/Library/Fonts/Supplemental/Georgia.ttf",
    "/System/Library/Fonts/PingFang.ttc",
]


def text_lines(gray):
    """返回 [(x0,y0,x1,y1)] 形式的文本行框（按行投影）。"""
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    proj = (bw > 0).sum(axis=1)
    H, W = gray.shape
    rows = proj > max(3, int(0.01 * W))
    lines, start = [], None
    for y, on in enumerate(rows):
        if on and start is None:
            start = y
        elif not on and start is not None:
            if 12 <= y - start <= 90:
                seg = bw[start:y]
                cols = (seg > 0).sum(axis=0) > 0
                xs = np.where(cols)[0]
                if len(xs) > 10:
                    lines.append((int(xs[0]), int(start), int(xs[-1]), int(y)))
            start = None
    return [b for b in lines if 12 <= b[3] - b[1] <= 90]


def paper_color(im_arr, box):
    x0, y0, x1, y1 = box
    patch = im_arr[max(0, y0 - 6):y0, x0:x1]
    if patch.size == 0:
        patch = im_arr
    return tuple(int(v) for v in np.median(patch.reshape(-1, patch.shape[-1]), axis=0))


def text_color(im_arr, box):
    x0, y0, x1, y1 = box
    patch = im_arr[y0:y1, x0:x1].reshape(-1, im_arr.shape[-1])
    lum = patch.mean(axis=1)
    dark = patch[lum < np.percentile(lum, 10)]
    return tuple(int(v) for v in np.median(dark, axis=0)) if len(dark) else (20, 20, 20)


def pick_font(height):
    path = random.choice([p for p in FONT_CANDIDATES if os.path.exists(p)])
    size = max(10, int(height * random.uniform(0.65, 0.95)))
    try:
        return ImageFont.truetype(path, size), path
    except Exception:
        return ImageFont.load_default(), "default"


def random_text(kind):
    if kind == "digit_swap":
        return "".join(random.choice("0123456789") for _ in range(random.randint(2, 6)))
    pool = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,-"
    return "".join(random.choice(pool) for _ in range(random.randint(4, 10)))


def make_one(path, out_dir, idx, op, base_dir):
    im = Image.open(path).convert("RGB")
    arr = np.array(im)
    gray = np.array(im.convert("L"))
    lines = text_lines(gray)
    if not lines:
        return None
    x0, y0, x1, y1 = random.choice(lines)
    h = max(8, y1 - y0)

    if op == "erase_redraw" or op == "digit_swap":
        # 擦掉整行，再按行高重绘（避免残留半截字）
        box = (x0, y0, x1, y1)
        d = ImageDraw.Draw(im)
        d.rectangle(box, fill=paper_color(arr, box))
        font, fpath = pick_font(h)
        col = text_color(arr, (x0, y0, x1, y1))
        # 用 1~3 个词填满这一行，宽度不够就停
        cx = box[0] + 2
        for _ in range(3):
            txt = random_text(op) if op == "digit_swap" else random_text(op) + " "
            tw = d.textlength(txt, font=font)
            if cx + tw > box[2] - 2:
                break
            d.text((cx, box[1] + int(h * 0.08)), txt, font=font, fill=col)
            cx += tw + max(4, int(h * 0.3))
    else:  # copy_paste
        w, hh = min(x1 - x0, max(40, int((x1 - x0) * random.uniform(0.2, 0.45)))), h
        sx = random.randint(x0, max(x0, x1 - w))
        patch = im.crop((sx, y0, sx + w, y0 + hh))
        tx = min(max(0, sx + random.randint(-120, 120)), im.width - w)
        ty = min(max(0, y0 + random.choice([-1, 1]) * random.randint(12, 60)), im.height - hh)
        if abs(tx - sx) < 10 and abs(ty - y0) < 10:
            ty = min(im.height - hh, y0 + 40)
        im.paste(patch, (tx, ty))
        box = (sx, y0, sx + w, y0 + hh)
        fpath = ""

    out_name = f"{op}_{idx:04d}.jpg"
    out_path = os.path.join(out_dir, out_name)
    im.save(out_path, "JPEG", quality=random.randint(85, 95))
    return {"file": out_name, "base": os.path.relpath(path, base_dir),
            "op": op, "bbox": [int(v) for v in box], "font": os.path.basename(fpath) if fpath else "",
            "size": list(im.size)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="干净图片目录（递归）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ops", default="erase_redraw,copy_paste,digit_swap")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    files = []
    for root, _, fs in os.walk(args.input):
        files += [os.path.join(root, f) for f in fs
                  if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    files.sort()
    if not files:
        raise SystemExit("没有找到图片")
    os.makedirs(args.out, exist_ok=True)

    ops = [o.strip() for o in args.ops.split(",") if o.strip()]
    manifest = []
    made = 0
    attempts = 0
    while made < args.n and attempts < args.n * 5:
        attempts += 1
        path = random.choice(files)
        op = random.choice(ops)
        try:
            rec = make_one(path, args.out, made, op, args.input)
        except Exception as e:
            print(f"[skip] {path}: {e}")
            continue
        if rec:
            manifest.append(rec)
            made += 1
            if made % 20 == 0:
                print(f"[{made}/{args.n}]")

    with open(os.path.join(args.out, "manifest.jsonl"), "w") as f:
        for r in manifest:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[done] {made} 张 -> {args.out}  manifest.jsonl")


if __name__ == "__main__":
    main()
