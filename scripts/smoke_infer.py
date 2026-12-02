#!/usr/bin/env python
"""DocTamper 单图推理冒烟测试（Apple MPS / CPU）。

用途：验证「权重可加载 + 模型可在 MPS 上前向 + 单图能出分数」这条链路。
不依赖 LMDB 数据（Day1 的 inspect_lmdb 才需要数据）。

用法：
    .venv/bin/python scripts/smoke_infer.py --image code/repo/stg/imgs/0.jpg --device mps

输出：score 统计 + 一张热力图 PNG。
"""
import argparse
import json
import os
import sys
import time

import numpy as np

# dtd.py 里用相对路径 torch.load('vph_imagenet.pt')，必须在 weights/ 下构建
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, "code", "repo")
MODELS = os.path.join(REPO, "models")
WEIGHTS = os.path.join(ROOT, "weights")

# torch>=2.6 默认 weights_only=True，无法加载旧版整模块 pickle
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


def build_model(device: str):
    import torch
    import torch.nn as nn

    sys.path.insert(0, MODELS)
    os.chdir(WEIGHTS)  # vph_imagenet.pt / swin_imagenet.pt 是相对路径加载
    import dtd as D
    from dtd import seg_dtd

    # swin_imagenet.pt 是整模块 pickle，类定义在 __main__ 里，需注入命名空间
    sys.modules["__main__"].__dict__.update(
        {k: getattr(D, k) for k in dir(D) if not k.startswith("_")}
    )

    model = seg_dtd("", 2)
    # 旧版 torch 序列化的 GELU 缺 approximate 属性
    for mod in model.modules():
        if isinstance(mod, nn.GELU) and not hasattr(mod, "approximate"):
            mod.approximate = "none"

    ckpt = torch.load(os.path.join(WEIGHTS, "dtd_doctamper.pth"), map_location="cpu")
    sd = ckpt["state_dict"]
    sd = {k[len("module."):]: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=True)
    model.eval()

    # 训练时的 @autocast() 装饰器只包在 seg_dtd.forward 上，CUDA-only；
    # MPS 下直接调 model.model(...) 走 float32 前向
    return model.model.to(device)


def load_input(path: str, size: int, q: int):
    """读图 → 缩放到 size×size → 按质量 q 重存 JPEG → 取 DCT 系数。"""
    import tempfile

    import jpegio
    from PIL import Image

    im = Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=True) as tmp:
        im.save(tmp, "JPEG", quality=q)
        jpg = jpegio.read(tmp.name)
        dct = jpg.coef_arrays[0].copy()
    dct = np.clip(np.abs(dct), 0, 20)
    return im, dct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--q", type=int, default=75)
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    ap.add_argument("--out", default=None, help="热力图输出路径")
    ap.add_argument("--repeat", type=int, default=2, help="计时重复次数")
    args = ap.parse_args()

    import torch
    import pickle

    args.image = os.path.abspath(args.image)  # build_model 里会 chdir
    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"

    t0 = time.time()
    model = build_model(device)
    print(f"[build] {time.time() - t0:.1f}s  device={device}")

    im, dct = load_input(args.image, args.size, args.q)
    print(f"[input] {args.image} -> {im.size[0]}x{im.size[1]}  dct={dct.shape}")

    x = torch.from_numpy(
        np.asarray(im, dtype=np.float32) / 255.0
    ).permute(2, 0, 1).unsqueeze(0).to(device)
    mean = torch.tensor([0.485, 0.455, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    x = (x - mean) / std

    dct_t = torch.from_numpy(dct).long().unsqueeze(0).to(device)
    qtb = pickle.load(open(os.path.join(REPO, "qt_table.pk"), "rb"))[args.q]
    qt = torch.LongTensor(np.asarray(qtb)).unsqueeze(0).unsqueeze(1).to(device)

    times = []
    with torch.no_grad():
        for _ in range(args.repeat):
            t0 = time.time()
            out = model(x, dct_t, qt)
            if device == "mps":
                torch.mps.synchronize()
            times.append(time.time() - t0)
    prob = torch.softmax(out, 1)[0, 1]

    stats = {
        "device": device,
        "input": args.image,
        "q": args.q,
        "out_shape": list(out.shape),
        "score_max": float(prob.max()),
        "score_mean": float(prob.mean()),
        "score_p99": float(torch.quantile(prob.flatten().float(), 0.99)),
        "time_s": [round(t, 2) for t in times],
    }
    print("[result] " + json.dumps(stats, ensure_ascii=False))

    out_path = args.out or os.path.join(ROOT, "runs", "smoke_heatmap.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    import cv2

    hm = (prob.detach().cpu().numpy() * 255).astype(np.uint8)
    cv2.imwrite(out_path, cv2.applyColorMap(hm, cv2.COLORMAP_JET))
    print(f"[save] {out_path}")


if __name__ == "__main__":
    main()
