#!/usr/bin/env python
"""阶段 A：策略生成与规则调优（面积分档阈值 vs 全局阈值）。

数据：outputs/pixel_hist_2000.npz（每张图的 pos/neg 概率直方图）+ scores.csv（质量分桶）
协议：70/30 切分；阈值只在训练集选，指标只在测试集报；差值给 bootstrap 95%CI。

用法：
  .venv/bin/python scripts/policy_optimizer.py \
      --npz outputs/pixel_hist_2000.npz --scores outputs/scores_testingset.csv \
      --out-json reports/policy_optimization.json --out-md reports/policy_optimization.md
"""
import argparse
import csv
import json
import os

import numpy as np

BUCKETS = [("tiny", 0.0, 0.003), ("small", 0.003, 0.01),
           ("medium", 0.01, 0.03), ("large", 0.03, 1.01)]
T_LO = 0.0975  # 转人工下界：沿用上一版三态口径


def area_bucket(frac):
    for name, lo, hi in BUCKETS:
        if lo <= frac < hi:
            return name
    return "large"


def cum(h):
    """h: (N,B) 直方图 -> (N,B) 累计，cum[i,k]=像素数(prob>=centers[k])"""
    return np.cumsum(h[:, ::-1], axis=1)[:, ::-1]


def pick_global(cp, cn, tp, tn, eps):
    """全局单阈值：满足 neg 比例 <= eps 的最小阈值下标（=最大召回）。"""
    fpr = cn.sum(0) / tn
    idx = np.where(fpr <= eps)[0]
    return int(idx[0]) if len(idx) else len(fpr) - 1


def pick_per_bucket(cp, cn, tp, tn, eps, n_bins):
    """贪心分配误拒预算：每步选当前边际增益（Δrecall/Δfpr）最高的 (bucket, 新阈值)。

    cp/cn: (B, n_bins) 每桶累计计数；n_bins 作为"高于最大概率"的哨兵。
    允许 cost=0 的步（高阈值段常常没有干净像素），否则会卡住不动。
    """
    nb = cp.shape[0]
    k = [n_bins] * nb
    budget = eps * tn
    used = 0.0

    def at(arr, b, idx):
        return 0.0 if idx >= n_bins else float(arr[b, idx])

    while True:
        best = None  # (ratio, b, kk, cost)
        for b in range(nb):
            for kk in range(0, k[b]):
                dpos = at(cp, b, kk) - at(cp, b, k[b])
                if dpos <= 0:
                    continue
                cost = max(0.0, at(cn, b, kk) - at(cn, b, k[b]))
                if cost > budget - used:
                    continue
                ratio = float("inf") if cost <= 0 else dpos / cost
                if best is None or ratio > best[0]:
                    best = (ratio, b, kk, cost)
        if best is None:
            break
        _, b, kk, cost = best
        k[b] = kk
        used += cost
    return k


def eval_strategy(hp, hn, centers, mask_bucket, k_per_bucket, t_lo):
    """返回 micro 指标 + 每图转人工面积。k_per_bucket: dict bucket->idx 或 int(global)。"""
    n = hp.shape[0]
    n_bins = hp.shape[1]
    cp, cn = cum(hp), cum(hn)
    pos_auto = np.zeros(n)
    neg_auto = np.zeros(n)
    gray = np.zeros(n)
    total = hp.sum(1) + hn.sum(1)
    i_lo = int(np.searchsorted(centers, t_lo))
    for i in range(n):
        b = mask_bucket[i]
        kb = k_per_bucket[b] if isinstance(k_per_bucket, dict) else k_per_bucket
        kb = min(max(kb, 0), n_bins - 1)
        pos_auto[i] = cp[i, kb]
        neg_auto[i] = cn[i, kb]
        lo = min(max(i_lo, kb), n_bins - 1)
        g = (cp[i, i_lo] - cp[i, kb]) + (cn[i, i_lo] - cn[i, kb])
        gray[i] = max(0.0, g)
    return {
        "pos_auto": pos_auto, "neg_auto": neg_auto,
        "gray": gray, "pos_all": hp.sum(1), "neg_all": hn.sum(1), "total": total,
    }


def metrics(r):
    return {
        "recall": float(r["pos_auto"].sum() / r["pos_all"].sum()),
        "clean_fpr": float(r["neg_auto"].sum() / r["neg_all"].sum()),
        "review_area_median": float(np.median(r["gray"] / r["total"])),
        "miss": float(1 - r["pos_auto"].sum() / r["pos_all"].sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--bootstrap", type=int, default=500)
    args = ap.parse_args()

    z = np.load(args.npz, allow_pickle=True)
    hp, hn, centers = z["hist_pos"], z["hist_neg"], z["centers"]
    meta = json.loads(str(z["meta"]))
    n, n_bins = hp.shape

    qmap = {}
    with open(args.scores) as f:
        for r in csv.DictReader(f):
            qmap[int(r["image_id"])] = r["quality_bucket"]

    frac = np.array([m["pos_px"] / (m["pos_px"] + m["neg_px"]) for m in meta])
    buckets = [area_bucket(x) for x in frac]
    quality = [qmap.get(m["i"], "NA") for m in meta]

    rng = np.random.RandomState(0)
    perm = rng.permutation(n)
    tr, te = perm[: int(0.7 * n)], perm[int(0.7 * n):]

    def agg(idx):
        d = {}
        for b, _, _ in BUCKETS:
            sel = [i for i in idx if buckets[i] == b]
            d[b] = (cum(hp[sel]), cum(hn[sel]), hp[sel].sum(), hn[sel].sum()) if sel else None
        return d

    tr_agg, te_agg = agg(tr), agg(te)
    names = [b for b, _, _ in BUCKETS]
    CP = np.stack([tr_agg[b][0].sum(0) if tr_agg[b] else np.zeros(n_bins) for b in names])
    CN = np.stack([tr_agg[b][1].sum(0) if tr_agg[b] else np.zeros(n_bins) for b in names])
    TP = sum(tr_agg[b][2] if tr_agg[b] else 0 for b in names)
    TN = sum(tr_agg[b][3] if tr_agg[b] else 0 for b in names)

    out = {"n": n, "n_train": len(tr), "n_test": len(te), "t_lo": T_LO,
           "bucket_counts": {b: int(sum(1 for x in buckets if x == b)) for b in names},
           "results": {}}

    for eps in (0.0005, 0.002, 0.005):
        kg = pick_global(CP, CN, TP, TN, eps)
        kp = pick_per_bucket(CP, CN, TP, TN, eps, n_bins)

        g_idx = {b: kg for b in names}
        p_idx = {b: kp[i] for i, b in enumerate(names)}

        r_g = metrics(eval_strategy(hp[te], hn[te], centers,
                                    [buckets[i] for i in te], g_idx, T_LO))
        r_p = metrics(eval_strategy(hp[te], hn[te], centers,
                                    [buckets[i] for i in te], p_idx, T_LO))

        # bootstrap：测试集按图重采样，算 recall 差值
        base_g = eval_strategy(hp[te], hn[te], centers, [buckets[i] for i in te], g_idx, T_LO)
        base_p = eval_strategy(hp[te], hn[te], centers, [buckets[i] for i in te], p_idx, T_LO)
        deltas = []
        rs = np.random.RandomState(1)
        m = len(te)
        for _ in range(args.bootstrap):
            idx = rs.randint(0, m, m)
            rg = base_g["pos_auto"][idx].sum() / base_g["pos_all"][idx].sum()
            rp = base_p["pos_auto"][idx].sum() / base_p["pos_all"][idx].sum()
            deltas.append(rp - rg)
        ci = [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]

        out["results"][f"eps={eps}"] = {
            "global": {**r_g, "threshold_idx": kg, "threshold": float(centers[min(kg, n_bins - 1)])},
            "per_bucket": {**r_p,
                           "thresholds": {b: float(centers[min(p_idx[b], n_bins - 1)]) for b in names}},
            "delta_recall": float(r_p["recall"] - r_g["recall"]),
            "delta_ci95": ci,
        }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    lines = ["# 策略优化：面积分档阈值 vs 全局阈值", "",
             f"样本 {n}（训练 {len(tr)} / 测试 {len(te)}），转人工下界 t_lo={T_LO}。", "",
             "| 干净误拒预算 | 方案 | 自动拦截 | 干净误拒 | 转人工面积(中位) | 召回差值 | 95%CI |",
             "|---|---|---|---|---|---|---|"]
    for key, r in out["results"].items():
        eps = key.split("=")[1]
        lines.append(f"| {eps} | 全局 | {r['global']['recall']:.1%} | {r['global']['clean_fpr']:.3%} | "
                     f"{r['global']['review_area_median']:.2%} | — | — |")
        lines.append(f"| {eps} | 面积分档 | {r['per_bucket']['recall']:.1%} | {r['per_bucket']['clean_fpr']:.3%} | "
                     f"{r['per_bucket']['review_area_median']:.2%} | {r['delta_recall']:+.1%} | "
                     f"[{r['delta_ci95'][0]:+.1%}, {r['delta_ci95'][1]:+.1%}] |")
    os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
    with open(args.out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[save] {args.out_json}\n[save] {args.out_md}")


if __name__ == "__main__":
    main()
