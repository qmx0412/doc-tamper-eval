#!/usr/bin/env python
"""在已保存的像素直方图上重算三态策略（不重跑模型）。

三态定义（像素级）：
  PASS   p < t_low
  REVIEW t_low <= p < t_high   （人工复核区域）
  REJECT p >= t_high

选点逻辑：
  t_high 由「干净像素自动误拒率」预算决定（安全优先更严）
  t_low  由「每张图转人工面积」预算决定（在满足预算的前提下取最高阈值，
         使灰区尽量窄）
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-png", required=True)
    args = ap.parse_args()

    z = np.load(args.npz, allow_pickle=True)
    hist_pos, hist_neg = z["hist_pos"], z["hist_neg"]
    centers = z["centers"]
    meta = json.loads(str(z["meta"]))
    BINS = hist_pos.shape[1]

    tot_pos = hist_pos.sum(1)
    tot_neg = hist_neg.sum(1)
    cum_pos = np.cumsum(hist_pos[:, ::-1], axis=1)[:, ::-1]
    cum_neg = np.cumsum(hist_neg[:, ::-1], axis=1)[:, ::-1]
    allpix = tot_pos + tot_neg

    fpr = cum_neg.sum(0) / tot_neg.sum()
    tpr = cum_pos.sum(0) / tot_pos.sum()
    order = np.argsort(fpr)
    fpr_s, tpr_s, thr_s = fpr[order], tpr[order], centers[order]
    auc = float(np.trapz(tpr_s, fpr_s))

    def point_at(target):
        idx = min(int(np.searchsorted(fpr_s, target, side="right")), len(fpr_s) - 1)
        return float(thr_s[idx]), float(fpr_s[idx]), float(tpr_s[idx])

    def gray_stats(i_hi, i_lo):
        lo, hi = min(i_hi, i_lo), max(i_hi, i_lo)
        gray = (cum_neg[:, lo] - cum_neg[:, hi]) + (cum_pos[:, lo] - cum_pos[:, hi])
        frac = gray / allpix
        return float(np.median(frac)), float(np.percentile(frac, 90))

    def pick_low(thr_high, area_budget):
        """在 threshold < thr_high 的前提下，取使中位转人工面积 <= budget 的最高阈值。"""
        i_hi = int(np.clip(np.searchsorted(centers, thr_high), 0, BINS - 1))
        best = None
        # 从低阈值往高扫：转人工面积随阈值升高而减小，
        # 第一个满足预算的点就是"带宽最大且不超预算"的解
        for i in range(0, i_hi):
            med, p90 = gray_stats(i_hi, i)
            if med <= area_budget:
                best = (float(centers[i]), med, p90)
                break
        return best

    policies = {}
    for name, (fp_auto, area_budget) in {
        "安全优先": (0.0005, 0.02),
        "平衡": (0.002, 0.05),
        "体验优先": (0.005, 0.10),
    }.items():
        thr_hi, fpr_hi, tpr_hi = point_at(fp_auto)
        low = pick_low(thr_hi, area_budget)
        thr_lo = low[0] if low else 0.0
        i_hi = int(np.clip(np.searchsorted(centers, thr_hi), 0, BINS - 1))
        i_lo = int(np.clip(np.searchsorted(centers, thr_lo), 0, BINS - 1))
        med, p90 = gray_stats(i_hi, i_lo)
        policies[name] = {
            "reject_threshold": round(thr_hi, 4),
            "review_low_threshold": round(thr_lo, 4),
            "clean_auto_reject": round(fpr_hi, 6),
            "tamper_auto_reject": round(tpr_hi, 4),
            "review_area_median": round(med, 5),
            "review_area_p90": round(p90, 5),
        }

    curve = []
    for t in (0.0001, 0.0005, 0.001, 0.002, 0.005, 0.01):
        thr, fp, tp = point_at(t)
        curve.append({"target_clean_fp": t, "threshold": round(thr, 4),
                      "clean_fp": round(fp, 6), "tamper_recall": round(tp, 4)})

    result = {"n_images": len(meta), "n_pos_px": int(tot_pos.sum()), "n_neg_px": int(tot_neg.sum()),
              "pixel_auc": round(auc, 4), "curve": curve, "policies": policies}
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))

    # 左：线性坐标，阴影面积 = AUC（这才是 0.970 的来源）
    ax1.plot(fpr_s, tpr_s, lw=2, color="#1f77b4")
    ax1.fill_between(fpr_s, tpr_s, alpha=0.18, color="#1f77b4")
    ax1.plot([0, 1], [0, 1], "--", lw=1, color="gray", label="random (AUC=0.5)")
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1.02)
    ax1.set_xlabel("clean-pixel false positive rate")
    ax1.set_ylabel("tampered-pixel recall")
    ax1.set_title(f"Linear scale · shaded area = AUC {auc:.3f}")
    ax1.grid(alpha=0.3)

    # 右：log 坐标，看低误报区（面积不等于 AUC）
    ax2.plot(fpr_s, tpr_s, lw=2, color="#1f77b4", label=f"pixel ROC (AUC={auc:.3f})")
    ax2.set_xscale("log")
    ax2.set_xlim(1e-5, 1); ax2.set_ylim(0, 1.02)
    ax2.set_xlabel("clean-pixel false positive rate (log)")
    ax2.set_ylabel("tampered-pixel recall")
    ax2.set_title("Log scale · low-FPR region (area ≠ AUC)")
    ax2.grid(True, which="both", alpha=0.3)

    label_map = {"安全优先": "safe", "平衡": "balanced", "体验优先": "experience-first"}
    for name, v in policies.items():
        for ax in (ax1, ax2):
            ax.scatter([max(v["clean_auto_reject"], 1e-5)], [v["tamper_auto_reject"]],
                       s=45, label=label_map[name] if ax is ax2 else None, zorder=3)
    ax2.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out_png, dpi=140)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[save] {args.out_json}\n[save] {args.out_png}")


if __name__ == "__main__":
    main()
