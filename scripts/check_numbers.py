#!/usr/bin/env python
"""数字一致性检查：关键数字必须出现在指定文件里；过期数字不许残留。

发现模式：数值写死在 md 里，源头在 JSON。改数据后重跑本脚本，对不上就报警。

用法：
  .venv/bin/python scripts/check_numbers.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (文件, 必须出现的片段, 说明)
MUST = [
    ("reports/report.md", "62.1%", "最弱层拦截率"),
    ("reports/report.md", "21.2%", "最弱层占比"),
    ("reports/report.md", "0.970", "像素级 AUC"),
    ("reports/report.md", "44.2%", "top10 漏检覆盖"),
    ("reports/report.md", "98.5%", "R4 规则漏检率"),
    ("reports/report.md", "0.72%", "篡改面积中位"),
    ("strategy_card.md", "0.588", "安全阈值"),
    ("strategy_card.md", "0.288", "平衡阈值"),
    ("strategy_card.md", "0.163", "体验阈值"),
    ("strategy_card.md", "98.5%", "R4 规则"),
    ("strategy_card.md", "44.2%", "top10 覆盖"),
    ("reports/feature_mining.md", "0.963", "路由模型 AUC"),
    ("reports/sample_curation.md", "44.2%", "capture rate"),
    ("docs/项目全记录.md", "62.1%", "最弱层拦截率"),
    ("docs/项目全记录.md", "0.970", "像素级 AUC"),
    ("docs/项目全记录.md", "44.2%", "top10 覆盖"),
    ("docs/读懂这个项目.md", "62.1%", "最弱层拦截率"),
    ("README.md", "0.970", "像素级 AUC"),
    ("README.md", "62.1%", "最弱层拦截率"),
    ("README.md", "34%", "q50 后拦截率"),
]

# 过期数字：出现即报警
STALE = [
    ("reports/report.md", "中位仅 1.4%", "旧面积统计（应为 0.72%）"),
    ("reports/report.md", "0.972", "旧 AUC（应为 0.970）"),
    ("reports/day4_blue_team.md", "74.0%", "旧鲁棒性基线（应为 87.0%）"),
]


def main():
    fails = []
    for path, token, desc in MUST:
        p = os.path.join(ROOT, path)
        if not os.path.exists(p):
            fails.append(f"缺失文件 {path}")
            continue
        if token not in open(p).read():
            fails.append(f"{path} 缺少「{token}」（{desc}）")
    for path, token, desc in STALE:
        p = os.path.join(ROOT, path)
        if os.path.exists(p) and token in open(p).read():
            fails.append(f"{path} 残留旧数字「{token}」（{desc}）")

    # 顺手打印源头 JSON 的关键值，便于人工对照
    print("== 源头数值 ==")
    for rel, keys in [
        ("reports/pixel_roc_2000.json", ["pixel_auc", "n_images"]),
        ("reports/sample_curation.json", ["difficulty_model_auc_cv"]),
        ("reports/feature_mining.json", ["base_miss_rate"]),
    ]:
        p = os.path.join(ROOT, rel)
        if os.path.exists(p):
            d = json.load(open(p))
            print(f"  {rel}: " + ", ".join(f"{k}={d.get(k)}" for k in keys))

    if fails:
        print("\n== 失败 ==")
        for f in fails:
            print("  ✗", f)
        sys.exit(1)
    print(f"\n✓ 全部通过（{len(MUST)} 项必检 + {len(STALE)} 项过期检查）")


if __name__ == "__main__":
    main()
