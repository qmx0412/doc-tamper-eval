#!/usr/bin/env python
"""阶段 D：策略卡生成器（LLM 起草 + 人工审核）。

读 A/B/C 三份结果 JSON → 组 prompt → 调 DeepSeek（OpenAI 兼容）→ 生成策略卡草案。

- key 从 ~/.config/doctamper/key 读，不入仓库、不打印
- 没有 key 时自动退化为模板模式

用法：
  .venv/bin/python scripts/strategy_copilot.py \
      --policy reports/policy_optimization.json \
      --features reports/feature_mining.json \
      --curation reports/sample_curation.json \
      --out strategy_card_draft.md
"""
import argparse
import json
import os
import sys

KEY_PATH = os.path.expanduser("~/.config/doctamper/key")
BASE_URL = "https://api.deepseek.com"
MODEL = "deepseek-flash"

SYSTEM = """你是一个风控策略工程师的写作助手。你的任务：把结构化的评测结果写成一份可直接评审的「策略卡草案」。

硬性要求：
1. 只能使用输入 JSON 里出现的数字，禁止编造或外推。
2. 每个规则/阈值都要带数字依据（覆盖率、漏检率、CI 等）。
3. 必须单独写一节「已知边界与风险」，列出：这是像素级口径不是图级、数据为公开数据集、无法估计图级误伤率。
4. 必须写「回滚条件」和「监控指标」，且指标要可计算。
5. 如果某个建议的收益很小（<1pp），要明确写「不建议做」，不要粉饰。
5.1 数字格式：百分比保留 1 位小数（如 62.1%），阈值保留 3 位小数（如 0.288），不要输出原始浮点长串。
5.2 每节先用一句话给结论，再放表格；表格每个不超过 10 行。
6. 输出中文 Markdown，六节：结论 / 阈值配置 / 可执行规则 / 复核路由 / 回滚与监控 / 已知边界。
7. 不要写「我们认为」「可能大概」这类空话；不确定的地方直接写「数据未覆盖」。"""


def load(paths):
    out = {}
    for p in paths:
        name = os.path.basename(p).replace(".json", "")
        out[name] = json.load(open(p))
    return out


def build_prompt(data):
    return ("以下是三个模块的输出 JSON。请据此写策略卡草案。\n\n"
            + "\n\n".join(f"### {k}\n```json\n{json.dumps(v, ensure_ascii=False)[:12000]}\n```"
                          for k, v in data.items()))


def call_llm(key, prompt, temperature=0.3):
    import requests
    r = requests.post(
        f"{BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": MODEL, "temperature": temperature,
              "messages": [{"role": "system", "content": SYSTEM},
                           {"role": "user", "content": prompt}]},
        timeout=180,
    )
    r.raise_for_status()
    j = r.json()
    return j["choices"][0]["message"]["content"], j.get("usage", {})


def template_mode(data):
    pol = data.get("policy_optimization", {})
    lines = ["# 策略卡草案（模板模式，未调用 LLM）", "", "## 1. 结论", ""]
    for k, v in (pol.get("results") or {}).items():
        lines.append(f"- {k}：面积分档比全局召回 {v['delta_recall']:+.1%}"
                     f"（95%CI {v['delta_ci95'][0]:+.1%} ~ {v['delta_ci95'][1]:+.1%}）")
    lines += ["", "## 6. 已知边界", "- 像素级口径，非整图通过/拒绝", "- 公开数据集，非业务数据"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--curation", required=True)
    ap.add_argument("--three-state", default=None, help="pixel_policy_2000.json（三档配置）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--temperature", type=float, default=0.3)
    args = ap.parse_args()

    paths = [args.policy, args.features, args.curation]
    if args.three_state and os.path.exists(args.three_state):
        paths.append(args.three_state)
    data = load(paths)
    key = open(KEY_PATH).read().strip() if os.path.exists(KEY_PATH) else None
    if not key:
        print("[warn] 没有 key，走模板模式", file=sys.stderr)
        text = template_mode(data)
    else:
        text, usage = call_llm(key, build_prompt(data), args.temperature)
        print(f"[llm] model={MODEL} usage={usage}", file=sys.stderr)

    with open(args.out, "w") as f:
        f.write(text if text.endswith("\n") else text + "\n")
    print(f"[save] {args.out}")


if __name__ == "__main__":
    main()
