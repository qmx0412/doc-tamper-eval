<div align="center">
  <h1>DocTamper 篡改检测评测</h1>
  <h3>🔍 拍摄核验场景下的文档篡改检测评测与策略化</h3>
  <p><em>不训模型，只回答三个问题：它能信几分、边界在哪、怎么用</em></p>

  <img src="https://img.shields.io/badge/Python-3.9+-blue?style=flat&logo=python" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.6-red?style=flat&logo=pytorch" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Dataset-DocTamper%20CVPR2023-green?style=flat" alt="Dataset"/>
  <img src="https://img.shields.io/badge/License-非商用-lightgrey?style=flat" alt="License"/>
</div>

---

## 🎯 项目介绍

&emsp;&emsp;拍摄核验是风控里最常见的场景之一：用户按要求拍一张单据或证件上传，系统判断这张图可不可信。黑产最常用的手段之一是**改图**——把金额、日期、车牌号改掉再提交。现成的文档篡改检测模型能给出逐像素的篡改概率，但它到底能信几分、在什么条件下会失效，往往没人系统回答过。

&emsp;&emsp;这个项目用公开数据集 **DocTamper（CVPR 2023）** 把这件事测了一遍。和常见的"跑个模型看准确率"不同，它不训练模型，只做三件事：**把评测口径做扎实、把边界测出来、把结论变成可执行的策略**。你会看到一套完整的评测链路（分层、置信区间、像素级 ROC）、一次主动的蓝军测试（变种样本 + 后处理攻击），以及从评测结果推导出的策略卡（阈值配置与复核配额）。

## 📚 快速开始

| 我想 | 去哪 |
|---|---|
| 30 秒看结论 | 下面的[✨ 你将看到什么](#-你将看到什么) |
| 看完整报告（六节） | [reports/report.md](reports/report.md) |
| 看图和样例数据（不用跑代码） | [results/](results/) |
| 从零读懂（约 10 分钟） | [docs/读懂这个项目.md](docs/读懂这个项目.md) |
| 深挖每个决策怎么来的 | [docs/项目全记录.md](docs/项目全记录.md) |
| 业务版策略卡 | [strategy_card.md](strategy_card.md) |

## ✨ 你将看到什么

- 📊 **像素级评测**：AUC **0.970**（2,000 张抽样，6.48M 篡改像素 / 517.8M 干净像素）
- 🎯 **最弱层定位**：面积 <0.3% 的篡改，拦截率仅 **62.1%**，占全部样本 **21.2%**
- ⚖️ **三态配置**：自动拦截 **80.1%–90.8%**，对应干净像素误拒 **0.049%–0.517%**
- 🛡️ **蓝军测试**：二次压缩 q50 一次，图像级拦截率 **87% → 34%**
- 🔬 **失效归因**：430 张失败样本拆成"无响应 / 弱响应 / 定位偏差"三类
- 🚫 **跨域验证**：外部真实扫描件误报 **100%**，说明域偏移比模型能力更致命
- 📋 **策略化**：特征规则 + 难度抽样 + LLM 起草策略卡

<div align="center">
  <img src="results/roc_pixel.png" alt="pixel ROC" width="70%"/>
  <p><em>左：线性坐标，阴影面积 = AUC 0.970；右：log 坐标，用来看低误报区（面积不等于 AUC）</em></p>
</div>

## 📖 内容导航

| 模块 | 内容 | 入口 |
|---|---|---|
| 评测链路 | 全量打分、分层、Bootstrap CI | [reports/report.md](reports/report.md) |
| 像素级指标 | 拦截率/误拒率/IoU/三态 | [docs/项目全记录.md](docs/项目全记录.md) §7–8 |
| 失效分析 | 三类失败模式 + 典型样本 | [reports/failure_analysis.md](reports/failure_analysis.md) |
| 蓝军测试 | 域外变种 + 域内后处理扰动 | [reports/day4_blue_team.md](reports/day4_blue_team.md) |
| 策略化 | 分档阈值验证、特征挖掘、样本治理 | [docs/项目全记录.md](docs/项目全记录.md) §11–14 |
| 策略卡 | 三档阈值、复核路由、回滚条件 | [strategy_card.md](strategy_card.md) |
| 论文资料 | 原文翻译 + 结构笔记 | [papers/DocTamper_CVPR2023/](papers/DocTamper_CVPR2023/) |

## 💡 怎么读这个仓库

&emsp;&emsp;三种人三种读法：

- **快速了解**：读完「你将看到什么」+ [reports/report.md](reports/report.md) 即可，约 15 分钟；
- **想复现的工程师**：从 [README 的复现章节](#-复现) 开始，配合 [docs/项目全记录.md](docs/项目全记录.md) §4–6；
- **想学评测方法论**：直接看 [docs/项目全记录.md](docs/项目全记录.md) 的 §7（口径）、§8（结果）、§10（蓝军）。

&emsp;&emsp;需要说明的是：**项目的数据集没有真实文档**（三个子集全是篡改样本），所以图像级的误伤率算不出来。这不是遗漏，是数据本身的限制，报告里明确写了 NA 而不是编数字。也正因为如此，三态只能做到像素级——这一点在评审里反而是加分项，因为它说明方法的适用边界。

## 🧪 复现

```bash
# 1) 环境（Python 3.9+，Apple Silicon 可用 MPS）
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt

# 2) 数据：Kaggle 下载三个子集（约 6.8 GB），放进 data/
#    下载地址与注意事项见 docs/项目全记录.md §4

# 3) 权重：Kaggle 数据集 abhinavgugulothu/checkpoints → weights/

# 4) 单图冒烟
.venv/bin/python scripts/smoke_infer.py --image code/repo/stg/imgs/0.jpg

# 5) 全量打分（约 2.6 小时，支持中断续跑）
.venv/bin/python scripts/run_scores.py --lmdb data/DocTamperV1-TestingSet \
  --name DocTamperV1-TestingSet --types code/repo/tampering_types/DocTamperV1-TestingSet.pk \
  --limit 30000 --out outputs/scores_testingset.csv --resume
```

&emsp;&emsp;数据与权重**不入库**（体积大 + 数据集仅限非商用），需要用上面的方式自备；仓库里保留了 200 行样例数据（[results/scores_sample.csv](results/scores_sample.csv)）供直接查看。

## ⚠️ 已知限制

1. **没有真实样本**：图像级误伤率无分母，三态只能做到像素级；
2. **跨域失效**：外部真实扫描件当负样本实测 FPR 100%（重采样 + 域偏移）；
3. **只覆盖内容篡改**：翻拍、视频重放、套牌不在范围内；
4. **评测基于公开数据集**：与真实拍摄链路（设备、压缩、光照）不同，上线前需用域内数据重校准。

## 🤝 贡献与致谢

&emsp;&emsp;欢迎提 issue 或 PR：修正数字、补充实验、指出方法论上的漏洞都可以。如果这个仓库对你有帮助，点个 star 是最好的鼓励。

- 数据与模型：[DocTamper](https://github.com/qcf-568/DocTamper)（CVPR 2023，华南理工）
- 评测思路参考了图像篡改检测领域的通用做法（IoU / F-score / 像素级 ROC）
- 论文翻译与笔记见 [papers/](papers/)

## 📄 License

&emsp;&emsp;仓库内代码用于学习与研究；数据集与权重版权归原作者，**仅限非商用、不得再分发**。详见 [NOTICE.md](NOTICE.md)。
