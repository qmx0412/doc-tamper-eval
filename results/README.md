# 结果目录

不用跑代码，先看这里。

| 文件 | 内容 |
|---|---|
| `scores_sample.csv` | 全量 30,000 行打分结果的前 200 行（字段说明见下） |
| `roc_pixel.png` | 像素级 ROC，AUC **0.970**（2,000 张，6.48M 篡改像素 / 517.8M 干净像素） |
| `heatmap_type_area.png` | 类型 × 面积、质量 × 面积的拦截率热力图 |
| `failure_cases.png` | 10 个失败样本：上排原图+mask，下排模型概率图 |
| `blue_team_examples.png` | 蓝军变种：原图 vs 改后的图（擦字重绘 / 改数字） |
| `spotcheck.png` | 5 张抽查：分数方向是否正确 |

## scores_sample.csv 字段

| 字段 | 含义 |
|---|---|
| `image_id` | 样本序号（对应 LMDB key） |
| `score` | 图级主分（= `score_max`） |
| `label` | 1 = 篡改（本数据集全为 1） |
| `tamper_type` | CM / SP / GE |
| `quality_bucket` | 清晰度三分位：low / mid / high |
| `score_max` / `score_mean` / `score_p99` | 全图像素概率的统计量 |
| `top1pct_mean` | 最高 1% 像素的平均概率 |
| `frac@0.3` … `frac@0.9` | 概率 ≥ 阈值的像素占比（面积分数） |
| `mask_px` | 真值篡改像素数 |
| `W`, `H` | 尺寸（全 512×512） |
| `lapvar` | Laplacian 方差（清晰度） |
| `q_last` | 最后一跳压缩质量 |

> 全量CSV（30,000 行）在 `outputs/scores_testingset.csv`，需要先跑数据与推理才能生成。
