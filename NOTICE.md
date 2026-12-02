# NOTICE · 使用与许可

## 本仓库的代码

`scripts/` 下的脚本为本项目自写，可用于学习与研究。

## 上游代码

`code/repo/` 来自 [qcf-568/DocTamper](https://github.com/qcf-568/DocTamper)（CVPR 2023），
版权归原作者，遵循其仓库原有许可。

## 数据集与模型权重

- **数据**：DocTamper 数据集仅限**非商业用途**，且原始数据版权归各原始提供方。
  本仓库**不包含**任何数据集文件（见 `.gitignore` 的 `data/`），也不得再分发。
- **权重**：`dtd_doctamper.pth` / `swin_imagenet.pt` / `vph_imagenet.pt` 来自公开镜像，
  版权归原作者；本仓库不包含（见 `.gitignore` 的 `weights/`）。

## 引用

```bibtex
@inproceedings{qu2023towards,
  title={Towards Robust Tampered Text Detection in Document Image: New Dataset and New Solution},
  author={Qu, Chenfan and Liu, Chongyu and Liu, Yuliang and Chen, Xinhong and Peng, Dezhi and Guo, Fengjun and Jin, Lianwen},
  booktitle={CVPR},
  year={2023}
}
```
