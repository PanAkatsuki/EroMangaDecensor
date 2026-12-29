# 本地模型与训练资料

EroMangaDecensor 在 `src/` 中随附五份 NumPy 数值权重。运行、测试和构建均无需训练样本，也无需在线服务。下表列出加载位置及训练脚本。

| 文件 | 用途 | 加载模块 | 训练脚本 |
| --- | --- | --- | --- |
| ranker.npz | 对候选色块进行初步评分 | bar_rank.py | training/train_bars.py |
| review.npz | 复核候选，减少误检 | bar_review.py | training/fit_review.py |
| strokes.npz | 辅助线稿调整 | strokes.py | training/fitnet.py |
| residual.npz | 辅助有边缘区域的局部修正 | recovery.py | training/residual_fit.py |
| texture.npz | 辅助纹理修正 | texture.py | training/texture_fit.py |

## 训练来源与可复现范围

- 选框的两个分类器使用人工审核的候选特征与标签。二次复核还使用了合成几何样例。发布包不带原图、用户标注、特征样本库和私有训练数据。可用自己的样本运行训练脚本，无法仅凭公开仓库精确复现这两个模型的原始训练过程。
- 三个局部修正模型采用程序生成的灰度几何样例训练。生成器及训练过程见 `training/`。这些模型用于校正在遮罩下仍有观测值的像素，完全不透明的区域可能缺少恢复所需的信息。
- 发布的权重是运行时参数。请勿把来源不明的模型直接替换进程序。验证发行包时可将下载文件的 SHA-256 与同版本校验清单比对。

## 使用自己的分类数据

在仓库根目录运行命令。输出路径须为未使用的新文件名。练习数据请放在仓库之外。

```powershell
python training/train_bars.py --samples ..\samples57.npz --out ..\new_ranker.npz
python training/fit_review.py ..\samples61.npz ..\new_review.npz
```

第一项输入含 N×57 的浮点矩阵 `features` 和 N 个二分类标签 `labels`。第二项输入含 N×61 的浮点矩阵 `features`、N 个二分类标签 `labels` 及 N 个非负权重 `weights`。训练与验证应使用互不重叠的页面，替换前请备份原权重。
