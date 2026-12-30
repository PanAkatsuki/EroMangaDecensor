# 本地模型与训练资料

EroMangaDecensor 在 `src/` 中随附六份 NumPy 数值权重。运行、测试和构建均无需训练样本，也无需在线服务。下表列出加载位置及训练脚本。

| 文件 | 用途 | 加载模块 | 训练脚本 |
| --- | --- | --- | --- |
| ranker.npz | 对候选色块进行初步评分 | bar_rank.py | training/train_bars.py |
| review.npz | 复核候选，减少误检 | bar_review.py | training/fit_review.py |
| context.npz | 黑白页复查已采用的框，找回低分候选 | bar_context.py | training/fit_context.py |
| strokes.npz | 辅助线稿调整 | strokes.py | training/fitnet.py |
| residual.npz | 辅助有边缘区域的局部修正 | recovery.py | training/residual_fit.py |
| texture.npz | 辅助纹理修正 | texture.py | training/texture_fit.py |

## 训练来源与可复现范围

- 初筛和候选复核模型使用人工审核的候选特征与标签。候选复核还使用了合成几何样例。
- 上下文复核模型把自动候选的数值特征与本机历史标注中的最终内框匹配，并加入合成几何样例训练。它检查边缘明暗变化、两端外侧的笔画和邻近框，用两组各 104 棵决策树分别评估已采用框是否可靠、低分候选是否值得找回。模型输入不包含书名、页码和绝对坐标。双击补框和导入的标注不经过这一步。
- 三个局部修正模型采用程序生成的灰度几何样例训练。生成器及训练过程见 `training/`。这些模型用于校正在遮罩下仍有观测值的像素，完全不透明的区域可能缺少恢复所需的信息。
- 发布的权重是运行时参数。请勿把来源不明的模型直接替换进程序。验证发行包时可将下载文件的 SHA-256 与同版本校验清单比对。

发布包不带原图、私人标注和特征样本库。可用自己的样本运行训练脚本，精确复现选框模型还需要原始训练特征。编辑器保存标注时不会自动训练模型。

## 使用自己的分类数据

在仓库根目录运行命令。输出路径须为未使用的新文件名。练习数据请放在仓库之外。

```powershell
python training/train_bars.py --samples ..\samples57.npz --out ..\new_ranker.npz
python training/fit_review.py ..\samples61.npz ..\new_review.npz
python training/collect_context.py .\BookA\batch.json .\BookB\batch.json --manual-only -o ..\samples.npz
python training/fit_context.py ..\samples.npz ..\new_context.npz
```

采集上下文样本时，选择已完成导出的批次，并保留原图。单本原图搬家后可加 `--source "D:\Originals\BookA"` 指定新位置。采集脚本核对原图与标注哈希并按原图去重，用最终内框校对候选。`--manual-only` 只选有人工操作或复核记录的页面，仍需确认标注是否准确。请另留整本漫画做验证。训练输出使用新文件，已有安装不会自动换模型。

训练脚本读取预先准备的 NumPy 数组，每行对应一个候选框。

| 脚本 | `features` 特征矩阵 | 长度为 N 的其他数组 |
| --- | --- | --- |
| `train_bars.py` | N × 57 | 二分类标签 `labels` |
| `fit_review.py` | N × 61 | 二分类标签 `labels`、非负权重 `weights` |
| `fit_context.py` | N × 113，由 `bar_context.descriptors` 提取 | `overlap`、`tier`、`quality` |

上下文模型的 `overlap` 是候选框与最匹配的最终内框的旋转交并比，无重叠时填 0。`tier` 记录原检测器的判断，0 为已采用、1 为待定、2 为补检候选。`quality` 是非负的页面权重。待定状态本身无法证明用户否决了该框。请纳入已复核的正负样本，按整本漫画划分训练集和验证集，剔除跨集重复页。替换前请备份原权重。
