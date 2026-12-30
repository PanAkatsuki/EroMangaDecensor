# EroMangaDecensor

[English](README.md) · 简体中文 · [日本語](README.ja.md)

**v1.1 · Windows x64 · 本地运行 · [GPL-3.0-only](LICENSE)**

EroMangaDecensor 用于减轻漫画页面上半透明色块的遮挡。你可以先给整本漫画自动标注，逐页检查选框和修复预览，确认后统一导出 PNG 或无损 WebP。

> **v1.1 重点优化黑白网点漫画。** 如果画面明暗由规则排列的小点组成，建议选择「黑白」和「网点」。程序会逐框测量网点间距，在纹理可靠的位置参考相同相位的像素恢复网点。**平涂模式已可用，下一阶段将重点优化平涂漫画。**

## 修复前后对比

**18+ · NSFW**　外部文件夹可能含有露骨的成人图片。

[在 PikPak 查看示例](https://mypikpak.com/s/VPA1Fzqxj813RanWuEyBcToXo2) · 提取码 `xjs5`

打开 `EroMangaDecensor_Sample` 文件夹，对比修复前后的网点排列与色块边缘。

## 先试一页

1. 在 GitHub 的 [**Releases → v1.1**](https://github.com/PanAkatsuki/EroMangaDecensor/releases/tag/v1.1) 下载 `EroMangaDecensor-v1.1-Windows-x64.zip`。解压后运行 `EroMangaDecensor-v1.1.exe`。程序已内置 Python 和五份模型权重。
2. 全新安装默认使用英文。点击顶部语言菜单选择「简体中文」，按提示重启。按 **Ctrl+O** 打开图片。
3. 参考下表选择模式，按 **A** 自动选框。漏检时可以双击色块，或按 **N** 手动画框。内框贴合色块，外框限定允许修复的范围。
4. 按住 **空格** 查看原图。检查线稿、白底和色块边缘。按 **Ctrl+Shift+S** 导出单页，按 **F1** 查看快捷键和许可声明。

选中一个框后按 **Ctrl+D** 或点击「复制框」，即可拖动自动选中的副本。副本保留内外框和手动设置，自动不透明度按新位置重新测量。按 **Ctrl+Z** 可撤销上一步操作。

| 画面特征 | 建议设置 |
| --- | --- |
| 色块下方或周围有重复的点阵 | 黑白、网点 |
| 色块边缘与内部深浅一致 | 无边缘 |
| 色块四周有明显加深的边 | 有边缘 |
| 大片纯色或平滑渐变，没有规则点阵 | 平涂 |
| 彩色页或紫色、橙色等单色印刷页 | 彩色，导出前检查局部色差 |

页面颜色、色块类型、恢复算法可以分别设置。先选整本默认值，再用「本框」旁的三个菜单单独覆盖。自动标注可能漏检或误选线稿，建议先复核再导出。

## 整本处理

按 **Ctrl+L** 选择原图目录，点击「批量自动标注」。这一步只保存选框草稿。双击页面逐页检查，待确认的候选框只有在采纳后才会参与修复。检查完毕后点击「批量修复并导出」。

| 输出内容 | 用途 |
| --- | --- |
| `Restored/` | 修复后的页面，保留原有子目录结构 |
| `Previews/`、`PageData/` | 标注预览、遮罩及每页的记录 |
| `InputMarks/`、`History/` | 有导入标注或历史结果时保存相应文件 |
| `batch.json`、`report.csv` | 批次设置、进度和每页处理状态 |

只想阅读时，打开 `Restored/` 即可。以后要继续编辑或恢复批次，请保留原图和整个输出目录。程序只读取原图，新批次各语言都使用英文目录名。

## 查看修复细节

选中彩色框或黑白网点框，打开「像素诊断」。彩色框显示测色与轮廓、彩色反算、局部校色、彩色边缘四个模块，黑白网点框显示七个模块。展开模块查看进入条件，拖动分隔线对比前后变化，单击像素查看 RGB 记录。只做测量的步骤不会修改像素。未检出可靠网点时，局部边缘检查仍有机会生效。

展开「彩色边缘」，对比「边缘亮暗带衔接」和「跨边细节恢复」。后者补回穿过边界的线条对比度。建议以 100% 缩放检查细线和明暗反差大的区域。

- [无边缘网点的 45 个步骤](docs/Halftone.zh-CN.md)涵盖同相位滤波、白底残留和局部深色边缘等处理。
- [有边缘网点的 33 个步骤](docs/Bordered.zh-CN.md)说明分区恢复和接缝修正。

## 能力边界与本地数据

请仅处理有权使用的图片。程序依靠半透明色块下仍然可见的信息估算原图。完全不透明的遮挡已丢失细节，无法可靠还原。压缩噪声、交叉线稿和选框偏差都可能留下痕迹。彩色和平涂页面建议逐页检查。

标注库和偏好设置保存在 `%LOCALAPPDATA%\EroMangaDecensor`。首次运行时可从兼容的 MangaDecensor 旧版标注库复制快照，优先读取 Preview 1.0.37，旧库保持不变。批次文件可能包含本机路径，请勿直接公开。

## 源码与许可

使用 Windows x64 和带 Tk 的 Python 3.12。在仓库根目录的 PowerShell 中运行

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/EroMangaDecensor.py
```

安装依赖后也可双击 `Start.cmd` 启动。

[使用指南](docs/Guide.zh-CN.txt) · [构建与测试](docs/Build.zh-CN.txt) · [模型与训练来源](MODELS.zh-CN.md) · [版本说明](CHANGELOG.zh-CN.md) · [参与贡献](CONTRIBUTING.zh-CN.md)

Copyright © 2026 MangaDecensor contributors。项目采用 [GNU GPL 第 3 版，仅此版本](LICENSE)，不提供担保。第三方组件保留各自许可，详见[第三方声明](ThirdPartyNotices.txt)、[OpenCV 许可](OpenCV-LICENSE.txt)和[相关声明](OpenCV-LICENSE-3RD-PARTY.txt)。
