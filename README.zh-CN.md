# EroMangaDecensor

[English](README.md) · 简体中文 · [日本語](README.ja.md)

**v2.0 · [下载 Windows x64 版](https://github.com/PanAkatsuki/EroMangaDecensor/releases/download/v2.0/EroMangaDecensor-v2.0-Windows-x64.zip) · 本地运行 · [GPL-3.0-only](LICENSE)**

> [!IMPORTANT]
> 本项目仅适用于商业漫画中常见的**半透明黑色色块**。如果透过色块还能看到原画的线条或网点，程序就可以尝试修复。**本项目无法修复同人志中常见的不透明黑色色块，也无法去除马赛克。**
>
> 修复算法依靠色块下保留的信息反算原始像素值。不透明黑色色块覆盖了原始像素，马赛克则丢失了局部细节。程序使用小型模型辅助[自动选框和局部修正](MODELS.zh-CN.md)，不会用生成式模型补画已经丢失的内容。

你可以先给整本漫画自动标注，逐页检查选框和修复预览，确认后统一导出 PNG 或无损 WebP。

**整本漫画可以选一种恢复算法，每个框也能单独指定。** 全新安装默认使用「平涂」。例如，正文以网点为主时，整本选「网点」，再将彩色封面上的框单独设为「彩色」。

## 修复前后对比

**18+ · NSFW**　外部文件夹可能含有露骨的成人图片。

[在 PikPak 查看示例](https://mypikpak.com/s/VPA1Fzqxj813RanWuEyBcToXo2) · 提取码 `xjs5`

打开 `EroMangaDecensor_Sample` 文件夹，对比修复前后的网点排列与色块边缘。

## 先试一页

1. 解压 `EroMangaDecensor-v2.0-Windows-x64.zip`，运行 `EroMangaDecensor-v2.0.exe`。程序已内置 Python 和六份模型权重。已发布版本可在 [**Releases**](https://github.com/PanAkatsuki/EroMangaDecensor/releases) 查看。
2. 全新安装默认使用英文。点击顶部语言菜单选择「简体中文」，按提示重启。按 **Ctrl+O** 打开图片。
3. 参考下表选择模式，按 **A** 自动选框。漏检时可以双击色块，或按 **N** 手动画框。内框贴合色块，外框限定允许修复的范围。
4. 按住 **空格** 查看原图。检查线稿、白底和色块边缘。按 **Ctrl+Shift+S** 导出单页，按 **F1** 查看快捷键和许可声明。

选中一个框后按 **Ctrl+D** 或点击「复制框」，即可拖动自动选中的副本。副本保留内外框和手动设置，自动不透明度按新位置重新测量。按 **Ctrl+Z** 可撤销上一步操作。

| 画面特征 | 恢复算法 | 重点检查 |
| --- | --- | --- |
| 纯灰面、平滑渐变 | 平涂 | 浅色背景、阴影和细线 |
| 规则点阵或线网 | 网点 | 跨越边缘的网点间距和反差 |
| 全彩或紫色、橙色等单色印刷 | 彩色 | 局部色差、高光和渐变 |

先选「整本默认」，再在「本框」菜单中选择跟随整本或单独指定一种算法。修改整本默认值时，单独指定的框会保留自己的算法。平涂和网点会沿内框轮廓分段检查边缘是否加深，无需手动判断色块类型。自动标注可能漏检或误选线稿，建议逐页复核。

### 检查自动选框

黑白页自动选框会检查色块两端、长边和周围的笔画，尝试排除衣物纹理和拟声字，并重新检查初筛分数偏低的候选。双击漏检处补框仍沿用手动选框逻辑。

点击右侧「像素诊断」旁的「清空本页」可一次移除当前页已采用的框，保留待定候选。按 **Ctrl+Z** 可一次恢复。保存为零框页后，「批量自动标注」会跳过该页。要重新检测这一页，按 **A**。

### 导入旧标注

打开原图，点击「导入标注」并选择兼容的标注文件。检查页码、内框和外框。原彩色框使用彩色算法，黑白框沿用原先的平涂或网点选择。旧版边缘设置可为自动测量提供参考。新版的修复结果可能与旧版不同，建议先导出到新目录进行对照。

## 整本处理

按 **Ctrl+L** 选择原图目录，点击「批量自动标注」。这一步只检测没有草稿或导入标注的页面，保存选框草稿。双击页面逐页检查，待确认的候选框只有在采纳后才会参与修复。检查完毕后点击「批量修复并导出」。

重新打开或导入旧标注会保留已有选框。想用独立标注库测试自动选框，可以在解压后的 Windows 文件夹中运行 `Try-AutoSelect.cmd`。它使用相同的检测模型，试用草稿会单独保存。直接运行 EXE 即可回到常用标注库。

| 输出内容 | 用途 |
| --- | --- |
| `Restored/` | 修复后的页面，保留原有子目录结构 |
| `Previews/`、`PageData/` | 标注预览、遮罩及每页的记录 |
| `InputMarks/`、`History/` | 有导入标注或历史结果时保存相应文件 |
| `batch.json`、`report.csv` | 批次设置、进度和每页处理状态 |

只想阅读时，打开 `Restored/` 即可。以后要继续编辑或恢复批次，请保留原图和整个输出目录。程序只读取原图，新批次各语言都使用英文目录名。

## 查看修复细节

选中一个框并打开「像素诊断」。展开模块可查看进入条件，拖动分隔线可对比前后变化，单击像素可查看记录。分析步骤可能只测量而不改动像素。建议以 100% 缩放检查结果。

- 选择**平涂**时，检查渐变区的亮度和穿过边界的线稿。
- 选择**网点**时，检查网点在边缘两侧的连续性。未确认可靠网点时，仍可独立检查局部边缘。详见[网点处理流程](docs/Halftone.zh-CN.md)和[自动边缘测量](docs/Bordered.zh-CN.md)。
- 选择**彩色**时，查看「渐变测色」和「彩色边缘」，确认哪些边提供了有效参照。程序可在单色印刷页检查局部色度模糊，并尝试保留跨过亮暗带的细线。

## 能力边界与本地数据

请仅处理有权使用的图片。压缩噪声、交叉线稿和选框偏差都可能留下痕迹。彩色和平涂页面建议逐页检查。

偏好设置保存在 `%LOCALAPPDATA%\EroMangaDecensor`，新版标注库位于 `%LOCALAPPDATA%\EroMangaDecensor\library-v2.sqlite3`。首次运行 v2 时，程序优先以只读方式从同目录的 v1 标注库 `library.sqlite3` 复制数据。两个库之后各自独立，在其中一个版本编辑的内容不会自动同步到另一个版本。批次文件可能包含本机路径，请勿直接公开。

## 源码与许可

使用 Windows x64 和带 Tk 的 Python 3.12。在仓库根目录的 PowerShell 中运行

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/EroMangaDecensor.py
```

安装依赖后也可双击 `Start.cmd` 启动。

[使用指南](docs/Guide.zh-CN.txt) · [构建与测试](docs/Build.zh-CN.txt) · [模型与训练来源](MODELS.zh-CN.md) · [版本说明](CHANGELOG.zh-CN.md) · [参与贡献](CONTRIBUTING.zh-CN.md)

[Windows 发布版本](https://github.com/PanAkatsuki/EroMangaDecensor/releases)

Copyright © 2026 MangaDecensor contributors。项目采用 [GNU GPL 第 3 版，仅此版本](LICENSE)，不提供担保。第三方组件保留各自许可，详见[第三方声明](ThirdPartyNotices.txt)、[OpenCV 许可](OpenCV-LICENSE.txt)和[相关声明](OpenCV-LICENSE-3RD-PARTY.txt)。
