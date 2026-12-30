# EroMangaDecensor

English · [简体中文](README.zh-CN.md) · [日本語](README.ja.md)

**v1.1 · Windows x64 · Offline · [GPL-3.0-only](LICENSE)**

EroMangaDecensor is a desktop editor for reducing translucent bars on manga pages. Detect regions across a book, check the outlines against a live preview, then export the pages as PNG or lossless WebP.

> **v1.1 focuses on black-and-white screentone manga.** Select **B&W** and **Halftone** for regularly spaced dots. The editor measures the dot pattern around each selection and uses matching points to recover texture where the signal is reliable. **Flat** is available for smooth shading. Improving flat-shaded manga is the next development priority.

## Before-and-after samples

**18+ · NSFW** — The external folder may contain explicit images.

[View samples on PikPak](https://mypikpak.com/s/VPA1Fzqxj813RanWuEyBcToXo2) · Access code `xjs5`

Open `EroMangaDecensor_Sample` to compare the screentone patterns and edges before and after restoration.

## Try one page

1. From [**Releases → v1.1**](https://github.com/PanAkatsuki/EroMangaDecensor/releases/tag/v1.1), download `EroMangaDecensor-v1.1-Windows-x64.zip`. Extract the folder and run `EroMangaDecensor-v1.1.exe`. Python and all five model files are included.
2. Press **Ctrl+O** to open an image. Choose the settings below. On a new installation the interface starts in English. The language menu offers English, Simplified Chinese and Japanese.
3. Press **A** to detect regions. Double-click a missed bar or press **N** to draw one. Fit the inner outline to the bar and use the outer outline to limit the repair area.
4. Hold **Space** to see the original. Check thin strokes, highlights and the edges of the bar at full size. Press **Ctrl+Shift+S** to export. **F1** shows shortcuts and license notices.

Select a box and press **Ctrl+D** or click **Duplicate**. Drag the selected copy into place. It keeps both outlines and manual settings. Automatic opacity is measured again at the new position. **Ctrl+Z** undoes the last edit.

| What you see | Start with |
| --- | --- |
| A regular dot pattern under or beside a bar | **B&W → Halftone** |
| A bar with even opacity | **Uniform** |
| A bar with a distinctly darker rim | **Bordered** |
| Solid fills or smooth gradients without dots | **Flat** |
| Color artwork or a page printed in a colored ink | **Color**. Check the preview for tint shifts. |

Palette, bar type and restoration mode are separate settings. Set book defaults first, then override any of them beside **Box** for an individual selection. Automatic detection can miss bars or select artwork, so review each page before a full export.

## Process a book

Press **Ctrl+L** and choose the folder of original pages. **Detect all** saves draft annotations without exporting images. Double-click a page to review it. Pending candidates stay out of the result until accepted. Select **Restore & export** when the drafts are ready.

| Output | What to keep |
| --- | --- |
| `Restored/` | Final pages in the original folder structure |
| `Previews/` and `PageData/` | Marked previews, masks and per-page records |
| `InputMarks/` and `History/` | Imported marks and previous results when available |
| `batch.json` and `report.csv` | Batch settings, progress and page status |

Keep the original pages and the entire output folder to resume or revise a batch. Originals are read-only. New output paths use English names in every language.

## Inspect a repair

Select a color or B&W halftone box and open **Pixel inspector**. Color boxes show four stages covering measurement, recovery, local color correction and edges. B&W halftones show seven stages. Expand a stage to see its conditions, drag the divider to compare results or click a pixel to see its RGB history. Measurements alone do not change pixels. If no reliable dot grid is found, local edge checks can still run.

In **Color edges**, compare **Halo correction** with **Crossing detail**. The second step restores lost contrast in lines that cross the mask. Check thin strokes and high-contrast transitions at 100% zoom.

- [Uniform halftones](docs/Halftone.md) explains the 45 steps, including phase filtering, paper checks and local dark rim detection.
- [Bordered halftones](docs/Bordered.md) describes the 33 steps for a bar with a darker rim.

## Limits and local data

Use material you have permission to process. The editor estimates what remains visible through a translucent bar. A fully opaque bar destroys information that this process cannot recover. Compression, overlapping lines and inaccurate outlines can leave artifacts. Color and flat-shaded pages may need more manual review.

Processing runs locally. On Windows, preferences and the annotation library live in `%LOCALAPPDATA%\EroMangaDecensor`. On first use the application can copy a compatible MangaDecensor library, preferring Preview 1.0.37. It leaves the earlier library intact. Batch records can contain local paths. Keep them private.

## Run from source

Use **64-bit Python 3.12 with Tk** on Windows. In PowerShell at the repository root, run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/EroMangaDecensor.py
```

After installation, `Start.cmd` also launches the editor. See [build, checks and command-line examples](BUILD.md) and [model provenance and retraining limits](MODELS.md).

## Development and license

[Release notes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Third-party notices](ThirdPartyNotices.txt) · [OpenCV license](OpenCV-LICENSE.txt) · [OpenCV notices](OpenCV-LICENSE-3RD-PARTY.txt)

Copyright © 2026 MangaDecensor contributors. EroMangaDecensor is released under the [GNU General Public License, version 3 only](LICENSE). This software comes without warranty. Third-party components retain their respective licenses.
