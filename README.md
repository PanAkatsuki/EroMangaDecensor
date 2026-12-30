# EroMangaDecensor

English · [简体中文](README.zh-CN.md) · [日本語](README.ja.md)

**v2.0 · [Download for Windows x64](https://github.com/PanAkatsuki/EroMangaDecensor/releases/download/v2.0/EroMangaDecensor-v2.0-Windows-x64.zip) · Offline · [GPL-3.0-only](LICENSE)**

> [!IMPORTANT]
> EroMangaDecensor is designed for **semi-transparent black bars** commonly found in commercial manga. It works only where the underlying artwork is still visible. **It cannot restore artwork hidden by opaque black bars (common in doujinshi) or by mosaic pixelation.**
>
> The editor estimates the original pixel values from the image information that remains. Opaque bars replace the original pixels, and mosaic pixelation discards fine detail. Small models assist with [detection and local corrections](MODELS.md). The editor does not use generative AI to draw missing details.

Detect regions across a book, check the outlines against a live preview, then export the pages as PNG or lossless WebP.

**Choose one algorithm per book or box.** A fresh installation starts with **Flat**. For example, set a screentone book to **Halftone** and override just the boxes on a painted cover with **Color**.

## Before-and-after samples

**18+ · NSFW** — The external folder may contain explicit images.

[View samples on PikPak](https://mypikpak.com/s/VPA1Fzqxj813RanWuEyBcToXo2) · Access code `xjs5`

Open `EroMangaDecensor_Sample` to compare the screentone patterns and edges before and after restoration.

## Try one page

1. Extract `EroMangaDecensor-v2.0-Windows-x64.zip` and run `EroMangaDecensor-v2.0.exe`. Python and all six models are included. See [**Releases**](https://github.com/PanAkatsuki/EroMangaDecensor/releases) for published builds.
2. Press **Ctrl+O** to open an image. Choose the settings below. On a new installation the interface starts in English. The language menu offers English, Simplified Chinese and Japanese.
3. Press **A** to detect regions. Double-click a missed bar or press **N** to draw one. Fit the inner outline to the bar and use the outer outline to limit the repair area.
4. Hold **Space** to see the original. Check thin strokes, highlights and the edges of the bar at full size. Press **Ctrl+Shift+S** to export. **F1** shows shortcuts and license notices.

Select a box and press **Ctrl+D** or click **Duplicate**. Drag the selected copy into place. It keeps both outlines and manual settings. Automatic opacity is measured again at the new position. **Ctrl+Z** undoes the last edit.

| Page content | Algorithm | What to check |
| --- | --- | --- |
| Smooth gray fills and gradients | **Flat** | Faint lines, shadows and light backgrounds |
| Regular dots or screen lines | **Halftone** | Dot spacing and contrast across each edge |
| Full color or colored ink such as purple or orange | **Color** | Local hue, highlights and gradients |

Set **Book** first. In the **Box** menu, keep the book setting or select a specific algorithm. An explicit choice stays with that box when the default changes. Flat and Halftone check for extra darkening along individual segments of the inner contour. No separate border switch is needed. Inspect the detections before exporting, as artwork may be selected or a bar missed.

### Check automatic boxes

On monochrome pages, the detector checks the edges, ends and surrounding strokes of a possible bar. It rechecks weaker candidates and looks for clothing patterns and sound effects that resemble bars. Review the results before exporting. Double-clicking a missed bar still uses the manual picker.

**Clear all** next to **Pixel inspector** removes the active boxes on the current page. Pending suggestions stay available. **Ctrl+Z** restores the boxes in one step. After the empty page is saved, **Detect all** skips it. Press **A** to scan it again.

### Open earlier work

Open the original page and choose **Import marks** for a compatible annotation file. Check the matched page and outlines. Color boxes use Color. Monochrome boxes keep their Flat or Halftone choice. Older edge settings can inform the new automatic measurements. The restored pixels can differ from earlier versions. Export to a new folder to compare them.

## Process a book

Press **Ctrl+L** and choose the folder of original pages. **Detect all** scans only pages without saved or imported marks. It saves drafts without exporting images. Double-click a page to review it. Pending candidates stay out of the result until accepted. Select **Restore & export** when the drafts are ready.

Reopening or importing a page keeps its boxes. To try automatic detection with a separate library, run `Try-AutoSelect.cmd` in the extracted Windows folder. The script uses the same detector and keeps its own drafts between sessions. Start the EXE directly to return to your usual library.

| Output | What to keep |
| --- | --- |
| `Restored/` | Final pages in the original folder structure |
| `Previews/` and `PageData/` | Marked previews, masks and per-page records |
| `InputMarks/` and `History/` | Imported marks and previous results when available |
| `batch.json` and `report.csv` | Batch settings, progress and page status |

Keep the original pages and the entire output folder to resume or revise a batch. Originals are read-only. New output paths use English names in every language.

## Inspect a repair

Select a box and open **Pixel inspector**. Expand a stage to see its conditions, use the divider to compare both sides and click a pixel for its history. Measurements can run without changing any pixels. Check the final result at 100% zoom.

- **Flat** works best with smooth tones. Inspect smooth areas and lines crossing the outline.
- **Halftone** measures the local pattern. Compare dots along and across the edge. A weak grid can skip texture recovery while local edge checks still run. See [Halftone processing](docs/Halftone.md) and [Automatic edge measurement](docs/Bordered.md).
- **Color** checks hue and luminance separately. Look at **Gradient samples** and **Color edges** to check which sides supported the fit. The editor can check local chroma blur on a single-ink page and recover detail in lines crossing a halo.

## Limits and local data

Use material you have permission to process. Compression, overlapping lines and inaccurate outlines can leave artifacts. Color and flat-shaded pages may need more manual review.

Processing runs locally. Windows stores preferences under `%LOCALAPPDATA%\EroMangaDecensor`. The v2 annotation library is `%LOCALAPPDATA%\EroMangaDecensor\library-v2.sqlite3`. On first use, v2 looks for the v1 `library.sqlite3` in the same directory first and reads it to create a separate copy. The two libraries are independent. Edits made after migration stay in the version that saved them. Batch records can contain local paths. Keep them private.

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

[Windows releases](https://github.com/PanAkatsuki/EroMangaDecensor/releases)

Copyright © 2026 MangaDecensor contributors. EroMangaDecensor is released under the [GNU General Public License, version 3 only](LICENSE). This software comes without warranty. Third-party components retain their respective licenses.
