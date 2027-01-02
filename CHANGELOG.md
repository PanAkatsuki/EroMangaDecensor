# Release notes

[简体中文](CHANGELOG.zh-CN.md) · [User guide](README.md)

## v3.1 — Narrow halftone strips

- When the normal phase filter cannot sample a complete inner row, the editor rechecks the measured period inside the strip. Pixels already corrected along the edge or on paper are excluded.
- A clear exterior pattern can guide a wider measurement inside the strip. The phase must agree in both directions and at both ends. This check does not expand the edited area.
- Open **Pixel inspector** and expand **Halftone texture** to see the recheck method and delayed changes. Flat and Color are unchanged.

## v3.0 — Flat restoration, pixel history and multi-box editing

- **Flat** follows narrow, rotated and irregular outlines to find bright fringes and dark seams. It compares proposed corrections for each pixel against local shading, noise and pen strokes. If the evidence is weak, it keeps the initial estimate.
- Automatic opacity now checks for clipped highlights and edge errors before applying a change. Manual opacity stays fixed.
- In **Pixel inspector**, open **Final quality check → Per-pixel selection** to see how many pixels had competing corrections. Click a pixel and open **Pixel history** to see the candidates, the chosen method and the reason.
- Select boxes with **Ctrl+click**, **Shift+click** or **Ctrl+A**. Move or delete them together, or change their algorithm and opacity. **Apply to page** copies the gold box’s settings without moving or reshaping any boxes. Automatic opacity is still measured separately for each box. **Ctrl+Z** undoes the entire edit.
- **Halftone** compares two independent estimates of the local screen pattern. **Color** samples the visible sections of edges clipped by the page boundary. Preview, inspection and export now use the same page renderer.
- The default profile shares the v2.0 annotation library. Existing boxes and manual settings carry over. Resuming a batch keeps completed pages and uses v3.0 for the remaining pages. Export the whole book to a new folder to compare results.

## v2.0 — Three restoration algorithms and smarter box detection

- Choose Flat, Halftone or Color for the book. Individual boxes can follow the book or keep a separate choice. Flat is the default on a fresh installation.
- Flat and Halftone measure additional darkening along the contour automatically. Halftone can lighten a dark seam and darken a bright seam within the same box.
- Color checks gradients on independent segments and can correct localized chroma blur on single-ink pages.
- Inspect a box in Pixel inspector. Measurements and accepted changes appear separately.
- On first use, v2 prioritizes the v1 `library.sqlite3` when creating `library-v2.sqlite3`. Later edits are independent.
- Import compatible earlier annotations, review the remapped choices and export PNG or lossless WebP to a separate folder for comparison. Existing results may differ from a new export.
- Set `--algorithm flat`, `--algorithm halftone` or `--algorithm color` on the command line. See [Build and CLI](BUILD.md).
- A new [context model](MODELS.md) checks monochrome candidates against nearby lines, edge transitions and neighboring boxes. It looks for false detections on fabric and lettering and gives weaker candidates another pass. Double-clicking to add a box still uses the manual picker.
- Use **Clear all** beside **Pixel inspector** to remove all active boxes from the current page. Pending suggestions remain available. **Ctrl+Z** restores the boxes together.
- **Detect all** skips saved and imported annotations, including pages saved with zero boxes. Press **A** to scan the current page explicitly.

## v1.1 — Color inspection and edge detail

- Duplicate a selection with **Ctrl+D**. The copy keeps both outlines and manual settings. Automatic opacity is measured again at the new position.
- Inspect color recovery in four stages. Compare the before and after views, highlight changed pixels or click a pixel to see its RGB history.
- Calibrate color locally on full-color pages, including those with screentones. The edge pass reduces halos and restores contrast in strokes crossing the boundary.
- Recover continuous line screens on uniform B&W halftone boxes. Improve edge balance and faint residue on light backgrounds.
- Resume older batches with their existing annotations. Completed pages stay unchanged until you export them again.

Review fine lines and color transitions at full size. A faint seam or softened edge can remain, especially where the source has lost color or shadow detail.

## v1.0 — First public release

This release focuses on **black-and-white screentone manga with translucent bars**. It carries forward the restoration pipeline from MangaDecensor v1.0.37 Preview under the EroMangaDecensor name.

- Measure dot spacing per selection and use phase-matched samples where reliable. Check narrow strips, paper residue and dark rims locally.
- Choose Uniform or Bordered independently of Halftone or Flat. Override the book settings for an individual box, including B&W or Color.
- Review the effect of each step in the pixel inspector for both B&W halftone modes.
- Detect a whole book, review saved drafts, then export PNG or lossless WebP. Resume unfinished batches from the output folder.
- Use English, Simplified Chinese or Japanese. New output directories use English names.
- Store preferences and drafts in a separate profile. A compatible earlier library can seed the profile without modifying the original.

### Known limits and next priority

Full opacity can remove detail permanently. Compressed originals and complex line work may show residual edges or irregular texture. Review color pages for tint shifts. Flat mode is available in v1.0. **The next priority is improving flat-shaded manga**, particularly smooth fills and transitions along the edges of a bar.
