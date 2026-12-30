# Release notes

[简体中文](CHANGELOG.zh-CN.md) · [User guide](README.md)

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
