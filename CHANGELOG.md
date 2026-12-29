# Release notes

[简体中文](CHANGELOG.zh-CN.md) · [User guide](README.md)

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
