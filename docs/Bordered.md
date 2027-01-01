# Automatic edge measurement

[English](Bordered.md) · [简体中文](Bordered.zh-CN.md) · [日本語](Bordered.ja.md)

Flat and Halftone share a contour check. Choose the algorithm according to the artwork. The editor estimates whether the edge of a translucent bar is darker than its interior and which sections need correction. A box imported from an older version can retain an edge hint. Current measurements determine where an adjustment is safe.

## How the check works

1. The inner outline supplies the position and direction of each side. The outer outline limits writes. Keep these outlines separate if the edge is soft.
2. The estimator compares samples across each segment with the transition expected from ordinary blur. It looks for additional attenuation along the real outline. A visible line alone does not establish that the bar has a dark rim.
3. Segments with too few reliable samples can stay unchanged. A dark band on one side does not require the opposite side to receive the same correction.
4. On [halftones](Halftone.md), aligned dots can reveal both a dark fringe outside and a bright fringe inside. The estimator can correct either direction. Without a reliable grid, local tone measurements can still help.

## How Flat chooses a correction

Flat measures the surrounding tone, noise and pen strokes. Several methods can propose a value for the same pixel using the same initial reconstruction. The quality check compares their fit to nearby tones and checks for strokes crossing the outline. It can choose one value or keep the initial reconstruction. Manual opacity stays fixed.

In **Pixel inspector**, select **All** and expand **Unified edge correction** to see which methods contributed. Under **Final quality check → Per-pixel selection**, the count for **Multiple** includes pixels with more than one proposal, even when the original value was kept. Click a pixel in the box and open **Pixel history** to see the proposals and decision. Check the final image for continuity where pen strokes cross the edge.

## Review a difficult selection

Open **Pixel inspector**, expand the edge steps and compare the highlighted area with the original and final images. A measurement can run without writing any pixels. Check the inner outline before changing opacity. A small displacement is especially visible on narrow boxes and near corners. Use a duplicate or a separate export to compare results. A fully opaque region contains no signal for this method to recover.
