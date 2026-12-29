# 33 steps for bordered halftones

Pixel inspector now supports both B&W halftone block types. Bordered boxes have 33 steps in seven stages. Open Local reconstruction → Seam correction or Detail and cleanup → Local halo. Drag the divider to compare the two sides and click a pixel to see its history. Selected steps count changes within 3 px of a rectangular inner contour in the box’s own top, right, bottom and left order. Each corner pixel belongs to its nearest side.

Eligible boxes can use zoned recovery without a primary grid. Halftone filtering is checked separately. Foreground checks change eligibility only. Counts include only pixels owned by the box, while candidate totals describe internal analysis. Stage totals show net changes and may overlap. Timeline follows actual writes.

## Exposure and profile

Estimate transmission, offset, tilt and blur along each edge.

| Step | Entry condition | Method |
|---|---|---|
| Edge metering | Standard-size box | Estimate opacity from stable samples across edges. |
| Peer exposure | Similar, well-sampled readings of this type | Use a weighted median, which can include this box. Manual opacity takes priority. |
| Fit four edges | Zones and blending enabled, non-classic mode, automatic opacity or manual opacity ≥ 18% | Show offset and blur in pixels in top, right, bottom, left order. |
| Small-box exposure | No reliable prior, short side ≥ 4 px, long side ≤ 16 px, ratio ≤ 3 | Compare core and exterior brightness percentiles. |
| Narrow-box metering | Outside small-box limits, missing samples, no grid or weak fit, rectangle 6.5–16 px wide, ratio ≥ 1.6 | Raise exposure only on mixed paper with two matching edges and highlight headroom. |

## Screen and foreground

Measure the period, local texture and foreground protection without editing pixels.

| Step | Entry condition | Method |
|---|---|---|
| Screen detection | Halftone on a standard box | Measure the pitch and both screen directions in the source. |
| Foreground check | Valid profile and primary grid | Release bright peaks consistent with the grid for later processing. This check changes eligibility only. |
| Local screen detection | Regular box with positive opacity | Find local pitches even if full-box detection failed. |

## Inversion and zones

Invert brightness first. Without a primary grid, process the rim, interior and strokes separately.

| Step | Entry condition | Method |
|---|---|---|
| Opacity inversion | Regular box or tiled rectangle | Invert opacity and soft coverage. Manual values take priority. |
| Rim and interior | Zones enabled without a primary grid | Estimate the rim and interior separately while protecting foreground marks. |
| Blend zones | Zoned pass with positive blend strength | Blend the zoned result with nearby tone estimates. |
| Stroke adjustment | Zone details available and stroke strength positive | Check continuity of strokes crossing the block. |
| Blend strength | Zone blending ran | Apply the blend fraction and coverage to the base result. |

## Local reconstruction

Blend local predictions, preserve foreground marks, then match the backing on both sides.

| Step | Entry condition | Method |
|---|---|---|
| Local blend | A valid edge profile | Blend predicted or smoothed tones by distance and structure strength. |
| Foreground guard | A valid edge profile | Restore reliable foreground marks to the input. Highlights show actual changes only. |
| Seam correction | A valid edge profile | Match the two sides where the backing is continuous and strokes are unlikely. |

## Detail and cleanup

Check strokes, halos and repeated dark bands, then apply the selected strengths.

| Step | Entry condition | Method |
|---|---|---|
| Detail model | Local model enabled with positive blend strength | Limit model changes around ink and dense dots. |
| Stroke continuity | Local detail and line protection enabled | Check four directions for breaks in dark strokes. |
| Signal retention | At least 44 usable interior samples | Estimate signal reliability from the fraction of clipped highlights. |
| Local halo | Valid profile and local detail enabled | Compare backing errors before and after detail prediction to reduce halos. |
| Dark rim check | Several edges show consistent dark bands | Compare depth and extent across edges to protect isolated strokes. |
| Local strength | Valid profile and blend below 100% | Interpolate between the baseline and local result. |
| Zone strength | Flat fallback and zone strength between 0% and 100% | Mix in the plain inverse at the selected zone strength. |
| Edge cleanup | Flat fallback, valid profile, positive cleanup and blend strengths | Move only writable rim pixels toward the backing. Skip ink and protected areas. |

## Halftone recovery

Inspect ink, phase weights and contrast. Bordered mode applies the filter in one pass.

| Step | Entry condition | Method |
|---|---|---|
| Ink protection | Primary grid detected | Protect dark strokes that differ from the screen. |
| Phase strength check | Local grid and phase samples available | Set weights from the period and local signal-to-noise ratio. The map shows the assigned weights. |
| Initial phase blend | Local grid and phase samples available | Bordered mode writes the phase result once. Nonzero weights can round to no change. |
| Screen contrast | Primary grid, one fit and valid phase samples | Match contrast to neighboring dots. |

## Paper and output

Check white areas, respect the contour and overlap ownership, then calibrate chroma.

| Step | Entry condition | Method |
|---|---|---|
| Paper brightness | Width ≥ 12 px, opacity 6–91% exclusive | Lift continuous paper. Keep the stronger of the two paper proposals per pixel. |
| White denoise | Width ≥ 15 px, opacity 6–91% exclusive | Detect gray patches from the same input. Show only accepted gains. |
| Inner contour | Custom contour or oversized box | Combine tile corrections on the actual contour inside the outer boundary. |
| Outer extension | Eligible outer extension | Fill eligible extensions. Count only pixels won by this box. |
| Chroma correction | Positive opacity during page composition | Correct chroma on pixels owned by this box. |
