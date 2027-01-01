# Halftone processing

[English](Halftone.md) · [简体中文](Halftone.zh-CN.md) · [日本語](Halftone.ja.md)

Pin a pixel and choose **This pixel** to follow the steps that changed it. Click a step name for details. When segment and phase estimates both deviate more from the local reference, the edge can keep its previous value.

Select **Halftone** for regular dot patterns. The editor checks local darkening along the inner contour automatically. For smooth fills choose **Flat**. See [Automatic edge measurement](Bordered.md).

The inspector opens on **7 stages**. Click a stage to expand it and compare its net effect. Changes to the same pixel are added within a stage. Cancellations drop out and counts can overlap across stages. **Timeline** shows the actual write order. With **All** selected, skipped steps appear last.

Expand **Halftone recovery** and select **Phase strength check** for the combined weight map. Click a pixel for its two contributions. **Adaptive phase filter** combines the initial and deferred writes. Rounding can leave weighted pixels unchanged. **Delta** displays the largest channel change on a logarithmic scale.

A local reading, detector estimate or manual opacity takes priority over other boxes. Nearby grids can still confirm a weak period. Independent checks on both axes allow a stronger interior blend after edge measurements.

Choose a step and open Step details for the recorded decisions and measurements. Missing reasons are marked explicitly. Analysis steps have no pixel edits. Split replays accepted 8-bit changes owned by this box. A pixel may be edited by multiple steps. Competing proposals show only the changes that won.

## 1. Adaptive metering

Check small boxes, strips or peer readings when evidence is scarce. Counts exclude the current box.

| Step | Main eligibility criteria | Method |
| --- | --- | --- |
| Edge metering | Standard-size box | Estimate opacity from stable samples across edges. |
| Small-box exposure | No reliable prior, short side ≥ 4 px, long side ≤ 16 px, ratio ≤ 3 | Compare core and exterior brightness percentiles. |
| Narrow-box metering | Outside small-box limits, missing samples, no grid or weak fit, rectangle 6.5–16 px wide, ratio ≥ 1.6 | Raise exposure only on mixed paper with two matching edges and highlight headroom. |
| Peer exposure | No manual value, detector estimate or local reading, with similar reliable peers | Exclude the current box and manual overrides. Use a weighted median if peers agree. Prefer any valid local result for small or narrow boxes. |

## 2. Grid analysis

Measure period, orientation and local grids. Peers validate candidates. Pixel samples stay local.

| Step | Main eligibility criteria | Method |
| --- | --- | --- |
| Screen detection | Halftone on a standard box | Measure the pitch and both screen directions in the source. |
| Page confirmation | At least two independent page matches for a weak candidate | Confirm the box’s own candidate pitch. |
| Local screen detection | Regular box with positive opacity | Find local pitches even if full-box detection failed. |
| Strip detection | Rectangular primary grid and one local fit | Check width in periods, length, votes and usable pixels. |

## 3. Inversion & protection

Invert brightness using opacity and coverage. Protect ink and contours.

| Step | Main eligibility criteria | Method |
| --- | --- | --- |
| Opacity inversion | Regular box or tiled rectangle | Invert opacity and soft coverage. Manual values take priority. |
| Ink protection | Primary grid detected | Protect dark strokes that differ from the screen. |
| Polygon inversion | Custom inner polygon | Recompute along the inner contour with the outer write limit. |

## 4. Halftone recovery

**Sparse reference check**  When few nearby dots match, the filter checks two reference segments independently. Both must align with the interior and both axes must show excess scatter. Check **Halftone recovery → Phase strength check** for sample pairs, agreement and gain. Use **Timeline → Deferred phase blend** to see the added correction.

Filter by local grid and calibrate tone and contrast. Expand for phase weights and individual branches.

| Step | Main eligibility criteria | Method |
| --- | --- | --- |
| Phase strength check | Local grid fit available for phase sampling | Estimate strength from noise and paper variation. Thin strips can be checked in sections. In regular boxes, recheck tone, phase in both directions and noise in connected regions with no weight. The map shows the final weights. |
| Initial phase blend | Usable phase samples and positive combined weight | Apply the base blend for tone, edge and paper measurements. |
| Screen brightness | Primary grid, width ≥ 10 px, opacity 8–92% exclusive | Correct screen brightness and highlight clipping. |
| Screen contrast | Primary grid, one fit and valid phase samples | Match contrast to neighboring dots. |
| Regional phase | One retained fit plus another candidate | Validate the second pattern on pixels spared by the primary filter. |
| Narrow-box phase | Narrow Flat fallback with a weak candidate, or a 3.5 to under 6.5 px strip with a reliable grid but insufficient deep samples | Check both screen directions. Tiny strips must match both flanks and both interior halves before filtering along the long axis. Lift a sustained dark bias only with automatic opacity and matching flank tones. Skip earlier edits. |
| Verified phase | A rectangle fell back to Flat with a candidate period or room for small-box checks | Check both directions inside and outside. Small boxes use two window sizes and sample minimums based on usable area. Small boxes and weak local periods must pass the deep and split checks. Thin strips can be rechecked by section. Filter only untouched interior pixels. SNR shows score and minimum. Phase limits are 32° inside and 36° deep. |
| Deferred phase blend | Phase evaluation reserved an interior adjustment | Apply global refinement and local filtering after rim and paper measurements. Local filtering skips changed pixels. |
| Line screen recovery | No verified two-axis grid, short side at least 10 px, and continuous lines across the mask | Check pitch and phase in both halves and compensate for fading or excess noise while protecting strokes. |

## 5. Edge recovery

Share edge references. Choose paired strip or local band correction and avoid brightening the same residual twice.

| Step | Main eligibility criteria | Method |
| --- | --- | --- |
| Initial edge fit | Rectangle with a primary grid and positive opacity | Fit the rim and retain the original texture reference. |
| Pre-filter rim | Primary rectangular grid, width ≥ 12 px, opacity 12–86% exclusive | Correct edge transmission before phase filtering. |
| Segmented edges | Active rectangle or polygon boundary | Measure both sides in segments to correct local shifts. |
| Phase edges | Primary grid detected or later confirmed | Compare matching phases inside and outside each segment. Lift dark fringes, reduce bright fringes and change dot contrast only when both sample groups agree. |
| Edge inversion | Calibrated rectangle or eligible polygon with a primary grid | Merge initial edge estimates without stacking corrections. |
| Faint dot edges | Primary grid without conflicting fits | Reduce residual rims in pale screens. |
| Narrow edges | One primary grid or a locally verified narrow screen, opacity strictly between 12% and 86% | Check each edge separately. For weak screens, adapt to available samples and require a dip in adjacent windows at multiple depths. Skip corrected pixels. |
| Gradient edges | Single-screen edge refinement | Check shaded rims without adding the same lift twice. |
| Paper edges | Primary grid without conflicting fits | Treat the transition from dots to paper. |
| Strip edges and dots | One main grid and accepted narrow strip | Use the pre-filter reference for the strip’s rim and dots. |
| Local dark edges | Single primary rectangular grid outside the strip route | Look for residual dark bands in local windows. |
| Luminance edge without a grid | Flat fallback after screen checks, opacity above 12% and below 86% | Compare both sides of the contour. Lift only consistent dark bands near the edge, avoiding ink and previously corrected pixels. |
| Bidirectional edge correction | A single confirmed grid and enough phase samples on both sides | For small boxes, share phase and compatible background samples. Check each edge independently. Correct opposing light and dark bands separately and skip prior edits. |
| Local dark rim | One grid or none, opacity between 12% and 86%, edge length at least 12 px | Compare the source and inverse across each edge. Require a continuous trough that recovers inward. A single row needs support from another side. Skip ink and prior edits. |
| Line screen edges | A verified line screen and reliable samples near the edge | Match the brightness and phase of the surrounding lines. Skip pixels that already received a correction. |

## 6. Paper cleanup

Check brightness, halos and specks. Only winning corrections contribute to the preview.

| Step | Main eligibility criteria | Method |
| --- | --- | --- |
| Paper brightness | Width ≥ 12 px, opacity 6–91% exclusive | Lift continuous paper. Keep the stronger of the two paper proposals per pixel. |
| White denoise | Width ≥ 15 px, opacity 6–91% exclusive | Detect gray patches from the same input. Show only accepted gains. |
| Paper corners | Rectangular width 8 to under 15 px or a single primary screen | When regular corner sampling fails, standard single-grid rectangles can recheck nearby paper after the halo pass. Lift only a dip along both arms or an extension of a confirmed halo. Skip prior edits. |
| Local paper | Up to one screen, opacity 12–86% exclusive | Follow continuous paper and avoid previously lifted areas. |
| Paper halo | After the paper span check | Look for a continuous dip in brightness between near-white areas. Match local paper levels while protecting strokes, dots and prior edits. |
| Flat fallback check | No confirmed, weak or local grid. Short side ≥ 6.5 px or enough usable area in a thin strip. | Check the paper across each edge. Thin strips use an area-based bright pixel minimum. If standard samples are missing, test both tips separately and lift only faint marks connected to white paper outside. |
| Fallback edges | Paper fallback yielded eligible candidates | Lift only dips supported across multiple rows. |
| Fallback paper | Connected paper found in fallback | Lift local paper while protecting patterns, ramps and pencil lines. |
| Fallback specks | Isolated speck candidates on fallback paper | Correct small isolated deficits. Keep the largest fallback gain. |

## 7. Color & compositing

Resolve overlap ownership and match original chroma. This stage shows color changes. See Final changes for the full result.

| Step | Main eligibility criteria | Method |
| --- | --- | --- |
| Chroma correction | Positive opacity during page composition | Correct chroma on pixels owned by this box. |
