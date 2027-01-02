# Restoration in v3.1

The editor, inspector and exporter enter through `repair.restore`. Callers supply an explicit algorithm for current jobs. The legacy Python entry point and old annotation keys remain available. New exports identify the pixel workflow as `eromangadecensor-v3.1`. Resuming a v3.0 batch preserves completed pages and uses the current workflow for pending pages.

## From a page to a box

1. `region_model.py` reads coordinates, overrides, and withheld candidates. `algorithms.resolve` applies the book default and each box's override once.
2. `restoration/page.py` prepares immutable input pixels, collects per-page measurements, and owns the output and coverage map. Its monochrome and color paths share coordinates and overlap ownership. Color-only export can skip the grayscale copy.
3. `restoration/sampling.py` provides measurement and inversion to both historical and current callers. `integer_screen.py` isolates integer-period processing from the fractional-grid solver.
4. `restore_flow.py` coordinates a single monochrome box. A custom inner contour is handled in tiles by `inner_tone.py`. The outer contour limits writes. Each new box reads the original page, including when another box has already written to the same area.
5. Monochrome chroma adjustment runs after overlapping boxes have settled ownership. Preview and export use the same page renderer.

## How the three methods differ

- **Halftone.** `halftone_pipeline.py` freezes page evidence. `restoration/strategy.py` keeps support, partial strips, peer confirmation and accepted grids separate from display strings. `surface_restore.py` combines local evidence with same-phase sampling. For eligible single-grid interiors, `restoration/lattice.py` estimates a local plane and two measured waves on two disjoint sets of neighbors, each excluding the center. Both estimates must agree locally. Full kernel support, excess noise and stroke guards limit the adjustment. A stable match can still produce no pixel changes.
- **Flat.** `flat_meter.py` checks weak exposure estimates using real shoulder samples and checks for apertures spanning a narrow strip. Manual inputs are final. `flat_restore.py` coordinates shared measurements, candidate generation, selection and diagnostics for both rectangles and polygon tiles.
- **Color.** `color_measure.py` estimates paper and ink. `color_samples.py` partitions visible edge samples for independent checks. `color_decode.py` selects the color response, single-ink or direct path. The color solver can decline a correction when it lacks a consistent reference.

## Conflict resolution and diagnostics

`restoration/perimeter.py` compares competing edge estimates with the same reference and can leave a pixel unchanged if both proposals would worsen its fit. `texture_commit.py` resolves deferred edits after paper and rim measurements. Opposing proposals abstain. A zero delta never cancels a valid candidate.

## Flat opacity feedback

For boxes with automatic opacity, the feedback step reviews the initial meter reading before inversion. It checks sample quality and compares predicted highlight clipping and local edge errors across candidate opacity values. A coarse search narrows the range for finer measurements. Other boxes on the same page can corroborate the estimate. A change requires support from the current box.

Manual opacity bypasses feedback. Pixel Inspector records this step as analysis. Any change in the selected opacity first affects pixels during inversion.

## Flat edge and fill decisions

A Flat correction has a single source at each pixel. Several estimators can propose a brightness value for the same position. The selected value replaces the initial inversion at that position. Keeping the initial value is also a valid outcome.

### Shared measurements

`flat_restore.refine` identifies writable pixels within the real image and the box's permitted area. A polygon tile includes padded context for sampling. Only pixels owned by that tile can change. Existing border corrections are excluded from the writable area.

`flat_analysis.measure` keeps the original pixels and the initial inversion together. It estimates noise, compares interior and exterior detail, locates lines and crossings, and collects support for short edges. The estimators share these measurements. A bright fringe that one estimator proposes to darken therefore cannot shift the initial tone or noise measurements for the other estimators.

### Candidate generation

`flat_estimators.py` starts the edge models from the same inversion. Each proposal supplies an absolute brightness. A model can condition its fit on a previous estimate. Corner and local fits can use a denoised reference to interpret uneven shoulders. Transmission is always measured against the source raster. For example, the seam review can use a proposed seam repair as a starting point and submit only the positions it changed.

- `flat_transfer.py` compares independent contour sides. On ruled backgrounds it uses agreement on repeated light and dark bands to estimate transmission at each supported depth. Two quiet sides facing each other can also support the nominal contour when the artwork contains a parallel pencil line or highlight.
- `flat_optics.py` estimates transmission from the original samples along the contour. An independently supported transmission fit can recover a stroke from its measured intensity. A smooth background estimate alone cannot replace a crossing stroke.
- `flat_compact.py`, `flat_contour.py` and `flat_single.py` check short contours, overlapping windows and individual edges. The windows follow the actual outline and can use local evidence from a single side.
- `flat_guided.py` can use a stable exterior when ink or noise obscures the interior reference. For long, nearly axis-aligned boxes, `flat_tracks.py` compares recurring dark and light fringes across both long edges. It estimates the background locally so the tone can vary along the box.
- The interior estimators model gradients, noise and paper connected to an exterior reference. A proposed edge correction cannot supply new paper samples or alter the noise estimate.
- After an initial selection, `flat_continuity.py` checks gaps where no proposal won. It uses the provisional result as context. The one-sided guide reads the same provisional result, so new gap estimates cannot feed back into that guide.

### Selection and quality checks

`flat_decision.py` compares proposals against the initial inversion. Near the contour, `flat_analysis.shoulders` measures tones on both sides outside the transition. Consistent samples support a local brightness estimate used to rank proposals. Large tone differences or noisy references reduce its influence. The selector checks stroke protection, ownership and agreement with reliable local evidence before accepting a value. A fixed estimator order breaks ties.

`Candidates.balance` gives related estimates one vote per family. Two or more families agreeing on direction can request a new estimate if both shoulders have stable, similar tones. The estimate is bounded by the measured discrepancy and the supported correction range. It competes with the other proposals.

`flat_quality.py` attributes each accepted correction to its source and merges side information across tiles. In **Pixel inspector**, expand **Unified edge correction** or **Interior restoration** to see which methods contributed. The number of windows tested can exceed the number of changed pixels. Several windows can cover one position and a valid measurement may yield no correction.

**Final quality check → Per-pixel selection** reports the number of pixels with proposals before compositing. Pixels with multiple proposals are a subset of that total. The accepted and retained counts partition the total. The review records the decision and leaves the pixel change under the chosen method. Overlapping boxes and final chroma calibration can affect the displayed result.

`flat_verdict.py` saves decisions for the inspected region. Click a pixel and open **Pixel history** for the candidates, selected source and decision reason. `pixel_trace.py` tracks per-step changes and final ownership. Only pixels owned by the inspected box show its selection details.

## Editor

The main window delegates layout to `editor_ui/workspace.py`, box descriptions to `editor_ui/selection.py`, and synchronized canvas transforms and drawing to `editor_ui/viewport.py`.

## Regression checks

Run `python run_checks.py flat_decision flat_verdict flat_feedback restoration3 flat_workflow3 flat_guided flat_fringe flat_tracks flat_fit flat_tiers flat_bridge flat_single flat_compact flat_contour flat_optics3 flat_fill3 flat_meter3 color_workflow3 diagnostics3 plan_v2 modular` for focused checks. The full offline suite and executable check are documented in [BUILD.md](../BUILD.md). Tests use synthetic patterns and temporary profiles. Real pages and private annotation libraries do not belong in the source archive.

The optional command `python tests/benchmark_flat3.py` measures 132 deterministic cases with known clean tones, a thin stroke and a translated box. To compare with an earlier build, run the same command again with `--src path/to/earlier/src`. Run from the project root with the usual dependencies. Error on stroke pixels is reported separately so that a smoother background cannot hide a broken line.

With `src` on `PYTHONPATH`, run `python tests/benchmark_contour.py --auto` to measure full and partial dark rims on synthetic white and gray backgrounds. The report separates pen error from background error and includes 32 controls without a dark rim.

Run `python tests/benchmark_single.py` with the same environment to compare one-sided residuals on 54 synthetic cases and 54 controls. Add `--auto` to include opacity estimation or `--detail` to inspect individual cases. Confirm any improvement against the pen error and the controls.

Run `python tests/benchmark_bridge.py --auto` with the same environment to measure 48 localized defects and their 48 clean controls. Omit `--auto` for known opacity. The metrics separate the target, pen and remaining boundary errors.

Run `python tests/benchmark_tiers.py` for 36 perturbed examples and 36 paired controls with one or both reference strips contaminated. Add `--auto` to include opacity estimation. The inner and outer labels in the benchmark describe the contaminated side.
