"""Page planning and composition. Measurements never see earlier edits."""
from dataclasses import dataclass

import numpy as np
from PIL import Image

import algorithms
import bookmode
import chroma
import classic55
import inner_tone
import pixel_trace as audit
import poly_tone
import surfaces
from ui_locale import tr
from .sampling import local_patch, oversize


@dataclass(frozen=True)
class PagePlan:
    regions: tuple
    kinds: tuple
    surface: str
    default_hint: str
    modern: bool

    @classmethod
    def prepare(cls, regions, algorithm, surface, block_type, pipeline):
        surfaces.check(surface)
        surfaces.check_flow(pipeline)
        modern = algorithm is not None
        if block_type is None:
            block_type = 'uniform' if modern else 'edge'
        if block_type not in ('uniform', 'edge'):
            raise ValueError(tr('无法识别色块类型。'))
        regions = tuple(regions)
        if modern:
            regions, surface = algorithms.resolve(regions, algorithm, surface)
        kinds = tuple('color' if getattr(r, 'color_page', False) else
                      'uniform' if modern else bookmode.requested(r, block_type)
                      for r in regions)
        boxes = tuple(classic55.bounds_for_solver(r) if kind == 'uniform' else r
                      for r, kind in zip(regions, kinds))
        return cls(boxes, kinds, surface, block_type, modern)


# Keep old report keys for saved jobs and third-party readers.
_SCREEN_NAMES = {
    'screen': '5.5', 'smart': '2.2', surfaces.V23: '2.2', surfaces.V24: '2.4',
    surfaces.PREVIOUS: '2.5', surfaces.V26: '2.6', surfaces.V11: 'phase',
    surfaces.V12: 'continuous', surfaces.V13: 'lite', surfaces.V14: 'white',
    surfaces.V15: 'rim', surfaces.V16: 'phase_rim', surfaces.GRID: 'paper',
}


def _report(plan, job, kind, box):
    mode, fallback, grid, diagnostics = job.settings
    used = 'screen' if job.step > 0 else 'simple' if job.step < 0 else 'flat'
    report = dict(fine_pixels=0, surface_requested=mode, block_type_used=kind,
                  surface_used=used, period_fallback=fallback)
    if plan.modern:
        hint = box.block_type_override or ('edge' if plan.default_hint == 'edge' else None)
        report.update(v2_algorithm=mode, edge_hint=hint, block_type_used='auto')
    if grid is not None:
        report.update(surface_used=mode, **grid.summary())
    if mode in surfaces.BALANCED:
        report.update(diagnostics)
        actual = report['surface_used']
        report['screen_route'] = _SCREEN_NAMES.get(actual, actual)
    return report


def _complete(report, job, opacity):
    period = round(job.step, 4) if job.settings[2] else int(max(0, job.step))
    for key in ('strip_period_px', 'phase_match_period_px', 'line_period_px'):
        period = report.get(key, period)
    label = ('simple' if job.step < 0 else 'halftone' if period else
             'split' if report.get('split_strength') and opacity > 0 else 'tone')
    return dict(report, opacity_used=round(float(opacity), 6), period_px=period, algorithm=label)


class PageRenderer:
    """One source, one ownership map and one final color calibration per page."""

    def __init__(self, image, plan, options):
        from halftone_pipeline import analyze_page
        self.plan = plan
        self.options = options
        self.trace = audit.current.get()
        self.src = np.asarray(image.convert('RGB'))
        self.gray = np.asarray(image.convert('L'))
        self.result = self.src.copy()
        self.weights = np.zeros(self.gray.shape, np.float32)
        self.jobs, self.patterns = analyze_page(
            self.gray, plan.regions, plan.kinds, plan.surface, by_algorithm=plan.modern)
        self.peers = {}
        if plan.modern:
            from flat_meter import candidates
            self.peers = candidates(plan.regions, self.jobs)
        if 'color' in plan.kinds:
            from color_restore import Palette
            self.palette = Palette(self.src)
        self.contours = chroma.contours(plan.regions)
        self.pending = []

    def run(self):
        records = []
        trace = self.trace
        for i, (box, kind, job) in enumerate(zip(self.plan.regions, self.plan.kinds, self.jobs)):
            if kind == 'color':
                report = self._color(i, box)
            else:
                report = self._mono(i, box, kind, job)
            records.append(report)
            if trace is not None:
                trace.end(self.result, self.weights)
        for entry in self.pending:
            index = entry[0]
            if trace is not None and trace.index == index:
                trace.chroma_ran = True
            chroma.calibrate(self.src, self.gray, self.result, self.weights, entry,
                             self.contours, self.plan.regions[index], records[index])
        if trace is not None:
            trace.finish(self.result, self.weights)
        return Image.fromarray(self.result), records

    def _color(self, index, box):
        import color_restore
        trace = self.trace
        if trace is not None and trace.index == index:
            trace.configure('color')
            trace.begin(index, box, self.src, self.gray, self.weights, {}, 0)
        return color_restore.write_region(self.src, self.palette, box, self.result, self.weights)

    def _mono(self, index, box, kind, job):
        mode, _, _, diagnostic = job.settings
        trace = self.trace
        if trace is not None:
            if trace.index == index:
                trace.configure(('flat' if mode == surfaces.DEFAULT else 'grid')
                                if self.plan.modern else kind)
            trace.begin(index, box, self.src, self.gray, self.weights, diagnostic, job.step)
            if trace.tracking:
                job.describe(trace, box)
        report = _report(self.plan, job, kind, box)
        area = chroma.snapshot(self.src, self.weights, self.contours[index])
        if job.step < 0:
            used = self._large(box, kind, job, report)
            strength, base_alpha = 0, None
        else:
            used, strength, base_alpha = self._patch(index, box, kind, job, report)
        if kind != 'uniform' and poly_tone.extended(box):
            inspect = trace is not None and trace.tracking
            if inspect:
                before = self.result[trace.region].copy()
            report['expanded_pixels'] = poly_tone.extend(
                self.src, self.gray, self.result, self.weights, box, used,
                strength if not job.step else 0, used if base_alpha is None else base_alpha)
            if inspect:
                trace.record_rgb('edge_extend', before, self.result[trace.region])
        if used > 0:
            chroma.record(self.pending, area, self.weights, index)
        return _complete(report, job, used)

    def _large(self, box, kind, job, report):
        used = box.override if box.override is not None else job.reading.value
        tiled = kind == 'uniform' and (self.plan.modern or job.settings[0] == surfaces.GRID)
        if inner_tone.changed(box) or (tiled and used > 0):
            inner_tone.commit(self.src, self.gray, self.result, self.weights, box,
                              None, used, job.step, report)
        else:
            oversize(self.src, self.gray, self.result, self.weights, box, used, clip_outer=True)
            trace = self.trace
            if trace is not None and trace.tracking and trace.edged:
                trace.record_rgb('edge_shape', trace.original, self.result[trace.region])
        return used

    def _patch(self, index, box, kind, job, report):
        from restore_flow import Frame, process
        mode, fallback, grid, _ = job.settings
        frame = Frame(box, *local_patch(self.gray, box.rect()), self.weights,
                      job.reading.value, job.step, grid, mode, kind == 'uniform', report,
                      self.options, prior_samples=job.samples, v2=self.plan.modern,
                      edge_hint=report.get('edge_hint'))
        if self.plan.modern and mode == surfaces.DEFAULT:
            frame.flat_peers = self.peers
        if frame.uniform and mode == surfaces.GRID:
            self.patterns.attach(frame, index, fallback)
            if self.plan.modern and grid is None:
                import phase_match
                frame.edge_candidates = tuple(phase_match._candidates(
                    tuple(box.center()), self.patterns.edge_references))
        block = process(frame)
        patch = frame.region, block.pixels[frame.keep], block.coverage[frame.keep]
        inner_tone.commit(self.src, self.gray, self.result, self.weights, box, patch,
                          block.opacity, job.step, report, self.options.clean_strength, grid,
                          edge_candidates=frame.edge_candidates)
        return block.opacity, block.strength, block.base_opacity


def render(image, plan, options):
    # All-color export can avoid the monochrome copy and contour allocation.
    if plan.kinds and all(k == 'color' for k in plan.kinds) and audit.current.get() is None:
        import color_restore
        return color_restore.restore(image, plan.regions)
    return PageRenderer(image, plan, options).run()
