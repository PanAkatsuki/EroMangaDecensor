"""Flat pipeline for rectangles and padded polygon tiles."""
import numpy as np

import flat_analysis
import flat_estimators
import flat_quality
from flat_analysis import Patch as _Patch
from flat_decision import Candidates
from flat_fill import _blur, _noise, _paper


def _merge(report, local):
    """Tile decisions are local. Only fold their statistics into the box."""
    for key, value in local.items():
        if key.endswith('_sides'):
            report[key] = sorted(set(report.get(key, ())).union(value))
        elif key in ('flat_noise', 'flat_noise_outside', 'flat_white'):
            if value is not None or key not in report:
                report[key] = value
        else:
            report[key] = report.get(key, 0) + value
    # Polygon tiles can contain the same side. Show the union of real
    # edge IDs rather than the number of tiles that saw those edges.
    for key in ('flat_compact_checked', 'flat_compact_accepted'):
        if key + '_sides' in report:
            report[key] = len(report[key + '_sides'])


def refine(raw, pixels, coverage, dist, opacity, report, write, *, contour=None):
    """Only real, owned samples may change, including on direct tile calls."""
    if opacity <= 0. or opacity >= .95:
        return pixels
    valid = np.ones_like(coverage, bool) if contour is None else contour.valid
    if contour is not None and contour.border_fixed is not None:
        valid = valid & ~contour.border_fixed
    owned = valid & (write > 0) & (coverage > 0.)
    if not owned.any():
        return pixels
    patch = _Patch(raw, pixels, coverage, dist, opacity, contour, owned)
    stats = flat_quality.TileStats()
    scene = flat_analysis.measure(patch, valid, stats)
    pool = Candidates(scene)
    with flat_quality.side_details() as details:
        field = flat_estimators.interior(scene, pool, stats)
        flat_estimators.edge(scene, pool, stats, field)
        decision = flat_estimators.complete(scene, pool, stats)
        flat_quality.record(scene, pool, decision, stats, details)
    _merge(report, stats)
    return decision.image


def apply(frame, block):
    from engine55 import geometry
    write = np.zeros_like(block.coverage, dtype=bool)
    write[frame.keep] = frame.writable(block.coverage)
    sides, _, _ = geometry(frame.raw.shape, frame.bar)
    return refine(frame.raw, block.pixels, block.coverage, np.minimum.reduce(sides),
                  block.opacity, frame.report, write, contour=frame.rim_contour)
