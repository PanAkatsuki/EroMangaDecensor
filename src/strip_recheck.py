"""Retest a confirmed thin lattice where ordinary phase sampling ran out of rows."""
import math

import numpy as np

import phase_match
import phase_screen
import pixel_trace as audit
import thin_strip
from local_screen import _depth, unit


def _guided(hp, depth, inside, rim, grid, budget):
    """Use a wider band for evidence only. Both axes must survive in both halves."""
    if grid.votes < max(6, .65 * grid.windows):
        return False
    margin, _, n, _ = budget
    # Thin masks can lose a whole row when the projected depth changes by
    # a fraction of a pixel. Keep the antialiased boundary out of both trials.
    core = inside & (depth > margin)
    wide = inside & (depth > max(1.25, .40 * grid.period))
    if wide.sum() <= core.sum():
        return False
    outer = phase_match._project(hp, rim, grid.waves)
    central = phase_match._project(hp, core, grid.waves, n)
    expanded = phase_match._project(hp, wide, grid.waves, n)
    if outer is None or central is None or expanded is None:
        return False
    a, sa = outer
    b, sb = central
    c, sc = expanded
    # The exterior must support a single phase at both ends. Its amplitude
    # never sets the interior tone or supplies a replacement dot pattern.
    if min(sa) < 5. or min(abs(a)) < 1.5 or not phase_match._both_halves(hp, rim, grid.waves, a, 96):
        return False
    # The raw projection counts both quadratures. With a known exterior
    # phase, only the in-phase component counts as signal. Retain the
    # ordinary two-component threshold on the wider interior measurement.
    locked = sb * np.cos(np.angle(b/a))
    if (min(locked) < 2.7 / math.sqrt(2.) or min(sc) < 2.7 or min(abs(b)) < .65 or min(abs(c)) < .65
            or max(abs(np.angle(b/a, deg=True))) > 24.
            or max(abs(np.angle(c/a, deg=True))) > 24.
            or max(abs(np.angle(c/b, deg=True))) > 20.):
        return False
    return phase_match._both_halves(hp, wide, grid.waves, a, n)


def finish(frame, block, reference, active):
    """A previous rim decision only reserves its own pixels, never the whole box."""
    pixels, grid, report = block.pixels, frame.grid, frame.report
    if (frame.screen.peer or frame.screen.sections or not .12 < block.opacity < .86
            or report.get('phase_pixels') or report.get('micro_phase_pixels')):
        return pixels
    budget = thin_strip.interior_budget(frame.bar[3:], grid.period)
    if budget is None:
        return pixels
    depth = _depth(active.shape, frame.bar)
    valid = np.zeros(active.shape, bool)
    valid[frame.keep] = True
    inside = valid & (active > .95)
    if frame.phase_limit is not None:
        inside &= frame.phase_limit > .95
    outside = valid & (active <= 0.)
    rim = phase_match._rim(outside, depth, grid.period)
    _, hp = phase_match.detail(frame.raw, depth, inside, isolate=True)
    # Non-paired compact strips already failed the standard raw-signal
    # check. A paired edge candidate bypassed it and still deserves a vote.
    standard = (frame.screen.paired or not frame.footprint.substrip) and phase_match._agrees(
        hp, depth, inside, outside, grid, 'strip_trials', strip_budget=budget)
    if not standard and not _guided(hp, depth, inside, rim, grid, budget):
        return pixels

    writable = np.zeros_like(valid)
    writable[frame.keep] = frame.writable(block.coverage)
    free = inside & writable & (np.abs(reference - pixels) < .001)
    margin = budget[0]
    ramp = max(.65, min(1.6, .5 * frame.footprint.short - margin))
    limit = unit((depth - margin) / ramp) * free
    # Stroke cores and clipped highlights give unreliable phase amplitudes.
    limit *= unit((pixels - 48.) / 32.) * unit((255. - pixels) / 12.)
    if not standard:
        limit *= .72
    info = dict(report)
    trace = audit.active()
    filtered = phase_screen.refine(pixels, active, [grid], frame.bar, frame.keep,
        block.opacity, limit, info, continuous=True, lite=True, trace=trace,
        verified_strip=True, verified_outer=rim, strip_recheck=True)
    cap = (10. if standard else 7.) * limit
    delta = np.clip(filtered - pixels, -cap, cap)
    changed = np.rint(pixels + delta) != np.rint(pixels)
    count = int(changed.sum())
    if trace is not None and trace.phase_weights is not None:
        initial, deferred = trace.phase_weights
        deferred[changed] = initial[changed] * delta[changed] / (filtered - pixels)[changed]
        initial.fill(0.)
    if not count:
        return pixels
    if trace is not None:
        for step in ('phase_strength', 'adaptive'):
            trace.reasons.pop(step, None)
    out = pixels.copy()
    out[changed] += delta[changed]
    report.update(strip_recheck='core' if standard else 'guided',
                  strip_recheck_pixels=count, strip_phase_pixels=count,
                  phase_pixels=count, phase_grids=info['phase_grids'],
                  phase_rim_pixels=int(np.count_nonzero(changed & (depth < 3.))))
    audit.record('phase_commit', out)
    return out
