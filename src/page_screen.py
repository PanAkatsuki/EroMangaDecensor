"""Recover near-miss screen votes. Evidence is restricted to one page.

A strong peer can confirm a frequency, never supply pixels, opacity or phase.
"""
import math
import numpy as np
from adaptive_screen import _blur
from local_screen import _gap
from phase_regular import _directions, _scatter


def coherent_inside(hp, depth, fit):
    """Test both peaks on raw interior samples, away from the mask boundary.

    A grid visible only outside a box can bleed through the analysis window.
    Clipping limits the influence of line art on the complex projections.
    """
    y, x = np.nonzero(depth > max(3.5, fit.period))
    if len(x) < 96:
        return False
    samples = np.clip(hp[y, x].astype(float), -12., 12.)
    samples -= samples.mean()
    floor = max(.65, 4.*math.sqrt(2./len(x))*samples.std())
    for fx, fy in fit.waves:
        coefficient = np.mean(samples*np.exp(2j*np.pi*(fx*x+fy*y)))
        if 2.*abs(coefficient) < floor:
            return False
    return True


def confirm(weak, peers, settings, measurements):
    """Decide all retries from a fixed set of reliable, independent detections."""
    if len(peers) < 2:
        return
    for i, (local, center) in weak.items():
        # Count locations rather than duplicated boxes. Both wave vectors must
        # agree, including the grid orientation. Never pool unlike frequencies.
        matches = set()
        locations = set()
        for point, grid in peers:
            if math.dist(point, center) < 2*local.period:
                continue
            locations.add(point)
            if _gap(local.waves,grid.waves) <= min(.006, .018/local.period):
                matches.add(point)
        if len(matches) < 2 or 3*len(matches) < 2*len(locations):
            continue
        # Near-duplicate manual and automatic boxes count as a single source.
        if not any(math.dist(a,b)>=2*local.period for a in matches for b in matches):
            continue
        requested, _, _, info = settings[i]
        info.update(page_screen_peers=len(matches), period_detected_px=round(float(local.period),5))
        seed, count, _ = measurements[i]
        measurements[i] = seed, count, float(local.period)
        settings[i] = requested, False, local, info


def blend(src, adjustment, depth, fade, fit, pairs, coeff, amp, outer, report):
    """Limit phase averaging by comparing like-toned patches in two directions."""
    tone = _blur(src,fit.period)
    inside = (depth>3.) & (fade>.99)
    if inside.sum()<96:
        return 0.
    mid = np.median(tone[inside])
    level = np.median(amp[inside])
    similar = (abs(tone-mid)<9.) & (amp>level*.5) & (amp<level*1.7)
    inside &= similar
    outside = outer & (depth > -16.) & similar
    axes = _directions(pairs)
    if len(axes)<2 or min(inside.sum(),outside.sum())<64:
        return 0.
    detail = src-tone

    def measure(data, mask):
        values = [_scatter(data,coeff,axis,mask) for axis in axes]
        return None if None in values else sum(values)*.5

    target = measure(detail,outside)
    before = measure(detail,inside)
    if target is None or before is None or before<=target+.25:
        return 0.
    # Reuse one set of phase-weighted offsets. No repeated filtering.
    lo, hi = 0., 1.
    if measure(detail+adjustment,inside) >= target:
        lo = 1.
    else:
        for _ in range(6):
            mid = .5*(lo+hi)
            if measure(detail+mid*adjustment,inside) > target:
                lo = mid
            else:
                hi = mid
    weight = (lo+hi)*.5
    report.update(page_screen_scatter=round(before,3), page_screen_reference=round(target,3))
    return weight
