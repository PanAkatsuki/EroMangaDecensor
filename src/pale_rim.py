"""Calibrate paired bright/dark halos at pale screen boundaries.

Fit the undisturbed flanks in image coordinates. Estimate a signed residual
profile only where both lobes extend along the same edge. The profile changes
brightness, without shifting dots or writing beyond the original coverage.
"""
import math
import numpy as np
from local_screen import unit
from phase_rim import _model


def _window(x, y, along, distance, values, grid):
    # Exclude the transition itself from the plane and harmonic fit. Both
    # sides must have enough samples to constrain the brightness gradient.
    if min((distance < -2.).sum(), (distance > 3.1).sum()) < 24:
        return None
    fit = _model(x, y, along, .80*distance, values, grid)
    if fit is None:
        return None
    pred, residual, noise, coef = fit
    waves = np.hypot(coef[3:7:2], coef[4:7:2])
    if (coef[0] < 212. or noise > 9. or abs(coef[2]) > 8.
            or min(waves) < 1.35 or max(waves) > 12. or min(waves)<.4*max(waves)):
        return None
    # Robust medians reject strokes crossing the edge. Each interleaved
    # group must see a bright fringe AND a dark shoulder, not just a line.
    outer = (distance > -1.78) & (distance < -.55)
    inner = (distance > .60) & (distance < 2.00)
    fold = (np.floor((along-along.min())/grid.period).astype(int)%2)==0
    threshold = max(2.,.40*noise)
    for group in (fold, ~fold):
        outside, inside = residual[outer & group],residual[inner & group]
        if min(len(outside),len(inside))<6:
            return None
        if -np.median(outside)<threshold or np.median(inside)<threshold:
            return None
    contrast = np.median(residual[inner])-np.median(residual[outer])
    score = unit((contrast-max(4.,.85*noise))/3.)
    if score<=0.:
        return None

    nodes = np.arange(-1.75, 3.01, .5)
    shifts = []
    for position in nodes:
        band = residual[abs(distance-position)<.40]
        shifts.append(np.median(band) if len(band)>=5 else 0.)
    drift = np.clip(np.interp(distance,nodes,shifts),-10.,14.)
    # Apply the profile only to corroborating residuals. Smoothly suppress
    # changes on a stroke or highlight that differs from the predicted tone.
    confidence = unit((np.minimum(values,pred)-188.)/28.)
    confidence *= unit((max(24.,4.5*noise)-abs(residual-drift))/11.)
    # Reduce excess scatter, retaining ordinary dot-to-dot variation.
    same = np.maximum(0.,np.sign(drift)*residual)
    cap = np.minimum(18.,2.*abs(drift)+2.)
    amount = np.minimum(same,.30*abs(drift)+.70*same)
    correction = np.sign(drift)*np.minimum(cap,amount)*unit(abs(drift)/1.5)
    return score*confidence*correction


def refine(pixels, coverage, alpha, grid, contour, report, write=None):
    if grid is None or not .12 < alpha < .86:
        return pixels
    offsets = report.get('edge_fit_px') if contour.depth is None else None
    out = pixels
    changed = 0
    for side in contour.sides:
        if side.length < max(17.,4.*grid.period) or len(side.x)<100:
            continue
        y, x, t = side.y, side.x, side.t
        z = side.d - (offsets[side.index][0] if offsets else 0.)
        usable = (side.d > -1.65) & (side.d < 3.) & (coverage[y,x]>0.)
        if write is not None:
            usable &= write[y,x]>0.
        if not usable.any():
            continue
        values = pixels[y,x].astype(float)
        if np.median(values) < 201.:
            continue
        span = np.ptp(t)
        if span < 12.:
            continue
        width = min(span, np.clip(12.*grid.period,30.,52.))
        count = 1+int(math.ceil(2.5*(span-width)/width))
        delta = np.zeros_like(t)
        mass = np.zeros_like(t)
        for mid in np.linspace(t[0]+width/2.,t[-1]-width/2.,count):
            lo = np.searchsorted(t,mid-width/2.)
            hi = np.searchsorted(t,mid+width/2.,side='right')
            sel = slice(lo,hi)
            weight = np.maximum(.10,unit(1.-abs(t[sel]-mid)*2./width))
            mass[sel] += weight
            # Dark strokes can bias both flanks even when only a few
            # samples cross the edge. Exclude them from the fit as well.
            valid = values[sel] >= 160.
            if valid.sum() < .80*len(valid):
                continue
            idx = lo+np.flatnonzero(valid)
            adjustment = _window(x[idx],y[idx],t[idx],z[idx],values[idx],grid)
            if adjustment is not None:
                delta[idx] += adjustment*weight[valid]
        delta /= np.maximum(mass,1.e-5)
        delta *= unit((side.end-1.5)/2.)*unit((3.-side.d)/.65)*unit((side.d+1.67)/.17)
        improved = np.clip(values+delta,0.,255.)
        selected = usable & (np.rint(improved)!=np.rint(values))
        if selected.any():
            if out is pixels:
                out = pixels.copy()
            out[y[selected],x[selected]] = improved[selected]
            changed += int(selected.sum())
    if changed:
        report['pale_rim_pixels'] = report.get('pale_rim_pixels',0)+changed
    return out
