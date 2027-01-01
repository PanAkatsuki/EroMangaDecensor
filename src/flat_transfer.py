"""Independent transmission checks using distinct sides of a real contour.

The shoulder estimates below validate or estimate transmission only. They
are never copied to the output. This distinction matters for ruled fills.
"""
from dataclasses import dataclass

import numpy as np

from engine55 import SIGMA, cdf
import flat_seam


def _confirmed(raw, plane, residual, alpha, noise, d, half):
    outer = half & (d < -.43) & (d > -1.42)
    inner = half & (d > .44) & (d < 1.46)
    if min(outer.sum(), inner.sum()) < 6:
        return False
    hi, lo = np.median(residual[outer]), -np.median(residual[inner])
    # Geometric displacement alone cannot explain tones beyond either plateau.
    bright = np.median(raw[outer] - plane[outer])
    dark = np.median(plane[inner] * (1. - alpha) - raw[inner])
    return (min(hi, lo) > -1.5 and max(hi, lo) > max(5., 4.*noise)
            and max(bright, dark) > max(2.5, 2.*noise))


def _nominal(patch, sides):
    quiet, marked = [], []
    alpha = patch.opacity
    for side, raw, transmission in sides:
        if side.length < 14. or np.ptp(side.t) < .8 * side.length:
            continue
        d, t = side.d, side.t - .5*side.length
        samples = np.where(d < 0., raw, raw / (1. - alpha))
        fit = flat_seam._background(t, d, samples, minimum=9)
        if fit is None or fit[2] > 2.5:
            continue
        plane, _, noise, _ = fit
        err = raw - plane * transmission
        band = abs(d) < 1.6
        if band.sum() < 24:
            continue
        if np.mean(abs(err[band]) < 1.8) > .82:
            quiet.append(side.normal)
        elif all(_confirmed(raw, plane, err, alpha, noise, d, half) for half in (t < 0., t >= 0.)):
            marked.append((side, raw, transmission))
    for side, raw, transmission in marked:
        witnesses = [n for n in quiet if abs(np.dot(n, side.normal)) < .65]
        # Splitting a polygon edge into collinear pieces adds no witnesses.
        if any(np.dot(a, b) < -.70 for i, a in enumerate(witnesses) for b in witnesses[:i]):
            yield side, raw, transmission


def _stock(t, raw, samples, centers):
    """A local light quantile over a bounded interval, even on very long sides."""
    donors = np.flatnonzero(samples)
    if not len(donors):
        return np.zeros(len(centers))
    lo, hi = np.searchsorted(t[donors], (centers-4., centers+4.))
    n = hi-lo
    offset = lo[:, None] + np.arange(max(1, n.max()))
    block = raw[donors[np.minimum(offset, len(donors)-1)]]
    block[offset >= hi[:, None]] = 0.
    block.sort(axis=1)
    return np.where(n >= 8, block[np.arange(len(n)), -1-(n*.16).astype(int)], 0.)


@dataclass(frozen=True)
class Response:
    side: object
    ids: np.ndarray
    model: np.ndarray
    baseline: np.ndarray
    bias: np.ndarray
    predicted: np.ndarray
    steady: np.ndarray


def _profile(side, raw, transmission, alpha):
    """Measure a repeated response at each sampled depth, excluding dark ink."""
    if side.length < 36. or alpha > .82:
        return
    ids = np.flatnonzero((abs(side.d) < 2.05) & (side.end > 1.8))
    if len(ids) < 100:
        return
    t, d = side.t[ids], side.d[ids]
    outer = _stock(side.t, raw, side.d < -2.25, t)
    inner = _stock(side.t, raw, side.d > 2.45, t) / (1. - alpha)
    stock = .5 * (outer + inner)
    stable = (stock > 120.) & (abs(outer-inner) < 9.)
    delta = raw[ids] / np.maximum(stock, 1.) - transmission[ids]
    clear = stable & (delta > -.16) & (delta < .1)
    ink = raw[ids] < 105. * transmission[ids]
    # Require many separate crossings. Long dark regions and isolated
    # highlights cannot establish the transmission of a ruled area.
    cells = np.floor(t / 6.).astype(int)
    dense = np.intersect1d(cells[ink], cells[clear]).size >= 5
    if not dense or clear.sum() < 52 or ink.mean() < .12:
        return
    grid = np.arange(-1.9, 2.01, .1)
    model = np.full(len(grid), np.nan)
    for j, depth in enumerate(grid):
        use = clear & (abs(d - depth) < .19)
        if use.sum() < 4 or np.ptp(t[use]) < 12.:
            continue
        model[j] = np.percentile(delta[use], 65)
    supported = np.isfinite(model)
    high = model[supported & (grid < -.25)]
    low = model[supported & (grid > .38)]
    if not len(high) or not len(low) or high.max() < .013 or low.min() > -.023:
        return
    bias = np.interp(d, grid[supported], model[supported])
    nearest = np.rint((d-grid[0])/.1).astype(int).clip(0, len(grid)-1)
    steady = stable & supported[nearest]
    return Response(side, ids, model, transmission[ids], bias, stock, steady)


def _agree(a, b):
    if np.dot(a.side.normal, b.side.normal) > -.90:
        return False
    common = np.isfinite(a.model) & np.isfinite(b.model)
    if common.sum() < 5:
        return False
    bias = .5 * (a.model[common]+b.model[common])
    return (bias.min() < -.022 and bias.max() > .012 and
            np.median(abs(a.model[common]-b.model[common])) < .021)


def propose(scene, pool, stats):
    p = scene.patch
    if not .12 < p.opacity < .87 or len(p.contour.sides) < 2:
        return
    sides = []
    for side in p.contour.sides:
        pos = side.y, side.x
        fixed = p.contour.border_fixed
        if side.length < 14. or (fixed is not None and fixed[pos].any()):
            continue
        transfer = 1. - p.opacity*cdf(np.clip(side.d/SIGMA, -6., 6.))
        sides.append((side, p.raw[pos].astype(float), transfer))
    if len(sides) < 2:
        return
    # Two independent, quiet transverse sides can disprove the apparent
    # ringing of a real highlight or pencil line parallel to a long side.
    keep = np.zeros(p.base.shape, bool)
    nominal = p.base
    for side, raw, transmission in _nominal(p, sides):
        source = p.base[side.y, side.x]
        safe = (source >= 64.) & (abs(source-raw/transmission) <= 10.)
        take = (abs(side.d) < 2.15) & p.owned[side.y, side.x]
        take &= scene.writable[side.y, side.x] | safe
        pos = side.y[take], side.x[take]
        if nominal is p.base:
            nominal = p.base.copy()
        keep[pos] = True
        nominal[pos] = np.clip(raw[take] / transmission[take], 0., 255.)
    pool.add('flat_nominal', nominal, preserve=keep)

    profiles = [model for side, raw, trans in sides
                if (model := _profile(side, raw, trans, p.opacity)) is not None]
    corrected = p.base
    calibrated = []
    for model in profiles:
        if not any(_agree(model, other) for other in profiles):
            continue
        side, ids = model.side, model.ids
        pos = side.y[ids], side.x[ids]
        d = side.d[ids]
        # Invert measured transmission on the raw scan. Suppress unsupported
        # depths, strong steps in the artwork and saturated, unreliable ratios.
        response = model.baseline + model.bias
        estimate = p.raw[pos] / np.maximum(.20, response)
        use = scene.writable[pos] & ~keep[pos] & model.steady & (abs(d) < 1.85)
        use &= (abs(model.bias) > .004) & (response > .23) & (response < 1.10)
        use &= (abs(estimate - model.predicted) < 9.) & (abs(estimate-p.base[pos]) < 46.)
        if not use.any():
            continue
        if corrected is p.base:
            corrected = p.base.copy()
        calibrated.append(side.index)
        corrected[side.y[ids[use]], side.x[ids[use]]] = np.clip(estimate[use], 0., 255.)
    stats['flat_transfer_sides'] = calibrated
    pool.add('flat_transfer', corrected)
