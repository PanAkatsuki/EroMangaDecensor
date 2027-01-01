"""Read-only measurements shared by all Flat estimators for one real tile."""
from dataclasses import dataclass

import cv2
import numpy as np

import flat_detail
import flat_short
from flat_fill import _noise
import pixel_trace as audit


@dataclass(frozen=True)
class Patch:
    raw: np.ndarray
    base: np.ndarray
    coverage: np.ndarray
    dist: np.ndarray
    opacity: float
    contour: object
    owned: np.ndarray


@dataclass(frozen=True)
class Scene:
    patch: Patch
    protected: np.ndarray
    crossing: np.ndarray
    reference: np.ndarray
    writable: np.ndarray
    noise: float
    attenuation: object
    support: dict


def measure(patch, valid, stats):
    signal = np.asarray(patch.raw, dtype='f')
    src = np.asarray(patch.base, dtype='f')
    depth, alpha = patch.dist, patch.opacity
    inside = valid & (depth > 1.45) & (patch.coverage > .92) & (src > 38.)
    noise = _noise(signal, inside, alpha)
    crossing = flat_detail.crossings(src, depth, patch.contour, noise)
    protected = flat_detail.lines(src, depth, noise) | crossing
    reference = valid & ~protected
    writable = patch.owned & ~protected
    attenuation, ref = flat_detail.match(signal, src, depth, alpha, inside, reference,
                                         noise, stats=stats)
    stats.update(flat_noise=round(noise, 3),
                 flat_lines_pixels=int((patch.owned & protected).sum()),
                 flat_strokes_hard=int((patch.owned & crossing).sum()),
                 flat_noise_outside=None if ref is None else round(ref, 3))
    audit.record('flat_lines')
    support = {}
    if patch.contour is not None:
        support = flat_short.collect(patch.contour, depth, protected, writable)
        if support and .12 < alpha < .86:
            stats['flat_short_sides'] = sorted(support)
    return Scene(patch, protected, crossing, reference, writable, noise, attenuation, support)


def shoulders(scene, indices):
    """Independently validate candidates against two quiet flanks.

    Regress only in the normal direction. Ignore the entire transition
    (including the pixel under test), border overrides and padded samples.
    A step in the artwork or high local variance makes this judge abstain.
    The estimate is used for ranking only, never painted onto the page.
    """
    patch = scene.patch
    d = patch.dist.astype('f', copy=False)
    src = np.asarray(patch.base, dtype='f')
    use = scene.reference & (np.abs(d) > 2.35) & (np.abs(d) < 6.) & (src > 64.)

    def total(a):
        values = cv2.boxFilter(a, -1, (13, 13), normalize=False, borderType=cv2.BORDER_CONSTANT)
        return values.ravel()[indices]

    def sample(mask):
        w = mask.astype('f')
        n = total(w)
        div = np.maximum(n, 1.)
        t = total(w * d) / div
        z = total(w * src) / div
        var = np.maximum(0., total(w * src * src) / div - z * z)
        return t, z, np.sqrt(var), n

    a, lo, sa, na = sample(use & (d < 0.))
    b, hi, sb, nb = sample(use & (d > 0.))
    target = lo + (hi - lo) * np.clip((d.ravel()[indices] - a) / np.maximum(1., b - a), 0., 1.)
    scatter = np.maximum(sa, sb)
    reliability = np.clip((np.minimum(na, nb) - 5.) / 10., 0., 1.)
    reliability *= np.clip((5. - scatter) / 3., 0., 1.)
    reliability *= np.clip((12. - np.abs(hi - lo)) / 7., 0., 1.)
    return target, scatter, reliability


def corroborate(scene, indices, shared, target, scatter, confidence):
    """Break ties with samples along the actual contour normal.

    Near tight corners an axis-aligned box can mix several sides. Compare
    independent short tangential strips and retain a one-sided witness
    with reduced confidence if a pen stroke obstructs the other side.
    """
    p = scene.patch
    h, w = p.base.shape
    lookup = np.full((h, w), -1, np.int32)
    lookup.flat[indices[shared]] = np.flatnonzero(shared)
    offsets = np.tile(np.arange(-2, 3), 3)[:, None]
    depths = np.repeat(np.arange(3., 6.), 5)[:, None]

    for side in p.contour.sides:
        loc = lookup[side.y, side.x]
        use = loc >= 0
        if not use.any():
            continue
        dest = loc[use]
        nx, ny = side.normal
        d = side.d[use]

        def flank(sign):
            step = sign*depths - d
            x = np.rint(side.x[use] + nx*step - ny*offsets).astype(int)
            y = np.rint(side.y[use] + ny*step + nx*offsets).astype(int)
            valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            x, y = x.clip(0, w-1), y.clip(0, h-1)
            valid &= scene.reference[y, x] & (sign*p.dist[y, x] > 2.25)
            values = np.where(valid, p.base[y, x], -255.)
            median = np.median(values, axis=0)
            dev = abs(values - median)
            sound = (median > 90.) & ((dev < 5.).sum(axis=0) >= 10)
            # Flat exterior paper is the only unattenuated measurement.
            # A measurable slope instead calls for two-sided interpolation.
            near, far = np.median(values[:5], axis=0), np.median(values[-5:], axis=0)
            flat = (abs(near-far) < .75) & ((dev < 2.5).sum(axis=0) >= 12)
            return median, np.median(dev, axis=0), sound, flat

        a, sa, left, plateau = flank(-1.)
        b, sb, right, _ = flank(1.)
        aligned = left & right & (abs(a - b) < 10.)
        single = left & ~right
        weight = np.where(aligned, 1., np.where(single, .57, 0.))
        good = (weight > confidence[dest]) | aligned
        take = dest[good]
        # A small exposure bias on perfectly uniform stock is common.
        # Fade into the interior gradually where its level differs.
        blend = np.where(plateau, np.clip(.05 + d*.08, 0., .25), .5 + d/8.)
        estimate = np.where(aligned, a + (b-a)*blend, a)
        target[take] = estimate[good]
        scatter[take] = np.where(aligned, np.maximum(sa, sb), sa)[good]
        confidence[take] = weight[good]
