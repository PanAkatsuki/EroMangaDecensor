"""Independent measurements of a local lattice, for noisy screen interiors only."""
from functools import lru_cache
import math

import cv2
import numpy as np

from local_screen import unit


@lru_cache(maxsize=48)
def _probes(radius, waves):
    """Fit a plane and two sinusoids on disjoint subsets, leaving the center out.

    Each subset must predict constants and both waves with modest leverage.
    No title, page coordinates, orientation or fixed dot pitch enters the model.
    """
    y, x = np.mgrid[-radius:radius+1, -radius:radius+1]
    r2 = x*x + y*y
    cols = [np.ones_like(x), x / radius, y / radius]
    for fx, fy in waves:
        phase = 2 * np.pi * (x * fx + y * fy)
        cols.extend([np.cos(phase), np.sin(phase)])
    design = np.stack(cols, -1)
    center = design[radius, radius]
    # Avoid a checkerboard split, which aliases diagonal dot patterns.
    select = ((x*x + 3*y*y + 2*x*y + 3*x + y) % 7) < 3
    kernels = []
    for half in (select, ~select):
        used = half & (r2 > 0) & (r2 <= radius**2)
        basis = design[used]
        weights = np.exp(-r2[used] / radius**2)
        root = np.sqrt(weights)
        projection = (center @ np.linalg.pinv(basis * root[:, None], rcond=1e-5)) * root
        if (np.linalg.norm(projection) > .75 or
                np.max(abs(projection @ basis - center)) > 1.e-4):
            return None
        kernel = np.zeros_like(x, dtype=np.float32)
        kernel[used] = projection
        kernels.append(kernel)
    return tuple(kernels)


def predict(src, fit, depth, usable, fade, coeff, amp, sigma, noise,
            precision, strength, delta, report):
    """Improve a confirmed correction, never manufacture evidence for a missing grid."""
    radius = max(6, min(9, math.ceil(1.85 * fit.period)))
    core = (depth > radius + 1.) & (fade > .99) & (strength > .05)
    if core.sum() < 32:
        return delta
    waves = tuple(tuple(float(v) for v in wave) for wave in fit.waves)
    kernels = _probes(radius, waves)
    if kernels is None:
        return delta
    # Exclude background, gaps in a polygon and locked foreground from every fit.
    size = 2 * radius + 1
    support = cv2.erode(((usable > .95) & (fade > .99) & (src > 38.)).astype('uint8'),
                        np.ones((size, size), np.uint8), borderType=cv2.BORDER_CONSTANT,
                        borderValue=0)
    core &= support.astype(bool)
    # A stroke can inflate the local noise estimate several pixels past
    # its visible outline. Cross-check the darkest sample in the full kernel.
    minimum = cv2.erode(src, np.ones((size, size), np.uint8))
    local_mean = cv2.blur(src, (size, size))
    core &= (local_mean - minimum < 2.9 * amp + 3. * np.maximum(precision, 2.))
    if not core.any():
        return delta
    a,b,c,d = coeff
    weaker = np.sqrt(np.minimum(a*a+b*b, c*c+d*d))
    floor = np.hypot(noise, precision)
    confidence = unit((weaker - .6*sigma) / np.maximum(2., .75*sigma))
    confidence *= unit((sigma - floor - .7) / np.maximum(2., .5*floor))
    confidence *= unit((src - 40.) / 30.) * unit((250. - src) / 16.)
    confidence *= unit((depth - radius - 1.) / max(1., fit.period))
    confidence *= core
    if not np.any(confidence):
        return delta
    left, right = (cv2.filter2D(src, -1, k) for k in kernels)
    predicted = .5 * (left + right)
    residual = predicted - src
    # A single line or hard transition must not be smoothed merely because its
    # surroundings are periodic. Require agreement at the point and nearby.
    tolerance = np.clip(sigma, 1., 12.)
    mismatch = abs(left-right)
    confidence *= unit((2.25*tolerance - mismatch) / (1.5*tolerance))
    confidence *= unit((2.*tolerance - cv2.blur(mismatch, (3,3))) / tolerance)
    confidence *= unit((2.8*tolerance - abs(residual)) / (1.4*tolerance))
    confidence *= unit((1.9*tolerance - abs(residual-delta)) / tolerance)
    weight = .7 * confidence
    proposal = delta + weight * np.clip(residual - delta, -tolerance, tolerance)
    changed = np.rint(src+strength*proposal) != np.rint(src+strength*delta)
    report['phase_predict_pixels'] = int(changed.sum())
    return proposal
