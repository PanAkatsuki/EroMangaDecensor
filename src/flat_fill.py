"""Independent noise and paper proposals from the same unsharpened field."""
import cv2
import numpy as np

from flat_detail import interior_power
from local_screen import unit


def _noise(raw, inside, opacity):
    """A diagonal Haar detail rejects constant tones and linear ramps."""
    cells = inside[:-1, :-1] & inside[:-1, 1:] & inside[1:, :-1] & inside[1:, 1:]
    if np.count_nonzero(cells) < 16:
        return 0.
    d = (raw[1:, 1:] - raw[:-1, 1:]) - (raw[1:, :-1] - raw[:-1, :-1])
    return float(np.median(np.abs(d[cells])) * .7413 / max(.08, 1. - opacity))


def _stock(values):
    if values.size < 20:
        return None
    white = float(np.percentile(values, 75))
    if white < 252. or np.median(abs(values - white)) > 3.5:
        return None
    return white


def _paper(src, depth):
    candidates = (depth < -2.) & (depth > -8.) & (src >= 245.)
    return _stock(src[candidates])


def _blur(data, sigma):
    return cv2.GaussianBlur(data, (0, 0), sigma)


def _local_noise(src, depth, valid, noise):
    """Use actual fill energy after clipping, never the seam or padded cells."""
    delta = .5 * ((src[1:, 1:] - src[1:, :-1]) - (src[:-1, 1:] - src[:-1, :-1]))
    measurement = interior_power(delta, valid & (depth > 1.5))
    if measurement is None:
        return noise
    power, count = measurement
    # Avoid following sampling fluctuations in an otherwise uniform field.
    trust = unit((count - 16.) / 52.)
    trust *= unit(abs(power - noise) / max(.9, .4 * noise))
    return noise + trust * (power - noise)


def _ridges(src, small, valid, sigma):
    """Protect faint coherent highlights and pen strokes below the ink floor."""
    residual = np.where(valid, src - small, 0.)
    signed = np.sign(residual) * (abs(residual) > np.maximum(1.65, sigma))
    votes = np.zeros_like(signed)
    for dy, dx in ((1, 0), (0, 1), (1, 1), (1, -1)):
        kernel = np.zeros((7, 7), 'f')
        t = np.arange(-3, 4)
        kernel[3 + dy*t, 3 + dx*t] = 1.
        count = cv2.filter2D(signed, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        np.maximum(votes, count * np.sign(residual), out=votes)
    return (votes >= 5.) & (abs(residual) > .4 * sigma)


def _statistics(src, valid, noise):
    # Mask before convolution. A protected stroke or padded image border
    # must not darken an adjacent fill through the Gaussian support.
    weight = valid.astype('f')
    signal = src * weight
    small_mass = _blur(weight, .84)
    plane_mass = _blur(weight, 1.75)
    small = _blur(signal, .84) / np.maximum(.01, small_mass)
    plane = _blur(signal, 1.75) / np.maximum(.01, plane_mass)
    power = _blur(weight * (src - small) ** 2, 1.15)
    spread = np.sqrt(np.maximum(0., power) / np.maximum(.01, _blur(weight, 1.15)))
    slope = np.hypot(cv2.Sobel(small, cv2.CV_32F, 1, 0),
                     cv2.Sobel(small, cv2.CV_32F, 0, 1)) * .125
    sigma = np.clip(noise, 1.2, 9.)
    confidence = unit((plane_mass - .66) / .28)
    confidence *= unit((2. * sigma + 2. - spread) / (sigma + 1.))
    confidence *= unit((1.7 * sigma + 3. - abs(small - plane)) / (sigma + 2.))
    confidence *= unit((2. * sigma + 4. - slope) / (sigma + 3.))
    confidence *= unit((src - 28.) / 44.)
    confidence *= unit((3.2 * sigma + 2. - abs(src - small)) / (1.6 * sigma + 1.))
    # Excessive high frequency power can be a printed pattern.
    confidence *= unit((17. - noise) / 7.)
    confidence[_ridges(src, small, valid, sigma)] = 0.
    return small, plane, confidence, sigma


def _connected(src, small, depth, valid, sigma):
    """Estimate the stock independently on each connected bright area."""
    exterior = valid & (depth < -2.) & (depth > -8.)
    if np.count_nonzero(exterior & (src >= 252.)) < 5:
        return None, None
    tolerance = np.minimum(8., 2.2 + sigma)
    bright = valid & (small >= 252. - tolerance) & (src > 234.)
    count, labels = cv2.connectedComponents(bright.astype('uint8'), connectivity=8)
    # A large adjacent gray field must not invalidate a smaller patch of
    # real paper before each shoulder gets a chance to constrain it.
    seeds = bright & exterior & (src >= 245.) & (small >= 251.5)
    ids = labels[seeds]
    counts = np.bincount(ids, minlength=count)
    offsets = np.cumsum(counts)
    order = np.argsort(ids, kind='stable')
    values = src[seeds][order]
    levels = np.zeros(count, 'f')
    for index in np.flatnonzero(counts >= 20):
        end = offsets[index]
        group = slice(end - counts[index], end)
        levels[index] = _stock(values[group]) or 0.
    if not levels.any():
        return None, None
    # Refine connectivity at each measured brightness. A gray bridge
    # that passed the initial search cannot carry white across an ink gap.
    white = levels[labels]
    bright &= (white > 0.) & (small >= white - tolerance) & (src > white - 18.)
    count, labels = cv2.connectedComponents(bright.astype('uint8'), connectivity=8)
    seeds = bright & exterior & (src >= white - 3.)
    trusted = np.bincount(labels[seeds], minlength=count) >= 20
    if not trusted.any():
        return None, None
    return np.where(trusted[labels], white, 0.), float(np.median(white[seeds & trusted[labels]]))


def _paper_limit(src, depth, valid, white):
    """Cap each connected stock estimate by the closest real shoulder.

    Two pale tones can belong to a single connected component. Include
    gray shoulder samples in the search so they can veto distant white.
    """
    seeds = valid & (depth < -2.) & (depth > -8.) & (src >= 235.)
    _, labels = cv2.distanceTransformWithLabels(
        (~seeds).astype('uint8'), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    # A masked median over the four possible paper levels. Do not project
    # a single speck down an entire column, or interpolate across gray.
    def count(mask):
        return cv2.boxFilter(mask.astype('f'), -1, (5, 5), normalize=False,
                             borderType=cv2.BORDER_CONSTANT)
    half = .5 * count(seeds)[seeds]
    cap = np.zeros(half.shape, 'f')
    for level in range(252, 256):
        support = count(seeds & (src >= level - .5))[seeds]
        cap[(half >= 3.) & (support > half)] = level
    stock = np.zeros(int(labels.max()) + 1, 'f')
    stock[labels[seeds]] = cap
    local = stock[labels]
    return np.where(local >= 252., np.minimum(local, white), 0.)


def propose(src, current, dist, valid, writable, noise, attenuation, stats=None):
    """Return sequential snapshots for the inspector without summing deltas."""
    src = np.asarray(src, dtype='f')
    if stats is not None:
        stats['flat_paper_guard_pixels'] = 0
    noise = _local_noise(src, dist, valid, noise)
    small, plane, confidence, sigma = _statistics(src, valid, noise)
    amount = confidence * unit((noise - .7) / 2.) * unit((dist - .32) / 1.75) * attenuation
    smooth = src + amount * (.78 * plane + .22 * small - src)
    take = writable & valid & (amount > 0.) & (np.rint(smooth) != np.rint(current))
    out = np.where(take, smooth, current) if take.any() else current
    white, reference = _connected(src, small, dist, valid, sigma)
    if white is None:
        return out, out, None
    weight = confidence * unit((small - white + 6.) / 4.) * unit((plane - white + 9.) / 6.)
    weight *= unit((src - white + 17.) / 10.) * unit((dist + .65) / 1.6)
    limit = _paper_limit(src, dist, valid, white)
    target = src + weight * np.maximum(0., limit - src)
    take = writable & valid & (limit > 0.) & (weight > 0.) & (np.rint(target) > np.rint(out))
    if stats is not None:
        uncapped = src + weight * np.maximum(0., white - src)
        guarded = writable & valid & ~take & (np.rint(uncapped) > np.rint(out))
        stats['flat_paper_guard_pixels'] = int(np.count_nonzero(guarded & (white > limit)))
    final = np.where(take, target, out) if take.any() else out
    return out, final, reference
