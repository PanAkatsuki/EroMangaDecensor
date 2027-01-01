"""Directional line guards and noise matching for the Flat pipeline."""
import cv2
import numpy as np
from local_screen import unit


def lines(pixels,depth,noise):
    """Follow a ridge across the seam only when it also exists away from it."""
    tone=np.asarray(pixels,dtype='f')
    if min(tone.shape)<7:
        return tone<54.
    h,w=tone.shape
    patch=cv2.copyMakeBorder(tone,3,3,3,3,cv2.BORDER_REFLECT_101)
    at=lambda y,x:patch[3+y:3+y+h,3+x:3+x+w]
    guard=tone<54.
    # A ridge needs contrast on *both* sides. A single shadow step and
    # the normal transition across a bar do not meet this condition.
    threshold=np.clip(3.1*noise,13.,38.)
    for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
        left=np.maximum(at(2*dx,-2*dy),at(3*dx,-3*dy))
        right=np.maximum(at(-2*dx,2*dy),at(-3*dx,3*dy))
        ridge=np.minimum(left,right)-tone
        evidence=(ridge>threshold)&(np.abs(depth)>2.2)
        # Count evidence along the stroke with one pixel of tolerance
        # for oblique outlines. Require continuity beyond the narrow band.
        k=np.zeros((9,9),np.uint8)
        for v in range(-4,5):
            k[4+v*dy,4+v*dx]=1
        votes=cv2.filter2D(evidence.astype('f'),-1,k,borderType=cv2.BORDER_CONSTANT)
        # In the potential ringing band, require a real crossing rather
        # than a parallel ridge. Otherwise the guard hides the seam itself.
        across=cv2.filter2D((evidence&(depth<0)).astype('f'),-1,k,borderType=cv2.BORDER_CONSTANT)
        crossing=(across>=1)&(votes-across>=1)
        chain=(votes>=3)&(ridge>threshold*.72)
        chain &= (abs(depth)>2.35)|crossing|(ridge>57.)
        # Do not dilate along a bar. Only protect antialiased pixels
        # that are also darker than their local background.
        guard |= chain | (((abs(depth)>2.35)|(ridge>45.))&(ridge>threshold*.35)&(cv2.dilate(chain.astype('uint8'),np.ones((3,3),'uint8'))>0))
    return guard


def crossings(src, depth, contour, noise):
    """Track ink through both shoulders, regardless of the stroke angle."""
    ink = np.zeros(src.shape, np.uint8)
    if contour is None:
        return ink.view(bool)
    floor = max(9., 2.3 * noise)
    h, w = src.shape
    owner = np.zeros((h, w), np.int32)
    # Every side has a constant normal. Enumerate its same-depth raster
    # offsets once, then gather only actual neighbors on that segment.
    dy, dx = np.mgrid[-11:12, -11:12]
    for side in contour.sides:
        if len(side.t) < 64:
            continue
        nx, ny = side.normal
        aligned = (abs(nx * dx + ny * dy) < .25) & (abs(ny * dx - nx * dy) < 10.5)
        y, x = side.y, side.x
        owner[y, x] = side.index + 1
        # A repeated normal profile affects all peers. A crossing stroke
        # forms a darker, connected trace after this comparison.
        yy = y[:, None] + dy[aligned]
        xx = x[:, None] + dx[aligned]
        peers = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        np.clip(yy, 0, h - 1, out=yy)
        np.clip(xx, 0, w - 1, out=xx)
        peers &= owner[yy, xx] == side.index + 1
        darker = src[y, x, None] + floor < src[yy, xx]
        support = peers.sum(axis=1)
        ink[y, x] = (support >= 4) & ((peers & darker).sum(axis=1) > .54 * support)
    if not ink.any():
        return ink.view(bool)
    # A parallel shadow or isolated dots cannot qualify.
    count, labels = cv2.connectedComponents(ink, connectivity=8)
    y, x = np.nonzero(ink)
    ids, d = labels[y, x], depth[y, x]
    inner = np.bincount(ids[d > 2.45], minlength=count)
    outer = np.bincount(ids[d < -2.2], minlength=count)
    confirmed = (inner >= 2) & (outer >= 2)
    return confirmed[labels]


def _power(delta,mask,radius,limit):
    """Estimate local noise energy using only complete 2x2 Haar cells."""
    cell=mask[1:,1:]&mask[1:,:-1]&mask[:-1,1:]&mask[:-1,:-1]
    if cell.sum()<24:
        return None
    def total(data):
        field=np.zeros(mask.shape,'f')
        field[1:,1:]=data
        return cv2.boxFilter(field,-1,(radius*2+1,)*2,normalize=False,borderType=cv2.BORDER_CONSTANT)
    count=total(cell)
    power=total(np.where(cell,np.minimum(delta**2,limit**2),0.))
    return np.sqrt(np.maximum(power,0.)/np.maximum(count,1.)),count


def interior_power(delta, valid):
    """Suppress isolated high responses at a step between clean tones.

    A diagonal step can dominate the squared energy of an entire 13x13
    patch. A five-pixel local median bounds its influence without tying
    a noisy part of the fill to a quiet majority elsewhere.
    """
    cells = valid[1:, 1:] & valid[1:, :-1] & valid[:-1, 1:] & valid[:-1, :-1]
    typical = cv2.medianBlur(np.where(cells, abs(delta), 0.).astype('f'), 5)
    return _power(delta, valid, 6, np.minimum(24., 6. * typical))


def match(raw, src, dist, opacity, inside, valid, noise, stats=None):
    """Compare local Haar energy with the nearest well-sampled shoulder."""
    raw = np.asarray(raw, dtype='f')
    outside = (dist < -2.3) & (dist > -10.) & (src > 44.) & valid
    diff = .5 * ((raw[1:, 1:] - raw[1:, :-1]) - (raw[:-1, 1:] - raw[:-1, :-1]))
    ok = outside[1:, 1:] & outside[1:, :-1] & outside[:-1, 1:] & outside[:-1, :-1]
    if stats is not None:
        stats['flat_noise_local_pixels'] = 0
    if ok.sum() < 32:
        return 1., None
    ref = float(np.median(abs(diff[ok])) * 1.4826)
    # A smooth majority can drive the global median all the way to zero.
    # Keep the clipping limit independent of this median for both estimates.
    # Clip isolated edge responses before extrapolating. A high-contrast
    # step through an otherwise clean shoulder is not page grain.
    detail = np.where(ok, abs(diff), 0.).astype('f')
    cap = np.clip(4.3 * cv2.medianBlur(detail, 5), 2., 24.)
    ext_power, ext_n = _power(diff, outside, 10, cap)
    core = interior_power(diff / max(.05, 1. - opacity), inside & valid)
    if core is None:
        return 1., ref
    core_power, core_n = core
    local = noise + unit((core_n - 16.) / 52.) * (core_power - noise)
    if stats is not None:
        different = abs(local - noise) > max(1., noise * .4)
        stats['flat_noise_local_pixels'] = int(np.count_nonzero(inside & valid & different))

    # Carry the shoulder measurement beyond the support of the box filter.
    # Only the scalar noise level travels, never exterior tones or texture.
    seeds = outside & (ext_n >= 40.)
    near = ref
    if seeds.any():
        _, labels = cv2.distanceTransformWithLabels(
            (~seeds).astype('uint8'), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        levels = np.full(int(labels.max()) + 1, ref, 'f')
        levels[labels[seeds]] = ext_power[seeds]
        near = cv2.GaussianBlur(levels[labels], (0, 0), 2.2)
    ratio = np.maximum(near - .1, 0.) / np.maximum(local, .65)
    # Limit smoothing to the excess. Do not synthesize missing grain.
    return np.clip((1. - ratio) * 1.12 - .03, 0., 1.), ref
