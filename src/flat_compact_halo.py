"""Recover clipped bright rims and their inner shadows on small Flat marks."""
import cv2
import numpy as np

from flat_compact import _coordinates


def _paper(patch, valid, free, y, x):
    """Estimate the paper locally, including at a turn between two sides."""
    outer = valid & (patch.dist < -2.15) & (patch.dist > -5.5)
    b, a = np.nonzero(outer)
    if len(a) < 12:
        return
    # This pass is bounded to compact contours. Include occluded positions
    # in the denominator so a gap in hatching cannot act as flat paper.
    near = ((y[:, None]-b)**2 + (x[:, None]-a)**2 <= 6.5**2)
    donors = near & free[b, a]
    values = np.sort(np.where(donors, patch.raw[b, a], -1.), axis=1)
    level = values[np.arange(len(x)), -1-donors.sum(1)//2]
    good = donors & (abs(patch.raw[b, a]-level[:, None]) <= 5.)
    support = good.sum(1)
    available = (level >= 125.) & (level <= 247.)
    stable = available & (support >= 9) & (support >= .63*near.sum(1))
    partial = (available & (support >= 12) & (support >= .45*near.sum(1)) &
               (support >= .60*donors.sum(1)))
    return level, stable, partial


def residuals(patch, current, result, protected):
    """Use independent paper and raw-transfer evidence on unclaimed pixels."""
    valid = patch.contour.valid
    if patch.contour.border_fixed is not None:
        valid = valid & ~patch.contour.border_fixed
    free = valid & ~protected
    y, x = np.nonzero(free & (patch.dist > -1.75) & (patch.dist < 3.2))
    if len(x) < 12:
        return
    pos = y, x
    d = patch.dist[pos]
    z = patch.base[pos]
    raw = patch.raw[pos]
    transmission = 1. - patch.opacity*patch.coverage[pos]
    # Detect clipping before inversion. An ordinary white highlight by
    # itself cannot exceed the transmitted value of a white pixel.
    excess = raw - 255.*transmission
    clipped = (excess > 3.) & (d > -1.4) & (d < 1.1)
    if clipped.sum() < 3:
        return
    paper = _paper(patch, valid, free, y, x)
    if paper is None:
        return
    ref, stable, partial = paper
    side, arc, length = _coordinates(x, y, patch.contour.vertices)
    gap = abs(arc[:, None]-arc)
    gap = np.minimum(gap, length-gap)
    r2 = (x[:, None]-x)**2 + (y[:, None]-y)**2
    near = (gap < 4.5) & (r2 <= 25) & (abs(ref[:, None]-ref) <= 7.)
    peak = clipped & stable & (z > ref+8.)
    cluster = ((near & peak).sum(1) >= 3) & ((near & peak & (gap > 1.4)).any(1))
    if not cluster.any():
        return

    # The core can be mostly ink in a tiny box. Look for a short return
    # to the exterior tone nearby. Never transfer the tone across a step.
    shoulder = near & (r2 > 0) & (d > 1.08) & (abs(z-ref[:, None]) <= 16.)
    returns = shoulder.sum(1) >= 2
    writable = patch.owned[pos] & (result[pos] == current[pos])
    remaining = current[pos]-ref
    initial = z-ref
    consistent = (initial*remaining > 0.) & (abs(remaining) <= abs(initial)+2.)
    # Only a saturated sample may use a partial paper estimate where
    # ink crosses the outside strip. Confirm it against nearby clean runs.
    local = near & cluster & stable
    clipped_run = ((clipped & partial) | ((excess > 1.5) & (d < 1.) & stable))
    clipped_run &= local.sum(1) >= 2
    along = (gap <= 7.) & (r2 < 64) & (abs(ref[:, None]-ref) <= 6.)
    # Don't extrapolate beyond the measured end of a fringe. At a vertex
    # independent observations on the adjoining side can take its place.
    anchor = along & clipped_run & stable
    same = side[:, None] == side
    ahead = (anchor & same & (arc >= arc[:, None])).any(1)
    behind = (anchor & same & (arc <= arc[:, None])).any(1)
    turn = (anchor & ~same).sum(1) >= 2
    supported = ((ahead & behind) | turn) & (anchor.sum(1) >= 3)
    # On a corner, the clipped crest can end on one side while the dark
    # fringe continues along the next. Check for both polarities on each
    # normal to avoid extending a real highlight or a neighboring stroke.
    high = (stable & (d < 1.) & (initial > 5.) & (raw > ref*transmission+3.))
    dip = (stable & (d > -.65) & (d < 1.42) & (initial < -7.) &
           (initial > -.28*ref) & (raw < ref*transmission-3.))
    across = near & (gap < .8) & (r2 <= 9) & (d[:, None]-d > .65)
    paired = (across & high).any(1)
    bracket = (across.T & dip).any(1)
    aligned = (near & (gap < .65) & peak).any(1)
    between = ((r2 <= 4) & (r2 > 0) & (excess > 1.5) & (d < 2.65)).sum(1) >= 3
    tail = (d < 2.65) & ((excess > 1.5) | (between & (initial > 9.)))
    # The interior shoulder may vanish into ink near a tip. A small patch
    # of overexposed exterior paper can still be bounded from outside.
    ink = (patch.base < 125.) & (patch.dist > 0.) & valid
    pen = cv2.dilate(ink.astype('uint8'), np.ones((7, 7), 'uint8'))[pos] > 0
    haze = (stable & (d < .4) & (initial > 7.) & (raw > ref*transmission+5.))
    outer = (haze & ((pen & ~returns) | supported) & ((near & haze & (d < -.55)).sum(1) >= 3) &
             ((gap < 2.6) & (r2 <= 10) & peak).any(1))
    bright = (remaining > 4.) & (clipped_run | outer |
             (stable & supported & returns & ((high & (aligned | bracket)) | tail)))
    peers = near & (gap > .72) & (abs(d[:, None]-d) < 1.) & dip
    back = shoulder & (r2 <= 10) & (gap <= 2.3)
    near_ink = cv2.erode(np.asarray(patch.base, dtype='f'), np.ones((3, 3), 'uint8')) < 125.
    dark = (dip & paired & supported & returns & (remaining < -5.) & (peers.sum(1) >= 2) &
            back.any(1) & ~near_ink[pos])
    take = writable & consistent & (dark | bright)
    if not take.any():
        return
    budget = np.where(dark, 48., 32.) - np.maximum(0., abs(initial)-abs(remaining))
    amount = np.minimum(budget, .91*(abs(remaining)-1.))
    take &= amount > 1.
    if take.any():
        new = current[pos]-np.sign(remaining)*amount
        return y[take], x[take], new[take], side[take]
