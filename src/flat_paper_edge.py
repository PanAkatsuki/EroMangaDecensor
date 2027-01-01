"""Find a narrow, repeated trough where the paper clips the bright fringe."""
import numpy as np

from engine55 import SIGMA
from flat_optics import _transition


def proposal(side, patch, free, now):
    """Return the remaining lift, measured along the actual sloping boundary."""
    if side.length < 28.:
        return
    span = np.ptp(np.asarray(patch.contour.vertices) @ side.normal)
    if not 6. <= span <= min(26., .5*side.length):
        return
    t, d = side.t, side.d
    loc = side.y, side.x
    raw, base = patch.raw[loc], patch.base[loc]
    band = free & (d > -.5) & (d < 1.6) & (base >= 182.) & (base <= 248.)
    ids = np.flatnonzero(band)
    if len(ids) < 8:
        return

    # Look for overshoot in the raw transfer before the inverse clips.
    # A pencil line by itself cannot explain a brighter-than-white lobe.
    excess = raw - 255.*_transition(d, 0., SIGMA, patch.opacity)
    crest = free & (d > -1.4) & (d < -.03) & (excess > 3.)
    if crest.sum() < 3:
        return

    # Contour samples are sorted by tangent coordinate. Gather a local
    # strip for each candidate, keeping memory linear on long selections.
    u, z = t[ids], d[ids]
    lo, hi = np.searchsorted(t, [u-4., u+4.])
    j = lo[:, None] + np.arange((hi-lo).max())
    valid = j < hi[:, None]
    j = np.minimum(j, len(t)-1)
    gap = abs(t[j]-u[:, None])
    depth = d[j]-z[:, None]
    close = valid & free[j] & (gap < 1.85)
    outer = close & (d[j] < -.5) & (d[j] > -2.65)
    inner = (valid & free[j] & (gap < 2.4) & (d[j] > 1.65) &
             (d[j] < 2.68) & (depth > .54))

    def middle(mask):
        values = np.sort(np.where(mask, base[j], 0.), axis=1)
        count = mask.sum(1)
        rows = np.arange(len(ids))
        low = values[rows, -1-(count//2)]
        high = values[rows, -1-((np.maximum(1, count)-1)//2)]
        return .5*(low+high), count

    paper, count = middle(outer)
    fill, inside = middle(inner)
    stable = ((count >= 3) & (paper >= 240.) &
              ((outer & (abs(base[j]-paper[:, None]) < 7.)).sum(1) >= .65*count))
    returns = (inside >= 2) & (fill >= paper-26.)
    # Where ink closes in, the first inner pixel can still show paper.
    # Only use it to bound a shallower correction, never to prove a run.
    shoulder, n = middle(close & (depth > .66) & (depth < 1.34))
    tail = (z < .6) & (n >= 2) & (shoulder >= paper-26.)

    # Require two adjacent depressed samples and a repeated overshoot in
    # the same short stretch. A solitary dim row or a new fill is not a rim.
    paired = (valid & band[j] & (gap < .72) & (abs(depth) > .8) &
              (abs(depth) < 1.5) & (base[j] < paper[:, None]-7.)).any(1)
    dip = stable & returns & (paper-base[ids] > 9.)
    anchor = dip & paired & (paper >= 249.) & (z < .6)
    if anchor.sum() < 3:
        return

    def nearby(points, radius):
        return np.searchsorted(points, u+radius) - np.searchsorted(points, u-radius)

    supported = (nearby(u[anchor], 10.) >= 3) & (nearby(t[crest], 14.) >= 3)
    # A nearby parallel pencil stroke must not borrow proof from the
    # end of a real halo. Single dips need a local matching crest.
    local = valid & crest[j] & (gap < 1.65)
    confirmed = paired | ((z < 1.15) & local.any(1))
    # Allow one missing observation *between* two confirmed dips at
    # matching depth, without extending a run into an adjacent stroke.
    flank = np.zeros(len(t), bool)
    flank[ids] = confirmed & stable & (returns | tail)
    adjacent = valid & flank[j] & (abs(depth) < .45) & (gap < 1.5)
    both = (adjacent & (t[j] < u[:, None])).any(1) & (adjacent & (t[j] > u[:, None])).any(1)
    supported &= confirmed | both
    # A passing line may block the distant paper. Only admit a short
    # shoulder if paper is still visible directly against this edge.
    rim = close & (d[j] < -.45) & (d[j] > -1.5) & (base[j] >= 241.)
    immediate = (rim & (gap < .75)).any(1) & (rim.sum(1) >= 2)
    short = ~stable & paired & immediate & (inside >= 2) & (fill >= 224.)
    guide = np.minimum(paper, np.where(returns, fill, shoulder))
    guide[short] = np.minimum(fill[short], 241.)
    # Cap the lift using *other* samples at comparable normal depth, then
    # subtract any brightening that prior modules have already applied.
    peer = (valid & band[j] & (gap > .8) & (abs(depth) < .48) &
            (base[j] < paper[:, None]-5.))
    # A pencil stroke can start exactly where a run ends. Preserve it
    # from the first sample if its tone continues beyond the evidence.
    flank[ids] = confirmed | both
    continuation = (valid & band[j] & ~flank[j] & (gap > .65) &
                    (abs(depth) < .75) & (abs(base[j]-base[ids, None]) < 6.))
    supported &= (continuation.sum(1) < 2) | both
    typical, votes = middle(peer)
    remaining = guide-now[ids]
    visible = supported & stable & (returns | tail) & (remaining > 10.)
    supported &= nearby(u[visible], 4.5) >= 3
    paper = np.where(short, 241., paper)
    budget = np.minimum(55., 1.3*(paper-typical)+3.) - np.maximum(0., now[ids]-base[ids])
    lift = np.minimum(budget, .88*(remaining-1.))
    take = (supported & ((stable & (returns | tail)) | short) & (votes >= 2) &
            (remaining > 5.) & (now[ids] >= base[ids]-2.) & (lift > 1.))
    if take.any():
        return ids[take], lift[take]
