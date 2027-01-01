"""Cross-check a repeated narrow trough on opposing sides of a Flat strip."""
import numpy as np


def _sections(side, patch, *, radius=.4):
    """Keep a single phase of a raster edge, on its closest row or column."""
    nx, ny = side.normal
    dy, dx = int(round(ny)), int(round(nx))
    if min(abs(nx), abs(ny)) > .24:
        return
    band = np.flatnonzero((side.d > 1.-radius) & (side.d < 1.+radius))
    if len(band) < 12:
        return
    y, x = side.y[band], side.x[band]
    h, w = patch.dist.shape
    step = np.arange(-3, 3)[:, None]
    yy, xx = y + dy*step, x + dx*step
    inside = ((yy >= 0) & (xx >= 0) & (yy < h) & (xx < w)).all(0)
    band = band[inside]
    pos = yy[:, inside], xx[:, inside]
    depth = patch.dist[pos]
    # All six samples must belong to this side, including at polygon turns.
    ok = (abs(depth-depth[3]-step*max(abs(nx), abs(ny))) < .18).all(0)
    return band, pos, ok


def _paper(patch, valid, side, band, depth):
    """Find a consensus on the outside, independently of the near shoulder."""
    y, x = side.y[band], side.x[band]
    nx, ny = side.normal
    rows = np.arange(-2, 3)[:, None, None]
    steps = np.arange(3, 6)[None, :, None] + depth
    gy = np.rint(y - steps*ny + rows*nx).astype(int)
    gx = np.rint(x - steps*nx - rows*ny).astype(int)
    h, w = valid.shape
    inside = (gy >= 0) & (gx >= 0) & (gy < h) & (gx < w)
    loc = gy.clip(0, h-1), gx.clip(0, w-1)
    samples = np.where(inside & valid[loc] & (patch.dist[loc] < -2.1), patch.raw[loc], -1.)
    paper = np.median(samples, axis=(0, 1))
    steady = (paper > 0.) & ((abs(samples-paper) <= 6.).sum(axis=(0, 1)) >= 10)
    return paper, steady


def _profile(side, patch, valid):
    nx, ny = side.normal
    drift = side.length * min(abs(nx), abs(ny))
    if drift >= .5:
        return
    sections = _sections(side, patch, radius=.32)
    if sections is None:
        return
    band, pos, ok = sections
    y, x, t = side.y[band], side.x[band], side.t[band]
    ok &= valid[pos][1:].all(0) & patch.owned[y, x]
    far, outer, peak, dip, inner, core = np.asarray(patch.base[pos], float)
    guide = .25*(outer + 2.*inner + core)
    # Compare the two flanks locally. Never sample another row to set
    # the target tone. A step, a crossing or saturated ink invalidates it.
    ok &= ((abs(outer-inner) < 27.) & (abs(inner-core) < 28.) &
           (abs(peak-guide) < 28.) & (dip > 110.) & (guide > 136.))
    deficit = guide-dip
    trough = ok & (deficit > 6.) & (deficit < .29*guide)
    peak_ok = ((peak > guide+3.) | (valid[pos][0] & (outer > far+3.) & (outer < far+34.)))
    paired = trough & peak_ok
    if (trough.sum() < max(8, .64*ok.sum()) or paired.sum() < max(5, .45*ok.sum())
            or np.ptp(t[paired]) < 12.):
        return
    # Require samples from more than one fill level. A single pencil
    # line beside an even paper strip does not qualify.
    if np.ptp(np.percentile(guide[paired], (10, 90))) < 12.:
        return
    support = np.searchsorted(t[trough], t+7.) - np.searchsorted(t[trough], t-7.)
    take = trough & (support >= 3)
    scale = np.median(deficit[trough]/guide[trough])
    if not take.any() or not .045 < scale < .24:
        return
    # The near shoulder can itself be bright. Use the more distant paper
    # as a ceiling when its neighbors agree. In a hatch, stay on this row.
    level, stable = _paper(patch, valid, side, band[take], 1.)
    guide = np.where(stable, np.minimum(guide[take], level), guide[take])
    start = np.array([x[paired], y[paired]])
    return scale, start, (band[take], guide)


def proposals(patch, protected):
    """Require compatible, spatially overlapping runs on both long sides."""
    valid = patch.contour.valid & ~protected
    if patch.contour.border_fixed is not None:
        valid &= ~patch.contour.border_fixed
    runs = []
    for side in patch.contour.sides:
        if side.length >= 24.:
            info = _profile(side, patch, valid)
            if info is not None:
                runs.append((side, *info))
    return {side.index: (*data, scale) for side, scale, _, data in _pairs(patch, runs)}


def _pairs(patch, runs):
    for side, scale, points, data in runs:
        n = np.array(side.normal)
        axis = np.array([n[1], -n[0]])
        u = axis @ points
        for other, ratio, across, _ in runs:
            if n @ other.normal > -.985 or not .5 < scale/ratio < 2.:
                continue
            # Compute the separation of the two *edges*, not the sample rows.
            a, b = (np.array(patch.contour.vertices[s.index]) for s in (side, other))
            distance = n @ (b-a)
            v = axis @ across
            overlap = min(u.max(), v.max()) - max(u.min(), v.min())
            if 6. < distance < .5*min(side.length, other.length) and overlap >= 10.:
                yield side, scale, points, data
                break


def _signature(side, patch, valid):
    """Estimate the relative error, without requiring two clean rows of paper."""
    sections = _sections(side, patch)
    if sections is None:
        return
    band, pos, ok = sections
    far, outer, peak, dip, inner, core = np.asarray(patch.base[pos], float)
    free = valid[pos]
    mid = .5*(outer+inner)
    # Measure the trough independently of its peak. A hard tone boundary,
    # a single pencil line, or a lone bright rule is not enough.
    usable = (ok & free[1:5].all(0) & (mid >= 128.) & (dip >= 110.) &
              (abs(outer-inner) <= 35.) & (abs(peak-mid) < 31.))
    ratio = (mid-dip)/np.maximum(1., mid)
    votes = usable & (ratio > .04) & (ratio < .30) & (dip < np.minimum(inner, peak)-4.)
    bright = ((peak > mid+3.) | (free[0] & (outer > far+4.) & (outer < far+32.)))
    paired = votes & bright
    if (votes.sum() < max(8, .59*usable.sum()) or paired.sum() < max(5, .34*usable.sum())
            or np.ptp(side.t[band[paired]]) < 13.):
        return
    scale = np.median(ratio[votes])
    if not .055 < scale < .245 or np.ptp(np.percentile(mid[votes], (10, 90))) < 14.:
        return
    points = np.array([side.x[band[paired]], side.y[band[paired]]])
    return scale, points, (band, pos, ok, votes, paired)


def _crossings(patch, side, scale, samples, current, result, valid, review):
    band, pos, ok, votes, paired = samples
    t = side.t[band]
    far, outer, peak, dip, inner, core = np.asarray(patch.base[pos], float)
    free = valid[pos]

    def support(mask, radius):
        q = t[mask]
        return np.searchsorted(q, t+radius)-np.searchsorted(q, t-radius)

    # Nearby hatching can be almost black. Require clear samples along
    # this normal instead of excluding the eight surrounding pixels.
    run = ok & (support(votes, 10.) >= 3) & (support(paired, 14.) >= 2)
    # Where hatching breaks a long run near its end, require fresh
    # evidence on consecutive scan lines at that endpoint.
    tail = (ok & free[1] & free[2] & free[4] & (peak > dip+14.) &
            (inner > dip+12.) & (outer > dip+6.) &
            (abs(inner-peak) < 20.) & (dip > 112.) & (dip > .64*inner))
    tail &= (support(tail, 2.35) >= 2) & (support(paired, 18.) >= 2) & (scale > .10)
    run |= tail
    # Independent exterior donors can veto a move toward an interior tone
    # on smooth paper. In hatching, this set normally has no consensus.
    paper, steady = _paper(patch, valid, side, band, side.d[band])
    steady &= paper > 90.
    both = (run & free[1:5].all(0) & (np.minimum(peak, inner) >= 115.) &
            (dip >= 110.) & (abs(outer-inner) < 44.) & (abs(peak-inner) < 42.))
    ref = .22*outer+.25*peak+.53*inner
    # A clean inner continuation is a better reference than distant
    # exterior paper on a gradient. Do not borrow tone from another row.
    level = np.where(free[5] & (abs(inner-core) < 18.),
                     .65*ref+.35*core, ref)
    # A narrow wedge can carry a genuine change in paper tone. Its two
    # flanks must agree before lifting above the distant background.
    ramp = (steady & both & free[5] & (abs(inner-core) <= 13.) & (abs(peak-inner) <= 13.) &
            (abs(outer-peak) < 13.) & (dip < paper-5.) & (inner > paper+8.) &
            (inner < paper+34.) & (outer > paper+4.))
    gradient = ramp & (support(ramp, 4.) >= 3)
    level = np.where(steady & ~gradient, np.minimum(level, paper), level)
    trough = (both & (dip < np.minimum(peak, inner)-3.) & (dip < level-5.) &
              (level-dip < np.minimum(.32, 2.2*scale)*level))
    # An oblique stroke in the next row may also cover a shoulder.
    # A sound flank by itself can only fund a smaller multiplicative lift.
    partial = (run & free[2] & free[3] & free[4] & (dip >= 112.) &
               (abs(inner-peak) < 31.) & (dip < np.minimum(peak, inner)-6.) &
               (dip > .68*np.maximum(peak, inner)) & ~steady & ~trough)
    level = np.where(partial, np.minimum(peak, inner), level)
    trough |= partial
    limit = np.minimum(47., 1.34*scale*level)
    target = np.minimum(dip+np.where(partial, .8*scale*dip, limit), level-1.)

    # A faint ridge can be an optical shadow too. Only revisit ambiguous
    # guards with independent evidence. Never use a confirmed crossing as
    # a donor or destination, or replace the brightness of a pen stroke.
    if review is not None:
        clear = (valid | review)[pos]
        anchor = np.minimum(peak, inner)
        consistent = ((np.maximum(peak, inner)-dip < .43*anchor) &
                      (dip < anchor-6.) & (abs(peak-inner) < 27.))
        weak = (run & ~steady & ~trough & clear[1:5].all(0) & consistent &
                (dip > 110.) & (outer > dip+4.) & (abs(outer-inner) < 34.) &
                ((support(votes, 11.) >= 4) | tail) & (scale > .10))
        # A proportional correction preserves local stroke contrast.
        gain = np.where(tail & (anchor > 165.) & (dip < .8*anchor), 1.35, 1.)
        target = np.where(weak, np.minimum(anchor-3., dip*(1.+gain*scale)), target)
        trough |= weak

    # The initial inverse sets the budget. The latest values decide if
    # there is still a trough. A prior pass may have removed it already.
    live = result[pos]
    bottom = np.minimum(live[2], live[4])
    trough &= live[3] < bottom-3.
    target = np.minimum(target, .5*(live[2]+live[4])+1.)

    # Independently check both outer samples for a bright rim. A peak
    # confirmed only by a dark neighbor cannot establish a highlight.
    wall = (run & free[:3].all(0) & (far > 125.) & (outer > far+4.) &
            (peak > far+6.) & (outer-far < 28.) & (peak-far < 44.))
    background = both & (abs(far-inner) < 29.) & (dip < inner-4.)
    ridge = wall & background & (support(wall, 9.) >= 3) & ~gradient
    # A sharp resampling halo can also put the entire positive lobe
    # on just the boundary column. Check it against both shoulders.
    high = (both & ~gradient & (peak > np.maximum(outer, inner)+6.) &
            (peak < np.minimum(outer, inner)+39.) & (dip < inner-7.))
    high &= support(high, 11.) >= 2
    fill = .5*(inner+far)
    # An adjacent dark line may eliminate the inner shoulder. Never
    # brighten it. Only trim the excess outside the transfer boundary.
    lip = (ok & steady & free[:3].all(0) & patch.contour.valid[pos][3:5].all(0) & (abs(far-paper) < 5.) &
           (outer > paper+5.) & (outer < paper+26.) & (peak > paper+9.) &
           (dip < .62*paper) & (inner < .64*paper))
    lip &= support(lip, 6.) >= 4
    ceiling = np.where(steady, np.maximum(fill, paper), fill)
    wing = np.where(steady, paper, .75*far+.25*inner)
    crest = np.where(ridge, ceiling, np.maximum(outer, inner))
    for i, use, goal in ((3, trough, target),
                         (2, ridge | high, np.maximum(peak-20., crest+2.)),
                         (1, ridge | lip, np.maximum(outer-14., wing+2.))):
        y, x = pos[0][i], pos[1][i]
        old = current[y, x]
        sign = 1 if i == 3 else -1
        # Single shared budget. Do not stack with other guided updates.
        revised = old+.93*(goal-old)
        prior = sign*(result[y, x]-old)
        take = (use & patch.owned[y, x] & (prior >= 0.) &
                (sign*(old-patch.base[y, x]) >= -1.) &
                (sign*(revised-old) > prior+2.))
        take &= (~steady | (gradient & (i == 3)) |
                 (sign*(paper-result[y, x]) > 3.))
        if take.any():
            yield y[take], x[take], revised[take]


def residuals(patch, current, result, protected, crossing=None):
    """Correct the remaining paired rims in between crossing strokes."""
    valid = patch.contour.valid & ~protected
    if patch.contour.border_fixed is not None:
        valid &= ~patch.contour.border_fixed
    runs = []
    for side in patch.contour.sides:
        if side.length >= 28.:
            signature = _signature(side, patch, valid)
            if signature is not None:
                runs.append((side, *signature))
    if len(runs) < 2:
        return
    review = None if crossing is None else (protected & ~crossing & patch.contour.valid)
    if review is not None and patch.contour.border_fixed is not None:
        review &= ~patch.contour.border_fixed
    pieces = []
    for side, scale, _, samples in _pairs(patch, runs):
        for y, x, value in _crossings(patch, side, scale, samples, current, result, valid, review):
            pieces.append((y, x, value, np.full(len(y), side.index)))
    if pieces:
        return tuple(np.concatenate(column) for column in zip(*pieces))
