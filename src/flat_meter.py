"""Review uncertain flat exposures against independent parts of the actual contour."""
import cv2
import numpy as np

import inner_tone
import pixel_trace as audit
import polyshape
import surfaces
from restoration import sampling


def candidates(regions, plans):
    # Only raw local readings can vote. Duplicate centers get one vote.
    measured = {}
    for box, plan in zip(regions, plans):
        if (plan is None or plan.settings[0] != surfaces.DEFAULT or
                box.override is not None or
                plan.samples < 24 or not .12 < plan.prior < .85):
            continue
        key = tuple(np.rint(box.center()).astype(int))
        measured.setdefault(key, []).append(plan.prior)
    return {key: float(np.median(v)) for key, v in measured.items() if np.ptp(v) < .025}


def _contour(frame):
    from rim_geometry import Contour
    poly = None
    if inner_tone.changed(frame.box):
        offset = [s.start-k.start for s, k in zip(frame.region[::-1], frame.keep[::-1])]
        poly = tuple(map(tuple, np.asarray(inner_tone.simplified(frame.box.inner_vertices))-offset))
        if np.max(np.ptp(poly, axis=0)) > max(frame.raw.shape):
            return None
    return Contour(frame.raw.shape, frame.keep, frame.bar, None, poly)


def _page_reading(frame, contour, seed, common):
    """Keep the established 7 px page check independent of the stricter local fit."""
    if abs(seed-common) < .014 or abs(seed-common) > .14:
        return None
    votes = []
    for side in contour.sides:
        if side.length < 12.:
            continue
        pixels = frame.raw[side.y, side.x]
        for start in np.arange(0., side.t[-1], 7.):
            i, j = np.searchsorted(side.t, (start, start+7.))
            d = side.d[i:j]
            outer, inner = [pixels[i:j][(d*k > 2.4) & (d*k <= 5.5)] for k in (-1, 1)]
            if min(len(outer), len(inner)) < 9:
                continue
            a, x, b = np.percentile(outer, (15, 50, 85))
            c, y, e = np.percentile(inner, (15, 50, 85))
            if x >= 110. and y >= 20. and b-a <= .14*x and e-c <= .14*y:
                votes.append((side.index, 1.-y/x))
    if len(votes) < 2:
        return None
    edges, values = np.asarray(votes).T
    agree = abs(values-common) < .035
    count = int(agree.sum())
    if count < max(2, .70*len(values)):
        return None
    local = float(np.median(values[agree]))
    value = .55*local+.45*common
    if abs(local-seed)-abs(local-value) < .010:
        return None
    spread = float(np.median(abs(values-np.median(values))))
    frame.report.update(flat_meter_segments=len(values), flat_meter_inliers=count,
                        flat_meter_sides=len(np.unique(edges[agree])),
                        flat_meter_local=round(local, 6), flat_meter_spread=round(spread, 6))
    return value


def _segment(d, pixels, narrow):
    """Match nearby plateaus. Exclude ink and the soft shoulder of the edge."""
    outside = pixels[(d < -2.25) & (d >= -5.25)]
    inside = (d >= (1.2 if narrow else 2.25)) & (d <= 5.25)
    if len(outside) < 9 or inside.sum() < (4 if narrow else 8):
        return None
    lo, paper, hi = np.percentile(outside, (15, 50, 85))
    if paper < 85. or hi-lo > .14*paper:
        return None
    ratios = 1.-pixels[inside]/paper
    if narrow:
        ratios /= sampling.cdf(d[inside]/sampling.SIGMA)
    lo, alpha, hi = np.percentile(ratios, (15, 50, 85))
    if hi-lo > max(.045, .14*(1.-alpha)) or (1.-alpha)*paper < 16.:
        return None
    # A misplaced box can see two clean plateaus. Verify that their change
    # occurs at the actual edge, with tolerance for ringing and hard edges.
    near = abs(d) < 1.2
    if near.sum() < 5:
        return None
    z = d[near]
    obs = 1.-pixels[near]/paper
    ramp = sampling.cdf(z/sampling.SIGMA)
    soft = obs-alpha*ramp
    hard = obs-alpha*(z >= 0)
    error = min((soft, hard), key=lambda v: np.median(abs(v)))
    if np.median(abs(error)) > .08:
        return None
    # A dark halo can dominate a thin strip. Its inner shoulder must match
    # the same attenuation as the core before we correct a narrow reading.
    shoulder = z >= .7
    if narrow and shoulder.sum() >= 3 and np.median(error[shoulder]) > .018:
        return None
    return alpha, paper


def _segments(frame, contour, narrow):
    # Disjoint windows and the contour's nearest-edge assignment ensure that
    # a shared pixel near the midline cannot vote for both sides of a strip.
    votes = []
    tested = 0
    for side in contour.sides:
        if side.length < 12.:
            continue
        values = frame.raw[side.y, side.x]
        # Bound work on very long edges without increasing the window size.
        count = min(64, max(1, int((side.length-3.)//9.)))
        centers = (np.arange(count)+.5)*side.length/count
        for center in centers:
            i, j = np.searchsorted(side.t, (center-4.5, center+4.5))
            if j-i < 18:
                continue
            tested += 1
            vote = _segment(side.d[i:j], values[i:j], narrow)
            if vote is not None:
                votes.append((side.index, *vote))
    return np.asarray(votes), tested


def _headroom(frame, contour, value):
    """A convincing edge alone cannot justify blowing out the interior."""
    inside = polyshape.raster(contour.vertices, frame.keep).astype('uint8')
    # Erode the true outline before testing highlights so the translucent
    # edge itself is never interpreted as an overexposed core.
    core = cv2.erode(inside, np.ones((3, 3), 'uint8'), borderValue=0)
    pixels = frame.raw[frame.keep][core != 0]
    return pixels.size >= 12 and np.mean(pixels > 255.*(1.-value)+6.) <= .04


def _straddles(frame, seed, local):
    """Only reopen a well-sampled reading if the old aperture explains its bias."""
    sides, normals, mask = sampling.geometry(frame.raw.shape, frame.bar)
    aperture = sampling.mean(mask)
    expected = []
    rows, cols = frame.keep
    for y, x, j, i, t in sampling.side_info(sides, normals):
        # Both 3 x 3 footprints must lie on the page, away from replicated
        # padding. Simulate the same ratio as opacity_prior on a flat field.
        valid = ((abs(t) < .70) &
                 (y > rows.start+abs(j)) & (y < rows.stop-1-abs(j)) &
                 (x > cols.start+abs(i)) & (x < cols.stop-1-abs(i)))
        y, x = y[valid], x[valid]
        outer, inner = aperture[y-j, x-i], aperture[y+j, x+i]
        expected.append(local*(inner-outer)/(1.-local*outer))
    predicted = np.concatenate(expected)
    return (predicted.size >= 16 and np.median(predicted) < local-.007 and
            np.mean(abs(predicted-seed) < .04) >= .20)


def check(frame, seed):
    box = frame.box
    own = tuple(np.rint(box.center()).astype(int))
    peers = np.array([v for k, v in frame.flat_peers.items() if k != own])
    initial = box.override if box.override is not None else seed
    report = frame.report

    def done(reason, value=initial):
        report.update(flat_meter_reason=reason, flat_meter_peers=len(peers),
                      flat_meter_before=round(float(initial), 6), flat_meter_after=round(float(value), 6))
        audit.record('flat_meter')
        return float(value)

    if box.override is not None:
        return done('manual')
    short, long = sorted(frame.bar[3:])
    narrow = 3.5 <= short < 7.5 and long >= 20.
    strong = frame.prior_samples >= 16
    if (report.get('small_tone') or not .08 < seed < .87 or short < 3.5 or
            (frame.prior_samples and box.estimate is not None) or (strong and not narrow)):
        return done('stable')

    common = None
    if len(peers) >= 3:
        group = peers[abs(peers-np.median(peers)) < .022]
        if len(group) < max(3, .76*len(peers)):
            return done('conflict')
        common = float(np.median(group))
    contour = _contour(frame)
    if contour is None:
        return done('insufficient')
    if common is not None and not strong and seed > .10:
        value = _page_reading(frame, contour, seed, common)
        if value is not None:
            return done('adjusted', value)

    votes, tested = _segments(frame, contour, narrow)
    report.update(flat_meter_segments=len(votes), flat_meter_inliers=0, flat_meter_sides=0)
    if not len(votes):
        return done('insufficient')
    edges, ratios, tones = votes.T
    center = np.median(ratios)
    spread = float(np.median(abs(ratios-center)))
    agree = abs(ratios-center) < .028
    # Equal weight per supported side cancels the opposite signs of a
    # smooth cross-strip gradient, even when one edge contains more ink.
    sides = [np.median(ratios[agree & (edges == k)]) for k in np.unique(edges)
             if (agree & (edges == k)).sum() >= 2]
    local = float(np.median(sides)) if sides else float(center)
    count = int(agree.sum())
    report.update(flat_meter_local=round(local, 6), flat_meter_spread=round(spread, 6),
                  flat_meter_inliers=count, flat_meter_sides=len(sides))
    if count < .75*len(votes) or spread > .014:
        return done('conflict')
    if len(sides) < 2 or count < max(5, .25*tested):
        return done('insufficient')
    if np.ptp(sides) > .035:
        return done('conflict')
    if not .12 <= local <= .85:
        return done('unsupported')

    if strong:
        # A large sample count is normally final. For very thin rectangles
        # the lower prior must also match the predicted sampling loss.
        if (local-seed < .008 or inner_tone.changed(box) or count < 7 or
                spread > .010 or not _straddles(frame, seed, local)):
            return done('stable')
    value = local
    reason = 'local'
    if common is not None:
        if abs(common-local) > .035:
            return done('conflict')
        if abs(common-seed) > .14 and not strong:
            return done('unsupported')
        value = .55*local+.45*common
        reason = 'adjusted'
    elif len(peers) and not narrow and np.ptp(tones[agree]) < 16.:
        # A few page references and one uniform tone are ambiguous. Require
        # confirmation across different background levels in this case.
        return done('insufficient')
    if abs(local-seed) < .008:
        return done('stable')
    if ((not strong and abs(local-seed) > .16) or
            abs(local-seed)-abs(local-value) < .006 or
            not _headroom(frame, contour, value)):
        return done('unsupported')
    return done(reason, value)
