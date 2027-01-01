"""Local, one-sided evidence for Flat dark rims.

Project the predicted clean tone back into the original raster. A trough
must follow this finite edge, have a plausible transmission loss and die
away toward the shoulders. No other side has to vote for it.
"""
import cv2
import numpy as np

import engine55


def _adaptive_error(t, outer, inner, pred, residual, noise):
    """Estimate the uncertainty of a shared surface on textured paper.

    Bound the effective sample count by both the weaker shoulder and
    the length supported on *both* sides. Neighbouring rows on the
    same normal cannot supply unlimited independent observations.
    """
    if noise > 16. or noise > .08*np.median(pred):
        return None
    spans = []
    support = []
    for flank in (outer, inner):
        err = residual[flank]
        weight = 1./(1.+(err/(1.8*noise+.65))**2)
        if weight.mean() < .68 or abs(np.median(err)) > .65*noise:
            return None
        good = t[flank][weight > .35]
        if len(good) < 7:
            return None
        spans.append((good.min(), good.max()))
        support.append(weight.sum()**2 / np.dot(weight, weight))
    overlap = min(b for a, b in spans) - max(a for a, b in spans)
    if overlap < 4.:
        return None
    effective = min(16., 2.*overlap, *support)
    # Keep the original four-level tolerance on predicted background
    # uncertainty. Only a paired source response may use a noisier fit.
    uncertainty = noise / np.sqrt(effective)
    return max(1., uncertainty) if uncertainty <= 4. else None


def _background(t, d, base, usable, coverage, stats=None):
    """Fit a robust plane away from the rim. Compare it with a tone step."""
    outer = usable & (d < -2.1)
    inner = usable & (d > 2.3)
    if inner.sum() < 5 and d.max() <= 2.7:
        inner = usable & (d > 1.52) & (coverage > .992)
    if min(inner.sum(), outer.sum()) < 4:
        return None
    # The normal slope can explain different levels on a ramp. A real
    # jump between two flat fills must not be interpreted as a ramp.
    anchor = inner | outer
    inside, outside = np.median(base[inner]), np.median(base[outer])
    level = np.where(inner, inside, outside)
    gap = abs(inside-outside)
    if gap > 39. or min(inside, outside) < 63.:
        return None
    design = np.stack((np.ones_like(d), t, d), axis=1)
    x, y = design[anchor], base[anchor]
    w = 1./(1. + ((level[anchor] - y)/10.)**2)
    for _ in range(3):
        a = x.T*w
        coef = np.linalg.solve(a@x + np.diag([.0001, .05, .08]), a@y)
        err = y - x@coef
        noise = max(.55, 1.48*np.median(abs(err)))
        w = 1./(1. + (err/(1.8*noise+.65))**2)
    if stats is not None:
        stats['flat_fit_checked'] += 1
    if abs(coef[1]) > 3.8 or abs(coef[2]) > 4.8:
        return None
    pred = design@coef
    uncertain = noise > 4.
    sigma = _adaptive_error(t, outer, inner, pred, base-pred, noise) if uncertain else noise
    if sigma is None:
        return None
    for flank in (outer, inner):
        good = flank & (abs(pred-base) < 2.8*noise + .8)
        if good.sum() < max(4, .65*flank.sum()) or np.ptp(t[good]) < (1.6 if noise < 1. else 3.):
            return None
    if gap > 6.:
        detrended = base - coef[1]*t
        steps = np.where(inner, np.median(detrended[inner]), np.median(detrended[outer]))
        step_error = np.median(abs(detrended[anchor] - steps[anchor]))
        # Preserve the step veto for clear changes of fill. At higher
        # variance compare the competing models within the fit precision.
        margin = .35*sigma if uncertain else .25
        if step_error + margin < np.median(abs(err)):
            return None
    if uncertain and stats is not None:
        stats['flat_fit_relaxed'] += 1
    return np.clip(pred, 0., 255.), sigma, uncertain


def _echo(t, d, free, loss, delta, noise, paper, alpha, cov):
    """A light outer fringe and dark inner fringe on this same edge.

    Quantization, registration errors and resampling can make this much
    stronger than a lone dip. Demand two co-located sets of observations.
    """
    front = free & (d > -1.36) & (d < -.06)
    back = free & (d > .34) & (d < 1.41)
    if min(front.sum(), back.sum()) < 4:
        return None
    high, low = -np.median(loss[front]), np.median(loss[back])
    if high < max(2.6, noise, .22*low) or not max(3., 1.6*noise) < low < .15*paper:
        return None
    bright = front & (-loss > .4*high)
    dark = back & (loss > .4*low) & (loss < 2.3*low)
    if bright.sum() < max(3., .57*front.sum()) or dark.sum() < max(4., .6*back.sum()):
        return None
    a = max(t[bright].min(), t[dark].min())
    b = min(t[bright].max(), t[dark].max())
    if b-a < 3. or np.median(abs(loss[back]-low)) > .62*low:
        return None
    # Both lobes must return towards the independently measured shoulders.
    for tail, amplitude in ((free & (d < -1.6) & (d > -2.45), high),
                            (free & (d > 1.7) & (d < 2.46), low)):
        if tail.sum() >= 3 and abs(np.median(loss[tail])) > max(.75*amplitude, 1.75*noise):
            return None
    fit = min(1., high/(.67*low), low/(3.5*noise))
    confidence = .38+.35*fit+.20*min(1., (b-a)/12.)
    eligible = free & (d > .06) & (d < 1.98) & (t >= a-.8) & (t <= b+.8)
    eligible &= (loss > .2*low) & (loss < 1.75*low+noise)
    attenuation = np.maximum(.1, 1.-alpha*cov)
    lift = np.minimum(delta-max(.5, .48*noise), 1.1*low/attenuation)
    # Disallow a narrow isolated black core beside a supported rim.
    eligible &= (delta > 1.8) & (delta*attenuation < 1.7*low+noise)
    return eligible, lift, float(confidence)


def _measure(t, d, base, raw, cov, alpha, free, stats=None):
    """Fit the dark lobe in source units, excluding strokes and the tips."""
    # The polygon inverse may already have fitted coverage to a dark
    # pixel. Use the geometric coverage for independent source evidence.
    nominal = engine55.cdf(np.clip(d/engine55.SIGMA, -5., 5.))
    transmission = 1.-alpha*nominal
    fit = _background(t, d, raw/transmission, free, nominal, stats)
    if fit is None:
        return 'contrast', None
    pred, noise, uncertain = fit
    loss = pred*transmission - raw
    delta = pred - base
    echo = _echo(t, d, free, loss, delta, noise, np.median(pred), alpha, cov)
    if uncertain:
        if echo is None:
            return 'ambiguous', None
        use, amount, confidence = echo
        # No extrapolation from variable shoulders into a lone ridge.
        # Limit the source-backed lift in addition to the pen guards.
        amount = np.minimum(amount, .10*pred)
        use &= amount > 1.
        if not use.any():
            return 'ambiguous', None
        if stats is not None:
            stats['flat_fit_accepted'] += 1
        return 'independent', (use, amount, confidence*.83)
    if echo is not None:
        return 'independent', echo
    depth = .8
    # On a soft edge the trough can move further into the fill. Measure
    # its location from the source only if the two half-windows agree.
    sample = free & (d > -.4) & (d < 2.22) & (loss > max(.8, noise))
    if sample.sum() >= 8:
        ts = t[sample]
        halves = ts < np.median(ts)
        mass = loss[sample]
        z = d[sample]
        if min(halves.sum(), (~halves).sum()) >= 3:
            first = np.average(z[halves], weights=mass[halves])
            last = np.average(z[~halves], weights=mass[~halves])
            if .9 < min(first, last) and max(first, last) < 1.37 and abs(first-last) < .2:
                depth = .5*(first+last)
    core = free & (abs(d-depth) <= .53)
    if core.sum() < 4 or np.ptp(t[core]) < 3.6:
        return 'short', None
    signal = core & (loss > max(1., .9*noise))
    if signal.sum() < 4 or signal.sum() < .57*core.sum():
        return 'clean', None
    # Check longitudinal continuity in physical units. Raster samples of
    # a steeply rotated line need not be contiguous in either image axis.
    along = t[signal]
    span = np.ptp(along)
    if span < 3.6 or np.diff(along).max() > 3.25 or signal.sum() < .54*span:
        return 'ambiguous', None
    # Match a narrow loss of transmission, not an arbitrary dark ridge.
    # A pen mark retains the attenuation of the mask, unlike a transfer
    # error. Its dark tails, drift, or excessive contrast often expose it.
    profile = np.exp(-.5*((d-depth)/.51)**2)
    peak = np.median(loss[signal]/profile[signal])
    paper = np.median(pred[core])
    if peak < max(1.55, 1.65*noise, .008*paper) or peak > .036*paper+.26:
        return 'ambiguous', None
    band = free & (d > -1.15) & (d < 2.16) & (t >= along[0]-.7) & (t <= along[-1]+.7)
    if band.sum() < 12:
        return 'short', None
    error = abs(loss-peak*profile)
    width = max(1.12, .24*peak, 1.35*noise)
    consistent = band & (error < width)
    agree = consistent.sum()/band.sum()
    if agree < .74 or (consistent & signal).sum() < .69*signal.sum():
        return 'ambiguous', None
    # Compare depth moments on the same raster. This rejects a mark that
    # drifts along the edge or is wider than the measured narrow trough.
    profile_band = band & (loss < 1.6*peak)

    def moments(data):
        weights = np.maximum(0., data-.45)*profile_band
        mass = max(1.e-6, weights.sum())
        center = np.dot(weights, d)/mass
        return center, np.sqrt(np.dot(weights, (d-center)**2)/mass)

    center, spread = moments(loss)
    expected, width0 = moments(peak*profile)
    if abs(center-expected) > .113 or spread > width0+.081:
        return 'ambiguous', None
    # Outside the narrow response, both flanks should return to baseline.
    for flank in (d < depth-.92, d > depth+.67):
        tail = band & flank
        if tail.sum() >= 3 and abs(np.median(loss[tail]-peak*profile[tail])) > max(.95, .16*peak, noise):
            return 'ambiguous', None
    quality = min(1., (agree-.64)/.29)
    length = min(1., span/11.)
    snr = min(1., peak/(3.4*noise))
    confidence = np.clip(.48*quality + .27*length + .25*snr, .25, 1.)
    # No extrapolation along a line. Only pixels that agree individually
    # with the fitted trough can move. Weak fits leave more of the signal.
    use = band & (d > -.28) & (d < 1.98) & (loss > max(.72, .80*noise))
    use &= (delta > 1.55) & (error <= 1.35*width) & (profile > .095)
    cap = (peak*profile + .45)/transmission
    lift = np.minimum(delta - .35, cap)
    return 'independent', (use, lift, float(confidence))


def evaluate(patch, current, writable, protected, prior, stats=None):
    """Return at most one update per pixel even under overlapping windows."""
    if stats is not None:
        stats.update(flat_fit_checked=0, flat_fit_relaxed=0, flat_fit_accepted=0)
    result = prior
    fringe = None
    details = {}
    tested = hits = 0
    for side in patch.contour.sides:
        pos = side.y, side.x
        t, d = side.t, side.d
        k = int(side.index)
        can = writable[pos] & (np.rint(prior[pos]) == np.rint(current[pos]))
        targets = (d > -.28) & (d < 1.98)
        if not (can & targets).any():
            reason = 'protected' if (protected[pos] & targets).any() else 'handled'
            details[k] = (reason, 0, None)
            continue
        if len(t) < 16 or np.ptp(t) < 3.6:
            details[k] = ('short', 0, None)
            continue
        base, raw, cov = patch.base[pos], patch.raw[pos], patch.coverage[pos]
        free = ~protected[pos] & (base > 50.)
        if patch.contour.border_fixed is not None:
            free &= ~patch.contour.border_fixed[pos]
        confidence, lift = np.zeros((2, len(t)))
        outcomes = {}
        windows = []
        # Anchor the windows to the original vertex, never the tile border.
        centers = (side.length*.5,) if side.length <= 17. else range(
            max(0, int((t[0]-8)//6)*6), int(min(side.length, t[-1]+8))+1, 6)
        for mid in centers:
            left, right = np.searchsorted(t, (mid-8., mid+8.))
            part = slice(left, right)
            if not (can[part] & targets[part]).any():
                continue
            tested += 1
            state, found = _measure(t[part]-mid, d[part], base[part], raw[part],
                                    cov[part], patch.opacity, free[part], stats)
            if found is None:
                outcomes[state] = outcomes.get(state, 0) + 1
                continue
            select, amount, score = found
            window = np.flatnonzero(select) + left
            windows.append(window)
            ids = window[confidence[window] < score]
            confidence[ids] = score
            lift[ids] = amount[ids-left]
        # A good match next to a crossing can still contain an ink
        # fringe. Limit the lift there by neighboring same-depth support.
        if windows:
            if fringe is None:
                fringe = cv2.dilate(protected.astype('uint8'), np.ones((3, 3), 'uint8')) > 0
            nearby = fringe[pos]
            risk = (confidence > 0.) & can & (nearby | (lift > 24.))
            gap0 = np.maximum(0., base + lift - current[pos])
            for i in np.flatnonzero(risk & (gap0 > 4.)):
                j = slice(*np.searchsorted(t, (t[i]-6., t[i]+6.)))
                peers = (abs(d[j]-d[i]) < .42) & (abs(t[j]-t[i]) > .95)
                peers &= (confidence[j] > 0.) & ~nearby[j]
                amount = np.median(gap0[j][peers]) if peers.sum() >= 2 else 0.
                cap = min(13. if nearby[i] else 24., .95*amount+1.2)
                lift[i] = min(lift[i], current[side.y[i], side.x[i]]-base[i]+cap)
        # Do not re-add an amount already supplied by paper/edge recovery.
        gap = np.maximum(0., base + lift - current[pos])
        target = current[pos] + gap * np.clip(1.35*confidence-.28, 0., 1.)
        take = can & (confidence > 0.) & (current[pos] >= base-.5)
        take &= np.rint(target) > np.rint(current[pos])
        count = int(take.sum())
        if count:
            if result is prior:
                result = prior.copy()
            result[side.y[take], side.x[take]] = np.minimum(255., target[take])
            details[k] = ('independent', count, float(confidence[take].mean()))
            hits += sum(int(take[window].any()) for window in windows)
        else:
            reason = 'handled' if windows else max(outcomes, key=outcomes.get, default='short')
            details[k] = (reason, 0, None)
    return result, details, tested, hits
