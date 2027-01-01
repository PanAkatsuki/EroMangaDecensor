"""Measure non-monotone edge transmission before the ordinary border pass.

Some sharpened screens have a bright lobe outside and a dark one inside.
A sigmoid exposure mask cannot express either. Keep the mask for ownership;
only change the inverse where both lobes repeat along a real contour side.
"""
import numpy as np
import engine55
import phase_rim
import side_response
import edge_optics


def _shoulders(d, strip, raw, floor, *, pooled=False):
    """Normalize each strip by its own flanks, excluding the transition."""
    level = np.zeros(len(d))
    for k in np.unique(strip):
        part = strip == k
        outer = raw[part & (d >= -4.) & (d < -2.)]
        inner = raw[part & (d > 2.) & (d <= 4.)] / floor
        if min(len(outer), len(inner)) < (4 if pooled else 6):
            continue
        a, b = np.median(outer), np.median(inner)
        if min(a, b) < 90. or b > 276. or abs(a-b) > (38. if pooled else 18.):
            continue
        if max(np.median(abs(outer-a)), np.median(abs(inner-b))) > (39. if pooled else 23.):
            continue
        level[part] = a + (b-a) * np.clip((d[part]+3.)/6., 0., 1.)
    return level


def _curve(d, y, query, floor):
    """Robust local quadratics on signed distance, including slanted edges.

    Regularize the slope/curvature for rows at a single distance (axis-
    aligned sides). Outliers such as strokes must not set the gain.
    """
    rows = np.unique(np.round(d, 5))
    if len(rows) <= 8:
        # When the samples are actual rows, fit their medians directly.
        # Never invent a subpixel curve across an unsampled gap.
        bands = [y[abs(d-r) < 1.e-5] for r in rows]
        if any(len(b) < 3 for b in bands):
            return None
        trans = np.interp(query, rows, [np.median(b) for b in bands])
        return np.clip(trans, max(.10, .57*floor), 1.22)
    knots = np.arange(-1.7, 2.16, .05)
    u = (d[None, :] - knots[:, None]) / .36
    design = np.stack((np.ones_like(u), u, u*u), axis=2)
    base = (abs(u) < 1.) * np.exp(-4.*u*u)
    w = base
    for _ in range(4):
        mat = design.transpose(0, 2, 1) * w[:, None, :]
        fit = np.linalg.solve(mat @ design + np.diag([1.e-6, .0005, .002]),
                              mat @ y[:, None])[..., 0]
        err = y[None, :] - np.einsum('ijk,ik->ij', design, fit)
        scale = .016 + .018 * np.clip(fit[:, :1], 0., 1.)
        w = base / (1. + (err/scale)**2)**2
    valid = (base > .12).sum(axis=1) >= 3
    if valid.sum() < 2:
        return None
    trans = np.interp(query, knots[valid], fit[valid, 0])
    return np.clip(trans, max(.10, .57*floor), 1.22)


def _screen_level(side, sl, raw, floor, grid, *, coarse=False):
    """Remove the predictable lattice from measurements, not from output."""
    if grid is None:
        return None
    d = side.d[sl]
    flank = np.where(d < 0., raw, raw/floor)
    model = phase_rim._model(side.x[sl], side.y[sl], side.t[sl], d, flank, grid)
    if model is None:
        return None
    pred, err, scatter, coef = model
    if coarse:
        # Coarse, independently repeating dots can still normalize a strip
        # vote even when the phase model is too noisy for pixel decisions.
        amp = np.linalg.norm(coef[3:7])
        if scatter > 25. or amp < max(12., 1.35*scatter) or abs(coef[2]) > 10.:
            return None
        for part in (d < -2., d > 2.5):
            if part.sum() < 10 or np.median(abs(err[part])) > min(23., .55*amp):
                return None
        return np.where(pred > 75., pred, 0.)
    if (scatter > 6. or coef[0] < 100.
            or np.linalg.norm(coef[3:7]) < 1.6*scatter):
        return None
    for part in (d < -2., d > 2.5):
        if part.sum() < 16 or np.mean(abs(err[part]) < 12.) < .83:
            return None
    # A linear ramp fitted across an actual step leaves opposite errors
    # on the near flanks even outside the ringing band. Veto the window,
    # including the untextured fallback, instead of flattening the step.
    outside = (d < -2.) & (d > -3.3)
    inside = (d > 2.5) & (d < 3.8)
    if min(outside.sum(), inside.sum()) < 6:
        return None
    if (abs(coef[2]) > 14.
            or abs(np.median(err[outside])-np.median(err[inside])) > 4.):
        return np.zeros_like(pred)
    return np.where(pred > 65., pred, 0.)


def _profile(d, strip, raw, old, floor, screen):
    level = _shoulders(d, strip, raw, floor) if screen is None else screen
    usable = (level > 0.) & (d > -2.2) & (d < 2.6)
    ids = np.unique(strip[usable])
    if len(ids) < 4:
        return None
    obs = raw / np.maximum(1., level)
    if screen is None:
        outer = (d >= -1.45) & (d < -.55)
        inner = (d >= .60) & (d < 1.55)
        excess = obs - np.where(d < 0., 1., floor)
    else:
        # With a reliable phase reference we can measure the lobes relative
        # to the ordinary soft mask, including subpixel axis-aligned rows.
        outer = (d >= -1.65) & (d < -.45)
        inner = (d >= .45) & (d < 1.75)
        excess = obs - (1.-(1.-floor)*engine55.cdf(d/engine55.SIGMA))
    # Require a paired overshoot/undershoot independently on alternating
    # strips. A monotone edge, a shadow or an isolated pen line is insufficient.
    odd = np.isin(strip, ids[1::2])
    halves = (usable & odd, usable & ~odd)
    for part in halves:
        high, low = excess[part & outer], -excess[part & inner]
        if min(len(high), len(low)) < 6:
            return None
        if np.median(high) < .009 or np.median(low) < .012:
            return None
    if min(np.mean(excess[usable & outer] > 0.), np.mean(excess[usable & inner] < 0.)) < .60:
        return None
    if screen is not None:
        # A row half a pixel inside can still contain plenty of exterior
        # light. Only test for a true dip beyond that partial-coverage row.
        deep = usable & inner & (d > 1.6*engine55.SIGMA)
        if deep.sum() < 6 or np.median(obs[deep]) > floor-.005:
            return None

    # A real halo can stop partway along a side. Withdraw locally when the
    # signal returns to normal, even if the rest of the side is convincing.
    support = np.zeros_like(d)
    for k in ids:
        part = usable & (strip == k)
        high, low = excess[part & outer], -excess[part & inner]
        if min(len(high), len(low)) < 3:
            continue
        strength = np.median(low)
        if screen is not None:
            strength = min(strength, np.median(high))
        support[part] = np.clip((strength-.004)/.01, 0., 1.)

    # Predict each half from its opposite. Only accept gains that reduce
    # error on previously unseen strips. Bound the influence of ink crossings.
    target = (support > 0.) & (d > -1.65) & (d < 2.1)
    for train, test in (halves, halves[::-1]):
        test = test & target
        if test.sum() < 16:
            return None
        trans = _curve(d[train], obs[train], d[test], floor)
        if trans is None:
            return None
        before = np.minimum(abs(old[test]-level[test]), 55.).mean()
        after = np.minimum(abs(np.minimum(255., raw[test]/trans)-level[test]), 55.).mean()
        if before - after < max(.85, .065*before):
            return None

    # Refit on all reliable strips after validation. Do not paint the
    # shoulder estimate into the image: preserve the pixel's own signal.
    trans = _curve(d[usable], obs[usable], d[target], floor)
    if trans is None:
        return None
    new = np.minimum(255., raw[target]/trans)
    delta = np.zeros_like(d)
    trust = np.clip((96.-abs(new-level[target]))/48., 0., 1.)
    trust *= np.clip((new-48.)/44., 0., 1.)
    trust *= np.clip(np.minimum(d[target]+1.65, 2.1-d[target])/.38, 0., 1.)
    if screen is not None:
        # A strong lattice is an independent check on the sign of a
        # correction, not a source of replacement pixels.
        gain = abs(old[target]-level[target]) - abs(new-level[target])
        trust *= np.clip((gain+4.)/4., 0., 1.)
    delta[target] = (new-old[target]) * trust * support[target]
    return delta


def _pooled(d, strip, raw, old, floor, level=None):
    """Noisy or short sides: pool normal profiles, never actual picture detail.

    On a coarse screen individual dots can mask the bright lobe entirely.
    Vote by tangential strips relative to the nominal optical transition.
    Fit only a smooth deviation from this transition and require the dark
    dip to exceed the *fully covered* attenuation as well.
    """
    if level is None:
        level = _shoulders(d, strip, raw, floor, pooled=True)
    ids = np.unique(strip[level > 0.])
    if len(ids) < 2:
        return None
    nominal = 1.-(1.-floor)*engine55.cdf(d/engine55.SIGMA)
    obs = raw / np.maximum(1., level)
    err = obs - nominal
    outside = (d >= -1.35) & (d < -.32)
    near = (d >= -.85) & (d < -.18)
    inside = (d >= .53) & (d < 1.56)
    deep = (d >= .83) & (d < 1.64)

    def bright(part):
        # White paper clips the outer peak at 255. The part of the same
        # lobe closer to the transition can still be measured.
        high = np.median(err[part & outside])
        if (part & near).sum() >= 3 and np.median(level[part]) > 224.:
            high = max(high, .82*np.median(err[part & near]))
        return high

    good = []
    for k in ids:
        part = (strip == k) & (level > 0.)
        high = err[part & outside]
        low = -err[part & inside]
        dip = floor-obs[part & deep]
        if min(len(high), len(low), len(dip)) < 3:
            continue
        if (bright(part) > .012 and np.median(low) > .022
                and np.median(dip) > .009):
            good.append(k)
    if len(good) < max(2, .46*len(ids)):
        return None
    use = np.isin(strip, good) & (level > 0.)
    valid = use & (d > -2.) & (d < 2.5) & (abs(err) < .29)
    target = use & (d > -1.65) & (d < 2.1)
    odd = np.isin(strip, good[1::2])
    # Six smooth basis functions cannot track individual dots. Regularize
    # toward the ordinary inverse where distances are poorly represented.
    knots = np.arange(-2, 4)*.60
    basis = np.exp(-.5*((d[:, None]-knots)/.38)**2)

    def predict(train, test):
        a, b = basis[train], err[train]
        weight = np.ones_like(b)
        for _ in range(5):
            wt = a.T * weight
            coef = np.linalg.solve(wt@a + np.eye(len(knots))*.24, wt@b)
            weight = 1./(1.+((b-a@coef)/.041)**2)
        trans = nominal[test] + np.clip(basis[test]@coef, -.17, .19)
        return np.minimum(255., raw[test]/np.clip(trans, max(.11, .65*floor), 1.15))

    gains = []
    for half in (odd, ~odd):
        test, train = target & half, valid & ~half
        if test.sum() < 11 or train.sum() < 14:
            return None
        if any((train & band).sum() < 3 for band in (outside, inside, deep)):
            return None
        short = len(good) < 3
        if (bright(train) < (.031 if short else .017)
                or np.median(-err[train & inside]) < (.038 if short else .025)
                or np.median(floor-obs[train & deep]) < (.021 if short else .012)):
            return None
        new = predict(train, test)
        before = np.minimum(abs(old[test]-level[test]), 65.).mean()
        after = np.minimum(abs(new-level[test]), 65.).mean()
        # A correct screen has high pointwise error against a smooth
        # backing. Test signed band bias, without rewarding blur.
        def bias(values):
            diff = values-level[test]
            return sum(abs(np.median(diff[band[test]])) for band in (outside, inside))
        gains.append((before-after, bias(old[test])-bias(new)))
    loss, bias_drop = np.asarray(gains).T
    if loss.min() < -3. or (bias_drop.min() < -5. and loss.min() < 1.35):
        return None
    if loss.min() < 1.35 and bias_drop.min() < 4.:
        if loss.mean() < 1.35 and bias_drop.mean() < 7.:
            return None
    new = predict(valid, target)
    trust = np.clip((99.-abs(new-level[target]))/46., 0., 1.)
    trust *= np.clip((new-53.)/50., 0., 1.)
    trust *= np.clip(np.minimum(d[target]+1.65, 2.1-d[target])/.38, 0., 1.)
    # A single strip can already be well balanced. Keep its resolved dots
    # and reduce the gain if the measured contrast would reverse there.
    for k in good:
        part = strip[target] == k
        def gap(values):
            residual = values-level[target]
            return (np.median(residual[part & outside[target]])
                    - np.median(residual[part & inside[target]]))
        before_gap, after_gap = gap(old[target]), gap(new)
        if before_gap > 0. and after_gap < -4.:
            trust[part] *= np.clip((before_gap+4.)/(before_gap-after_gap), .25, 1.)
        elif abs(after_gap) > abs(before_gap)+6.:
            trust[part] *= .32
    change = np.zeros_like(d)
    change[target] = (new-old[target])*trust
    return change


def _check_strips(d, strip, source, old, change, floor):
    """Limit reversals on dense dots using a second, phase-free reference."""
    inner = (d >= .58) & (d < 1.53)
    outer = (d >= -1.32) & (d < -.28)
    level = _shoulders(d, strip, source, floor, pooled=True)
    for k in np.unique(strip[change != 0.]):
        part = strip == k
        band = part & inner
        flank = part & outer
        if min(band.sum(), flank.sum()) < 4 or level[part].min() <= 0.:
            continue
        def gap(pixels):
            return np.median(pixels[flank]-level[flank])-np.median(pixels[band]-level[band])
        before, after = gap(old), gap(old+change)
        dip = np.median(level[band]*floor-source[band])
        if (dip < 2. and after < -5.) or abs(after) > abs(before)+7.:
            change[part] = 0.
        elif after < -6. and before > 0.:
            change[part] *= (before+3.)/(before-after)


def refine(raw, pixels, coverage, contour, opacity, report, write, grid):
    result = pixels
    accepted = up = down = 0
    sides = set(report.get('transmission_sides', ()))
    records = report.setdefault('transmission_edges', [
        dict(index=k, mode='insufficient', confidence=0., pixels=0)
        for k in range(contour.count)])
    # Analyze before committing. Predictions for short edges must never
    # depend on which side happened to be visited first.
    responses = [side_response.Response(side, raw[side.y,side.x].astype(float), opacity, grid)
                 for side in contour.sides]
    contour.responses = responses
    contour.optics = edge_optics.estimate(responses)
    for evidence in contour.optics:
        response = evidence.response
        side = response.side
        record = records[side.index]
        pos = side.y, side.x
        allowed = (coverage[pos] > 0.) & (side.d > -1.65) & (side.d < 2.1)
        if write is not None:
            allowed &= write[pos] > 0.
        if not allowed.any():
            if record['mode'] == 'insufficient':
                record['mode'] = 'masked'
            continue
        if not .12 < opacity < .85:
            continue
        source, old = response.raw, pixels[pos]
        # Anchor overlapping windows to the physical edge, not the tile.
        # A single curve suffices for most short and medium sides.
        width = min(80., side.length)
        n = 1 + int(np.ceil(2.*(side.length-width)/width))
        change, weight = np.zeros_like(side.t), np.zeros_like(side.t)
        # Keep the precise fit as a proposal on well-sampled sides.
        # Every other edge still receives the adaptive estimate below.
        # Small samples get the regularized estimate and the same residual
        # check as other edges. Do not use them for a high-order first fit.
        precise = len(side.t) >= 72 and np.ptp(side.t) >= 10.
        for start in (np.linspace(0., side.length-width, n) if precise else ()):
            a, b = np.searchsorted(side.t, [start, start+width])
            sl = slice(a, b)
            if not allowed[sl].any():
                continue
            t = side.t[sl]-start
            strip = np.minimum((t/min(8., width/2.)).astype(int), max(1, int(width/8.)-1))
            screen = _screen_level(side, sl, source[sl], 1.-opacity, grid)
            step = _profile(side.d[sl], strip, source[sl], old[sl], 1.-opacity, screen)
            if step is None and screen is None:
                rough = _screen_level(side, sl, source[sl], 1.-opacity, grid, coarse=True)
                if rough is not None:
                    step = _pooled(side.d[sl], strip, source[sl], old[sl], 1.-opacity, rough)
                    if step is not None:
                        _check_strips(side.d[sl], strip, source[sl], old[sl], step, 1.-opacity)
                if step is None:
                    step = _pooled(side.d[sl], strip, source[sl], old[sl], 1.-opacity)
            if step is None:
                continue
            accepted += 1
            fade = np.ones_like(t)
            if start > 0.:
                fade *= np.clip(t/10., 0., 1.)
            if start+width < side.length-1.e-6:
                fade *= np.clip((width-t)/10., 0., 1.)
            change[sl] += step*fade
            weight[sl] += fade
        change /= np.maximum(1., weight)
        # The second estimate is checked against the actual residual after
        # tone and rim recovery. It cannot preempt those corrections.
        confidence = max(response.confidence, min(1., float(weight.mean())))
        prior = np.clip(old + change, 0., 255.)
        new = evidence.propose(prior)
        take = allowed & (np.rint(new) != np.rint(old))
        if evidence.fit is not None:
            applied = take & (np.rint(new) != np.rint(prior))
            response.optical = applied
            saved = record.get('fit',{})
            count = int(applied.sum())
            total = count+saved.get('pixels',0)
            if (not saved or count>saved['pixels'] or
                    (not saved['pixels'] and evidence.fit.confidence>saved['confidence'])):
                record['fit'] = evidence.fit.describe(total)
            else:
                saved['pixels'] = total
            if count:
                confidence = max(confidence,evidence.fit.confidence)
        if take.any():
            if record['pixels'] == 0 or confidence > record['confidence']:
                record.update(mode='curve', confidence=round(float(confidence), 3))
            record['pixels'] += int(take.sum())
            if result is pixels:
                result = pixels.copy()
            result[side.y[take], side.x[take]] = new[take]
            up += int(np.sum(new[take] > old[take]))
            down += int(np.sum(new[take] < old[take]))
            sides.add(side.index)
        elif not record['pixels'] and response.bands:
            record.update(mode='keep', confidence=max(record['confidence'], round(float(confidence),3)))

    report['transmission_checked'] = len(records)
    for key, value in [('windows', accepted), ('pixels', up+down),
                       ('up', up), ('down', down)]:
        name = 'transmission_' + key
        report[name] = report.get(name, 0) + value
    report['transmission_sides'] = sorted(sides)
    return result
