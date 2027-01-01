"""Confidence-weighted per-side measurements for the halftone inverse.

The reusable quantity across edges is a transmission error at a signed
distance. Never transfer a grey level, phase, dot or stroke between sides.
"""
from dataclasses import dataclass
import numpy as np
import engine55
import phase_rim

_DIST = np.linspace(-1., 1., 101)
_ALPHA = engine55.cdf(_DIST/engine55.SIGMA)


def ramp(x, low, high):
    return np.clip((x-low)/(high-low), 0., 1.)


def _continuity(side, raw, floor, grid):
    """Reject a shading step or unrelated screens meeting on a boundary."""
    d = side.d
    outer, inner = d < -1.85, d > 2.24
    if min(outer.sum(), inner.sum()) < 8:
        return 1.
    columns = [np.ones_like(d), (side.t-side.t.mean())/max(np.ptp(side.t),1.), d/4.]
    if grid is not None:
        for fx, fy in grid.waves:
            phi = 2.*np.pi*(fx*side.x+fy*side.y)
            columns.extend((np.cos(phi), np.sin(phi)))
    mat = np.column_stack(columns)
    base = raw/np.where(d < 0., 1., floor)
    # Fit an explicit discontinuity as well as a slow shading ramp.
    valid = outer | inner
    model = np.column_stack((mat, inner))[valid]
    signal = base[valid]
    weight = np.ones_like(signal)
    for _ in range(3):
        wt = model.T*weight
        beta = np.linalg.solve(wt@model+np.eye(model.shape[1])*.04, wt@signal)
        err = signal-model@beta
        scatter = max(2., 1.48*np.median(abs(err)))
        weight = 1./(1.+(err/(2.*scatter))**2)
    confidence = 1.-ramp(abs(beta[-1])/scatter, 1.7, 3.1)*ramp(abs(beta[-1]), 6., 14.)
    if grid is not None:
        def wave(ids):
            a = mat[ids]
            return np.linalg.solve(a.T@a+np.eye(a.shape[1])*.1, a.T@base[ids])[3:]
        a, b = wave(inner), wave(outer)
        power = np.linalg.norm(a)*np.linalg.norm(b)
        if power > 60.:
            confidence *= ramp(a@b/power, -.40, .35)
    return float(confidence)


def _phase(side, raw, floor, grid):
    if grid is None or not len(raw):
        return None
    d = side.d
    y = raw / np.where(d < 0., 1., floor)
    model = phase_rim._model(side.x, side.y, side.t, d, y, grid)
    if model is None:
        return None
    pred, err, noise, coef = model
    energy = np.linalg.norm(coef[3:7])
    trust = (ramp(energy/noise, 1., 2.1) * ramp(26.-noise, 0., 16.)
             * ramp(15.-abs(coef[2]), 0., 7.))
    if trust <= 0.:
        return None
    return pred, float(trust), float(noise)


@dataclass
class Band:
    ids: np.ndarray
    level: np.ndarray
    strength: float
    balance: float
    single: float
    noise: float


def _measure(ids, d, raw, floor, nominal, phase):
    # With fewer than two rows of backing on a narrow side, use a narrower
    # support strip. Never cross the contour bisector to get more samples.
    z, obs = d[ids], raw[ids]
    left, right = z < -1.86, z > 2.12
    if right.sum() < 3:
        right = z > 1.76
    if left.sum() < 2 or right.sum() < 2:
        return None
    flank = obs/np.where(z < 0., 1., floor)
    phase_trust = 0.
    if phase is not None:
        pred, phase_trust, scatter = phase
        pattern = pred[ids]
        miss = abs(pattern-flank)
        phase_trust *= ramp(35.-np.median(miss[left | right]), 0., 21.)
        # Keep the local shading even if the overall screen model is good.
        pattern = (pattern-np.median(pattern[left | right]))*phase_trust
    else:
        pattern = 0.
    paper = flank-pattern
    outer, inner = np.median(paper[left]), np.median(paper[right])
    backing = outer+(inner-outer)*ramp(z, np.median(z[left]), np.median(z[right]))
    level = np.clip(backing+pattern, 0., 255.)
    noise = np.median(abs((flank-level)[left | right]))
    agreement = ramp(54.-abs(outer-inner), 0., 35.) * ramp(53.-noise, 0., 30.)
    agreement *= ramp(min(outer, inner), 62., 137.) * ramp(289.-inner, 0., 25.)
    src = obs/np.maximum(level, 55.)
    err = src-nominal[ids]
    good = (level > 67.) & (abs(err) < .28)
    high = good & (z >= -1.52) & (z < -.32)
    low = good & (z >= .50) & (z < 1.63)
    deep = good & (z >= .82) & (z < 1.7)
    if not deep.any() and low.any():
        # With a nearly axis-aligned edge the entire row can land between
        # two bins. Keep the backing estimate and check the trough separately.
        deep = low
    if not high.any() or not low.any() or not deep.any():
        return None
    count = min(high.sum(), low.sum())
    bright = np.median(err[high])
    close = good & (z >= -.89) & (z < -.17)
    if outer > 223. and close.sum() >= 2:
        bright = max(bright, .82*np.median(err[close]))
    dark = -np.median(err[low])
    dip = floor-np.median(src[deep])
    # A smooth optical transition has zero excess, even on a sharp step.
    # Test the covered plateau too, so a simple position error has little
    # influence. A clipped white peak need not be brighter than white.
    allowance = min(.022, noise/max(outer, 80.)/np.sqrt(count)*.24)
    h = ramp(bright, .003+allowance, .045+allowance)
    l = ramp(dark, .010+allowance, .055+allowance)
    trough = ramp(dip, .003, .035)
    repeat = ramp(count, 0., 5.)
    strength = np.sqrt(h*l*trough)*agreement*np.sqrt(repeat)
    # A peer only regularizes a locally measured dip. An unrelated edge
    # cannot start a correction on a clean, unsupported or ink-only side.
    balance = agreement*ramp(dark, .015, .060)*trough*ramp(bright, -.014, .024)
    # A lone inner lobe is ambiguous with drawn shading. Accept it only
    # on a predictable lattice and with a return to baseline on both sides.
    single = 0.
    if phase_trust > .88 and noise < 5. and count >= 4 and abs(bright) < .012:
        center = abs(z) < .31
        plateau = good & (z > 1.8) & (z < 2.42)
        if center.sum() >= 2 and plateau.any():
            single = (ramp(abs(dark), .031, .05) * agreement
                      * ramp(.018-abs(np.median(err[center])), 0., .012)
                      * ramp(.024-abs(np.median(err[plateau])), 0., .015)
                      * ramp(.017-np.median(abs(err[low]+dark)), 0., .01))
    return Band(ids, level, float(strength), float(balance), float(single), float(noise))


class Response:
    """A low-dimensional optical response measured without using edited pixels."""
    def __init__(self, side, samples, opacity, grid):
        self.side = side
        self.optical = None
        self.raw = samples
        self.bands = []
        d = side.d
        floor = max(.06, 1.-opacity)
        self.floor = floor
        self.nominal = 1.-opacity*engine55.cdf(d/engine55.SIGMA)
        self.model = None
        self.confidence = 0.
        self.stability = 0.
        if not len(d):
            return
        local = _phase(side, samples, floor, grid)
        # Equal-length strips avoid starving the last few pixels on a short
        # edge. They are aligned to physical endpoints even on polygon tiles.
        bins = max(1, int(round(side.length/9.)))
        cuts = np.searchsorted(side.t, np.linspace(0., side.length, bins+1))
        for a, b in zip(cuts, cuts[1:]):
            if b <= a:
                continue
            part = _measure(np.arange(a, b), d, samples, floor, self.nominal, local)
            if part is not None:
                self.bands.append(part)
        if not self.bands:
            return
        self.stability = stability = _continuity(side, samples, floor, grid)
        self.reference = np.zeros_like(samples, dtype=float)
        for band in self.bands:
            self.reference[band.ids] = band.level
            band.strength *= stability
            band.single *= stability
            band.balance *= stability
        # A drawn stripe darkens the light and dark dots by a similar
        # amount. A transmission dip scales with the backing brightness.
        if any(v.single for v in self.bands):
            band_ids = np.concatenate([v.ids for v in self.bands if v.single])
            ix = band_ids[(d[band_ids] > .74) & (d[band_ids] < 1.40)]
            if len(ix) >= 10:
                level = self.reference[ix]
                hi = level > np.median(level)
                if min(hi.sum(), (~hi).sum()) >= 4:
                    span = level[hi].mean()-level[~hi].mean()
                    if span > 20.:
                        shape = np.exp(-.5*((d[ix]-1.05)/.43)**2)
                        amp = abs(samples[ix]-level*self.nominal[ix])/shape
                        slope = (amp[hi].mean()-amp[~hi].mean())/span
                        for band in self.bands:
                            band.single *= ramp(slope, .010, .025)
        self.confidence = max(max(v.strength, v.single) for v in self.bands)
        # Pool signed response coefficients only. The small ridge tends to
        # the nominal mask in under-sampled rows rather than extrapolating.
        knots = np.arange(-2, 4)*.60
        self.basis = np.exp(-.5*((d[:, None]-knots)/.38)**2)
        weights, err = np.zeros_like(d), np.zeros_like(d)
        for part in self.bands:
            ix = part.ids
            error = samples[ix]/np.maximum(part.level, 55.) - self.nominal[ix]
            weights[ix] = part.strength**2*(part.level > 70.)*(abs(error) < .27)
            err[ix] = error
        weights *= (d > -2.) & (d < 2.4)
        self.mass = weights.sum()
        if self.mass > 0.:
            w = weights
            for _ in range(4):
                a = self.basis.T * w
                self.model = np.linalg.solve(a@self.basis + .14*np.eye(len(knots)), a@err)
                w = weights/(1.+((err-self.basis@self.model)/.038)**2)

    def proposal(self, old, peers, available):
        """Estimate a correction on unclaimed samples of this particular edge."""
        change = np.zeros_like(old, dtype=float)
        if not self.bands or not .15 < self.floor < .88:
            return change, 'insufficient'
        other = [r for r in peers if r is not self and r.model is not None]
        support = sum(r.mass for r in other)
        peer = sum((r.model*r.mass for r in other), np.zeros(6))/max(1., support)
        blend = ramp(support, 4., 38.)*np.exp(-self.mass/34.)
        own = self.model if self.model is not None else np.zeros(6)
        model = (1.-blend)*own + blend*peer
        trans = self.nominal + np.clip(self.basis@model, -.16, .18)
        prediction = np.minimum(255., self.raw / np.clip(trans, max(.10, .61*self.floor), 1.18))
        for band in self.bands:
            ix = band.ids
            z, level = self.side.d[ix], band.level
            outer = (z >= -1.5) & (z < -.32)
            inner = (z >= .50) & (z < 1.63)
            if not available[ix].any() or not outer.any() or not inner.any():
                continue
            conf = max(band.strength, blend*band.balance)
            # A lone signed lobe requires repeated, independent evidence.
            if band.single > conf and sum(v.single > .3 for v in self.bands) >= max(2,.5*len(self.bands)):
                excess = self.raw[ix]/np.maximum(70., level) - self.nominal[ix]
                shape = np.exp(-.5*((z-1.05)/.43)**2)
                gain = np.clip(np.median(excess[inner]/shape[inner]), -.065, .065)
                value = np.minimum(255., self.raw[ix]/np.maximum(.10, self.nominal[ix]+gain*shape))
                conf = band.single*.84
            else:
                value = prediction[ix]
            if conf <= 0.:
                continue
            self.confidence = max(self.confidence, float(conf))
            before = old[ix]-level
            after = value-level
            # Check the signed bias of the two bands. Comparing the point
            # errors alone would favour smearing the original printed dots.
            def bias(x):
                return abs(np.median(x[inner]))+abs(np.median(x[outer]))
            improvement = bias(before)-bias(after)
            trust = ramp(improvement, 2., 12.)*ramp(conf, .14, .71)
            trust *= ramp(np.median(abs(before))-np.median(abs(after)), -10., -2.)
            protect = ramp(99.-abs(after), 0., 51.) * ramp(value, 50., 108.)
            protect *= ramp(old[ix], 45., 93.)*ramp(np.minimum(z+1.65, 2.1-z), 0., .38)
            room = ramp(abs(before)-abs(after), -12., 1.)
            change[ix] = trust*protect*room*(value-old[ix])
        return change, 'peer' if blend > .20 else 'local'

    def residual(self, old, correction):
        """Measure only the remaining signed error, never reapply a gain.

        A local dot peak is not itself evidence. Verify a sustained bias of
        neighbouring samples on both sides and an optical dip in the source.
        Correct the common shift of their distribution, preserving contrast.
        """
        if not self.stability or not .15 < self.floor < .88:
            return correction
        d, t = self.side.d, self.side.t
        floor = self.floor
        width = min(self.side.length, 14.)
        centers = np.linspace(.5*width, self.side.length-.5*width,
                              1+int(np.ceil(2.*(self.side.length-width)/width)))
        cur = old+correction
        change = np.zeros_like(d)
        weights = np.zeros_like(d)
        for mid in centers:
            left, right = np.searchsorted(t, [mid-width*.5, mid+width*.5])
            if right-left < 20:
                continue
            sl = slice(left, right)
            z, src, img = d[sl], self.raw[sl], cur[sl]
            a = src[(z < -1.94) & (z >= -4.5)]
            b = src[(z > 2.18) & (z <= 4.5)]/floor
            if min(len(a), len(b)) < 4:
                continue
            x, y = np.median(a), np.median(b)
            noise = .5*(np.median(abs(a-x))+np.median(abs(b-y)))
            quality = (self.stability*ramp(min(x,y), 88., 144.)
                       * ramp(39.-abs(x-y), 0., 24.)*ramp(46.-noise, 0., 22.))
            if not quality:
                continue
            # Remove predicted dot contrast before testing for two lobes.
            # A strip without a good local estimate is not extrapolated
            # from a different part of the artwork.
            level = np.maximum(self.reference[sl], 55.)
            # Locate the transition again on the source, independently of
            # the outline. A subpixel offset moves the residual trough too.
            ratio = src/level
            covered = (1.-ratio)/(1.-floor)
            cross = (abs(z)<1.75) & (covered>.12) & (covered<.88)
            offset = 0.
            if cross.sum() >= 5:
                shifts = z[cross]-np.interp(covered[cross], _ALPHA, _DIST)
                shift = np.median(shifts)
                if np.median(abs(shifts-shift)) < .18:
                    offset = np.clip(shift, -.85, .85)*ramp(abs(shift), .18, .48)
            pos = z-offset
            raw_err = ratio-(1.-(1.-floor)*engine55.cdf(pos/engine55.SIGMA))
            err = img-level
            clear = (img > 74.) & (level > 67.) & (abs(err) < 94.) & (abs(raw_err)<.20)
            outside = (pos >= -1.36) & (pos < -.26)
            inside = (pos >= .52) & (pos < 1.61)
            lo, hi = outside & clear, inside & clear
            if min(lo.sum(), hi.sum()) < 4:
                continue
            support = min(lo.sum()/outside.sum(), hi.sum()/inside.sum())
            bright = np.median(raw_err[lo])
            dark = -np.median(raw_err[hi])
            dip = np.median(floor-src[hi]/level[hi])
            # Censored highlights have no headroom for the outer peak.
            clipped = ramp(x, 236., 252.)*ramp(np.median(src[lo]), 220., 249.)
            evidence = ramp(dark, .017, .051)*ramp(dip, .002, .03)
            evidence *= max(ramp(bright, .002, .039), clipped)
            def bias(section):
                values = np.clip(err[section], -55., 55.)
                return .55*np.median(values)+.45*np.mean(values)
            high, low = bias(lo), bias(hi)
            # A bright strip on a screened background may have already
            # lost the inner lobe during the earlier rim pass. The covered
            # source must still show a dip, even if the result no longer does.
            overshoot = (ramp(high, 15., 30.)*ramp(bright, .06, .15)
                         * ramp(dark, .02, .055)*ramp(dip, .006, .03)
                         * ramp(24.-noise, 0., 9.))
            confidence = (quality*evidence**.5*ramp(support,.48,.82)
                          *ramp(high-low, 8.+.20*noise, 19.+.30*noise)
                          *ramp(high, -8., 1.)*max(ramp(-low, 4., 14.),overshoot))
            if confidence <= 0.:
                continue
            self.confidence = max(self.confidence, float(confidence))
            value = (np.clip(-low, 0., 38.)*np.exp(-.5*((pos-1.05)/.51)**2)
                     -np.clip(high, 0., 25.)*np.exp(-.5*((pos+.82)/.46)**2))
            protect = (ramp(img, 69., 122.)*ramp(98.-abs(err), 0., 41.)
                       * ramp(np.minimum(z+1.65, 2.1-z), 0., .4))
            taper = np.maximum(0., 1.-2.*abs(t[sl]-mid)/width)
            change[sl] += confidence*protect*value*taper*clear
            weights[sl] += taper
        correction += change/np.maximum(.55, weights)
        return correction

    def limit(self, old, delta):
        """Use a second, phase-independent check against polarity reversal."""
        for band in self.bands:
            ix = band.ids
            if not delta[ix].any():
                continue
            d, raw = self.side.d[ix], self.raw[ix]
            outside = (d >= -1.32) & (d < -.25)
            inside = (d >= .56) & (d < 1.54)
            a, b = raw[(d > -4.3) & (d < -1.92)], raw[(d > 2.1) & (d < 4.2)]/self.floor
            if min(len(a), len(b), outside.sum(), inside.sum()) < 3:
                continue
            x, y = np.median(a), np.median(b)
            base = x+(y-x)*ramp(d, -3., 3.)
            # Dark artwork that already covers the exposed shoulder makes
            # the paired optical estimate unreliable, especially on a short side.
            outside_bias = np.median((old[ix]-band.level)[outside])
            if band.noise > 10.:
                delta[ix] *= ramp(outside_bias, -17., -5.)
            def gap(v):
                return np.median(v[outside])-np.median(v[inside])
            now = old[ix]-base
            before, after = gap(now), gap(now+delta[ix])
            if abs(after) > abs(before)+3.:
                delta[ix] = 0.
            elif before*after < 0. and abs(after) > 3.:
                delta[ix] *= (abs(before)+1.)/abs(before-after)


def finish(pixels, coverage, contour, write, report):
    """Commit only unclaimed residuals, once per pixel and physical side."""
    result = pixels
    records = report.setdefault('side_response_edges', [
        dict(index=k, mode='insufficient', confidence=0., pixels=0)
        for k in range(contour.count)])
    up = down = 0
    for evidence in contour.optics:
        response = evidence.response
        side = response.side
        record = records[side.index]
        pos = side.y, side.x
        allowed = (coverage[pos] > 0.) & (write[pos] > 0.) & (side.d > -1.65) & (side.d < 2.1)
        if not allowed.any():
            if record['mode'] == 'insufficient':
                record['mode'] = 'masked'
            continue
        old = pixels[pos]
        free = allowed if contour.border_fixed is None else allowed & ~contour.border_fixed[pos]
        delta, mode = response.proposal(old, contour.responses, free)
        delta[~free] = 0.
        if not delta.any() and mode != 'insufficient':
            mode = 'local'
        delta = response.residual(old, delta)
        if response.optical is not None and response.optical.any():
            # The physical inverse already accounted for attenuation here.
            # Only let a measured remainder move the result towards the
            # reference. Do not apply the same estimated dip a second time.
            ix = response.optical
            residual = response.reference[ix]-old[ix]
            amount = np.maximum(0.,np.sign(residual)*delta[ix])
            delta[ix] = np.sign(residual)*np.minimum(amount,.5*np.maximum(0.,abs(residual)-4.))
        delta[~allowed] = 0.
        response.limit(old, delta)
        prior = np.clip(old+delta, 0., 255.)
        model = evidence.propose(prior,final=True)
        model = evidence.rebalance(model)
        new = evidence.safeguard(prior,model)
        if np.any(abs(new-prior)>.5):
            fit = evidence.fit
            response.confidence = max(response.confidence,fit.confidence)
            if fit.shared:
                mode = 'peer'
        take = allowed & (np.rint(old) != np.rint(new))
        confidence = round(float(response.confidence), 3)
        if take.any():
            if result is pixels:
                result = pixels.copy()
            result[side.y[take], side.x[take]] = new[take]
            up += int(np.sum(new[take] > old[take]))
            down += int(np.sum(new[take] < old[take]))
            if not record['pixels'] or confidence > record['confidence']:
                record.update(mode=mode, confidence=confidence)
            record['pixels'] += int(take.sum())
        elif not record['pixels'] and mode != 'insufficient':
            record.update(mode='keep', confidence=max(confidence, record['confidence']))
    report['side_response_checked'] = len(records)
    report['side_response_sides'] = [r['index'] for r in records if r['pixels']]
    for key, count in [('pixels', up+down), ('up', up), ('down', down)]:
        field = 'side_response_' + key
        report[field] = report.get(field, 0) + count
    return result
