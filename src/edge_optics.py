"""Compare an ordinary soft mask, an absorbing rim and signed ringing.

Only the original intensities enter the fit. A contour can share an optical
profile, never a background value or a position error, between its sides.
"""
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import engine55
from side_response import ramp, _DIST, _ALPHA


@dataclass(frozen=True)
class Fit:
    kind: str
    offset: float
    sigma: float
    width: float
    extra: float
    confidence: float = 0.
    shared: bool = False

    def describe(self, pixels):
        return dict(kind=self.kind, offset=round(float(self.offset), 3),
                    sigma=round(float(self.sigma), 3), width=round(float(self.width), 3),
                    extra=round(float(self.extra), 4), confidence=round(float(self.confidence), 3),
                    shared=self.shared, pixels=int(pixels))


def _shape(d, kind, offset, sigma, width):
    z = d-offset
    mask = engine55.cdf(z/sigma)
    if kind == 'dark':
        return mask, mask-engine55.cdf((z-width)/sigma)
    if kind == 'ring':
        radius = .36*width+.06
        return mask, (np.exp(-.5*((z-width)/radius)**2)
                      -np.exp(-.5*((z+width)/radius)**2))
    return mask, 0.


def _predict(d, alpha, fit):
    mask, lobe = _shape(d, fit.kind, fit.offset, fit.sigma, fit.width)
    return 1.-alpha*mask-fit.extra*lobe


@lru_cache(maxsize=3)
def _bank(kind):
    offsets = np.arange(-6, 7)*.12
    blur = [.27, .37, .46, .535, .64, .78, .94]
    widths = dict(normal=[0.], dark=[.55, .8, 1.05, 1.3, 1.62, 2., 2.4],
                  ring=[.69, .9, 1.09, 1.32, 1.58])[kind]
    params = np.stack(np.meshgrid(offsets, blur, widths), axis=-1).reshape(-1,3)
    d = np.arange(-64, 97)[None,:]/32.
    mask, lobe = _shape(d, kind, *params.T[:,:,None])
    return params, mask.T.copy(), None if kind == 'normal' else lobe.T.copy()


def _loss(e):
    return np.minimum(abs(e), .095)


def _shade_error(d, obs, alpha, weight, base):
    """Competing hypotheses used only to veto a dark-rim correction.

    A soft shadow modulates the artwork *before* the normal mask. A single
    isolated trough does not explain the beginning of a physical border.
    Neither model is ever used to write pixels.
    """
    p = np.array([[base.offset, base.sigma, .6, 1., .12],
                  [base.offset, base.sigma, 1.0, .43, .065]])
    def predict(params):
        offset,blur,center,radius,depth = np.moveaxis(params[...,None], -2, 0)
        normal = 1.-alpha*engine55.cdf((d-offset)/blur)
        valley = depth*np.exp(-.5*((d-center)/radius)**2)
        return normal-valley*np.where(np.arange(2)[:,None,None]==0, normal, 1.)
    steps = np.vstack((np.zeros(5), np.eye(5)*.003))
    for _ in range(4):
        model = predict(p[:,None,:]+steps)
        error = obs-model[:,0]
        jac = (model[:,1:]-model[:,:1])/.003
        a = jac*(weight/(1.+(error/.041)**2))[:,None,:]
        grad = np.linalg.solve(a@jac.transpose(0,2,1)+np.diag([.015,.015,.014,.014,.02]),
                               a@error[:,:,None])
        p = np.clip(p+grad[...,0], [[-.92,.2,.05,.7,.0],[-.92,.2,.75,.25,.0]],
                    [[.92,1.05,1.25,1.6,.34],[.92,1.05,1.48,.54,.16]])
    return _loss(obs-predict(p[:,None,:])[:,0])@weight/weight.sum()


def _solve(d, obs, alpha, kind, weight):
    """Coarse robust search, then refine against actual subpixel distances."""
    params, masks, lobes = _bank(kind)
    k = np.rint(d*32.).astype(int)+64
    error = 1.-alpha*masks[k]-obs[:,None]
    cap = min(.32, .93-alpha, .68*(1.-alpha))
    if lobes is None:
        gain = np.zeros(len(params))
    else:
        lobes = lobes[k]
        w = lobes*weight[:,None]
        gain = np.clip((w*np.clip(error, -.28, .32)).sum(0)/(.025+(w*lobes).sum(0)), 0., cap)
        error -= lobes*gain
    cost = weight@_loss(error)/weight.sum()
    cost += .006*abs(params[:,0])+.006*abs(params[:,1]-engine55.SIGMA)+.009*gain
    best = int(cost.argmin())
    p = np.r_[params[best],gain[best]]
    size = 2 if kind == 'normal' else 4
    lo = [-.92, .19, .39, 0.]
    hi = [.92, 1.1, 1.85 if kind == 'ring' else 2.65, cap]
    for _ in range(3):
        delta = np.vstack((np.zeros(4),np.eye(4)[:size]*.003))
        args = (p[None,:]+delta).T[:,:,None]
        mask, shape = _shape(d, kind, *args[:3])
        model = 1.-alpha*mask-args[3]*shape
        jac = (model[1:]-model[0])/.003
        err = obs-model[0]
        w = weight/(1.+(err/.042)**2)
        a = jac*w
        step = np.linalg.solve(a@jac.T+np.diag([.028,.025,.006,.014][:size]), a@err)
        p[:size] = np.clip(p[:size]+step, lo[:size], hi[:size])
    return Fit(kind, *map(float, p))


class Evidence:
    def __init__(self, response):
        self.response = response
        self.fit = None
        self.vote = None
        self.shade = None
        self.alpha = 1.-response.floor
        if not response.bands or not .12 < self.alpha < .85:
            return
        side = response.side
        d = side.d
        level = response.reference
        self.obs = response.raw/np.maximum(55., level)
        self.support = np.zeros_like(d)
        for band in response.bands:
            ix = band.ids
            z, raw = d[ix], response.raw[ix]
            outside, inside = z < -1.85, z > 2.6
            if inside.sum() < 2:
                inside = z > 2.08
            if min(outside.sum(), inside.sum()) < 2:
                continue
            e = raw/np.where(z < 0., 1., response.floor)-level[ix]
            mismatch = abs(np.median(e[outside])-np.median(e[inside]))
            bright = min(np.median(level[ix][outside]),np.median(level[ix][inside]))
            self.support[ix] = (ramp(40.-band.noise, 0., 27.) * ramp(33.-mismatch, 0., 23.)
                                * ramp(bright, 79., 138.))
        valid = ((d >= -1.93) & (d <= 2.96) & (level > 72.) & (self.support > .04)
                 & (self.obs > .07) & (self.obs < 1.36))
        if valid.sum() < 13 or min((valid & (d < -.23)).sum(),(valid & (d > .4)).sum()) < 3:
            return
        # Use the median of nearby distances so a stroke crossing a long
        # contour cannot dominate a search, or make its cost grow unbounded.
        idx = np.flatnonzero(valid)
        if len(idx) > 54:
            idx = idx[np.argsort(d[idx])]
            n = len(idx)//40
            groups = idx[:n*40].reshape(40,n)
            sub = np.argsort(self.obs[groups], axis=1)[:,n//2]
            idx = np.r_[groups[np.arange(40), sub], idx[n*40:]]
        args = d[idx], self.obs[idx], self.alpha
        wt = self.support[idx]
        base = _solve(*args, 'normal', wt)
        ids = np.flatnonzero(valid & (d > -1.68) & (d < 2.62))
        if len(ids) < 11:
            return
        self.ids = ids
        self.base = base
        self.error = self._errors(base)
        quality = float(ramp(.085-self.error.mean(), 0., .063))
        self.fit = replace(base,confidence=quality)
        dip = valid & (d > base.offset+.46) & (d < base.offset+2.15)
        if dip.sum() < 3 or np.percentile(self.obs[dip], 25.) > response.floor-.003:
            return
        best = 0.
        for kind in ('dark','ring'):
            fit = _solve(*args, kind, wt)
            score, trust = self._validate(fit)
            if score > best:
                best = score
                self.vote = replace(fit,confidence=trust)
        if self.vote is not None and self.vote.confidence >= .23:
            self.fit = self.vote

    def _errors(self, fit):
        ix = self.ids
        expected = _predict(self.response.side.d[ix],self.alpha,fit)
        # An exterior overshoot may be clipped by white paper.
        expected = np.minimum(expected, 255./np.maximum(55., self.response.reference[ix]))
        return _loss(expected-self.obs[ix])

    def _validate(self, fit):
        """Require evidence on both halves along the side, and a real dip."""
        r = self.response
        if fit.extra < .022 or r.stability <= 0.:
            return 0., 0.
        ix = self.ids
        d, t = r.side.d[ix], r.side.t[ix]
        z = d-fit.offset
        inner = (z > .44) & (z < max(1.54, fit.width+.22))
        if inner.sum()<3:
            return 0., 0.
        err = self._errors(fit)
        gain = self.error-err
        weight = self.support[ix]
        loss = np.average(err, weights=weight)
        drop = np.average(gain, weights=weight)
        if drop < .002 or loss > .079:
            return 0., 0.
        dip = np.median(r.floor-self.obs[ix][inner])
        span = np.ptp(t)
        split = (np.floor((t-t.min())/max(1.2, min(4., span/3.))).astype(int)%2)==0
        if min(split.sum(), (~split).sum()) < 3:
            return 0., 0.
        weakest = min(np.average(gain[g],weights=weight[g]) for g in (split,~split))
        confidence = (ramp(drop, .002, .009)*ramp(weakest, -.003, .004)
                      *ramp(.079-loss, 0., .045)*ramp(dip, -.003, .020)
                      *ramp(drop/(loss+.004), .072, .41)*r.stability)
        if fit.kind == 'dark' and confidence > 0.:
            # Do not let the darkest points vanish from the test simply
            # because they were too dark to estimate the gain reliably.
            core = (r.side.d-fit.offset>.48)&(r.side.d-fit.offset<1.64)
            if (fit.extra >= .655*r.floor or not core.any()
                    or np.mean(self.obs[core]<.33*r.floor)>.16):
                return 0., 0.
            if self.shade is None:
                self.shade = _shade_error(d, self.obs[ix], self.alpha, weight, self.base)
            shadow, isolated = self.shade
            confidence *= ramp(shadow-loss, .0002, .0027)
            confidence *= ramp(isolated-loss, -.00235, -.0007)
        if fit.kind == 'ring':
            outside = (z > -1.58) & (z < -.45)
            if outside.sum()<3:
                return 0., 0.
            peak = self.obs[ix][outside]-(1.-self.alpha*engine55.cdf(z[outside]/fit.sigma))
            real = np.median(self.obs[ix][outside])-1.
            clipped = ramp(np.median(r.raw[ix][outside]),233.,250.)
            confidence *= ramp(np.median(peak), .004, .028)*max(ramp(real,-.006,.016),clipped)
        return float(drop*confidence), float(confidence)

    def borrow(self, others):
        if not hasattr(self,'error') or self.fit.confidence > .75 and self.fit.kind!='normal':
            return
        votes = [p.vote for p in others if p is not self and p.vote is not None
                 and p.vote.confidence>.63 and len(p.ids)>=32]
        if not votes:
            return
        # Share only shape parameters. A position shift is always local.
        group = max(('dark','ring'),key=lambda k:sum(v.confidence for v in votes if v.kind==k))
        votes = [v for v in votes if v.kind==group]
        width, extra, sigma = np.median([(v.width,v.extra,v.sigma) for v in votes], axis=0)
        trial = Fit(group,self.base.offset,float(sigma),float(width),float(extra),shared=True)
        shifts = np.linspace(-.32,.32,13)
        options = [replace(trial,offset=trial.offset+float(u)) for u in shifts]
        trial = min(options,key=lambda it:np.mean(self._errors(it)))
        score, trust = self._validate(trial)
        local = self.fit.confidence if self.fit.kind!='normal' else 0.
        if score>0. and trust>.14 and (trust>local or (len(self.ids)<35 and trust>.72*local)):
            self.fit = replace(trial,confidence=trust)

    def local_ringing(self):
        """Measure paired lobes on sections hidden by a whole-side fit.

        Long lines crossing the frame can spoil the global estimate. Test
        for excess light outside the mask *and* a covered dip, using only
        the local backing on this section. Never transfer this to a peer.
        """
        self.sections = []
        r = self.response
        if self.fit is None or self.fit.kind == 'dark' or r.stability<.25:
            return
        for part in r.bands:
            ix = part.ids
            if not self.support[ix].any():
                continue
            d, obs = r.side.d[ix], self.obs[ix]
            offset = self.fit.offset
            cross = (abs(d)<1.45) & (obs<1.-.12*self.alpha) & (obs>r.floor+.12*self.alpha)
            if cross.sum() >= 4:
                shifts = d[cross]-np.interp((1.-obs[cross])/self.alpha, _ALPHA, _DIST)
                center = np.median(shifts)
                if np.median(abs(shifts-center)) > .32:
                    continue
                offset = np.clip(center,-.82,.82)
            z = d-offset
            outer = (z > -1.49) & (z < -.49)
            inner = (z > .64) & (z < 1.63)
            if min(outer.sum(),inner.sum())<4:
                continue
            peak = np.median(obs[outer])-1.
            dip = r.floor-np.median(obs[inner])
            if dip<.006 or dip>.48*r.floor or peak<-.036:
                continue
            bright = ramp(peak, .004, .052)
            clipped = (ramp(np.median(part.level[outer]),231.,251.)
                       *ramp(np.median(r.raw[ix][outer]),231.,253.))
            # A narrow transition on both flanks, with an interior return
            # to baseline, is stronger evidence than a single dark row.
            plateau = (z>1.98)&(z<3.14)
            if plateau.sum()<3:
                continue
            back = np.median(obs[plateau])
            trust = (ramp(dip, .006, .038)*max(bright,clipped)
                     *ramp(back-r.floor+dip, .003, .032)
                     *ramp(.065-abs(back-r.floor),0.,.046))
            if trust<.03:
                continue
            width = self.fit.width if self.fit.kind=='ring' else 1.
            self.sections.append((part,z,outer,inner,float(trust**.5*r.stability),width))

    def rebalance(self, current):
        """Refit amplitudes to actual remaining error, holding the phase fixed."""
        if not self.sections:
            return current
        out = current.copy()
        for part,z,outer,inner,trust,width in self.sections:
            ix = part.ids
            err = current[ix]-part.level
            def location(mask):
                e = np.clip(err[mask],-54.,54.)
                return .6*np.median(e)+.4*e.mean()
            high, low = location(outer), location(inner)
            if high-low<8. or high< -11. or low>12.:
                continue
            span = ramp(high-low, 8., 23.)
            strength = self.support[ix]*trust*span
            # Reject ink and avoid moving the uniform tone on either side.
            protect = ramp(current[ix],75.,119.)*ramp(86.-abs(err),0.,39.)
            d = self.response.side.d[ix]
            protect *= ramp(np.minimum(d+1.65, 2.1-d), 0., .34)
            radius = .36*width+.08
            step = (np.clip(-low,0.,38.)*np.exp(-.5*((z-width)/radius)**2)
                    -np.clip(high,0.,32.)*np.exp(-.5*((z+width)/radius)**2))
            out[ix] += strength*protect*step
        return np.clip(out,0.,255.)

    def displaced(self, prior):
        """A consistent displaced transition is distinct from a dark rim."""
        fit, r = self.fit, self.response
        if abs(fit.offset)<.48 or fit.confidence<.51 or r.stability<.5:
            return prior
        d = r.side.d
        expected = _predict(d,self.alpha,fit)
        corrected = np.minimum(255., r.raw/np.maximum(.09,expected))
        delta = np.zeros_like(d)
        for band in r.bands:
            ix = band.ids
            z = d[ix]
            transition = (z>min(0.,fit.offset)-.65)&(z<max(0.,fit.offset)+.65)
            if transition.sum()<6:
                continue
            early = self.obs[ix]-r.nominal[ix]
            late = self.obs[ix]-expected[ix]
            miss = np.median(abs(late[transition]))
            gain = np.median((abs(early)-abs(late))[transition])
            strength = ramp(gain, .055, .22)*ramp(.076-miss, 0., .047)
            if not strength:
                continue
            before, after = prior[ix]-band.level, corrected[ix]-band.level
            trust = (ramp(abs(before)-abs(after), 3., 16.)*ramp(66.-abs(after), 0., 34.)
                     *ramp(prior[ix],57.,110.)*ramp(.125-abs(late),0.,.073))
            delta[ix] = (corrected[ix]-prior[ix])*strength*trust*self.support[ix]
        return prior+delta

    def safeguard(self, prior, new):
        """Independent shoulders must support the direction of an update.

        Use overlapping sections so that a line crossing a strip boundary
        cannot flip the correction in the neighbouring patch.
        """
        r = self.response
        d,t = r.side.d,r.side.t
        trust = np.ones_like(d)
        changed = np.rint(prior)!=np.rint(new)
        if not changed.any():
            return prior
        length = r.side.length
        span = min(8.5,length)
        starts = np.linspace(0.,length-span,1+int(np.ceil((length-span)/(span*.45))))
        pairs = np.searchsorted(t,np.column_stack((starts,starts+span)))
        for a,b in pairs:
            if not changed[a:b].any():
                continue
            z = d[a:b]
            raw = r.raw[a:b]
            outer = (z>=-1.35)&(z<-.26)
            inner = (z>=.57)&(z<1.56)
            left = raw[(z>=-4.4)&(z< -1.9)]
            right = raw[(z>2.12)&(z<=4.35)]/r.floor
            if min(len(left),len(right),outer.sum(),inner.sum())<3:
                continue
            x,y = np.median(left),np.median(right)
            level = x+(y-x)*ramp(z,-3.,3.)
            def contrast(img):
                e = img[a:b]-level
                return np.median(e[outer])-np.median(e[inner])
            p,q = contrast(prior),contrast(new)
            if abs(q)>abs(p)+1.5:
                trust[a:b] = 0.
            elif p*q<0. and abs(q)>2.:
                trust[a:b] = np.minimum(trust[a:b],abs(p/(p-q)))
        return prior+(new-prior)*trust

    def propose(self, prior, *, final=False):
        """Verify against the already selected inverse, before any write."""
        fit, r = self.fit, self.response
        if fit is None:
            return prior
        if fit.kind=='normal':
            return prior if final else self.displaced(prior)
        if not final and fit.kind=='ring' and fit.confidence<.85:
            return prior
        d = r.side.d
        trans = _predict(d,self.alpha,fit)
        new = np.minimum(255., r.raw/np.maximum(.09,trans))
        delta = np.zeros_like(prior)
        for part in r.bands:
            ix = part.ids
            z = d[ix]-fit.offset
            within = (z > -.45) & (z < min(2.1,max(1.6,fit.width+.3)))
            if fit.kind=='ring':
                within |= (z >= -1.55) & (z <= -.45)
            if within.sum()<4 or not self.support[ix].any():
                continue
            level = part.level
            before = prior[ix]-level
            after = new[ix]-level
            gain = np.minimum(abs(before),65.)-np.minimum(abs(after),65.)
            improvement = .55*np.median(gain[within])+.45*gain[within].mean()
            # A fit may terminate partway along a side.
            base = _predict(d[ix], self.alpha, self.base)
            err = _loss(base-self.obs[ix])-_loss(trans[ix]-self.obs[ix])
            evidence = np.mean(err[within])
            conf = (ramp(improvement, 1., 8.)*ramp(evidence, .001, .013)
                    *ramp(fit.confidence, .18 if final else .48, .80)*self.support[ix])
            if not conf.any():
                continue
            protect = (ramp(prior[ix],45.,100.)*ramp(new[ix],52.,117.)
                       *ramp(84.-abs(after),0.,53.)*ramp(gain,-6.,2.))
            edge = ramp(np.minimum(d[ix]+1.65,2.1-d[ix]),0.,.29)
            if fit.kind=='dark':
                edge *= ramp(z+.89,0.,.64)
                # An isolated subpixel trough can be explained by a
                # small displacement alone. Do not preempt the normal
                # inverse unless the new estimate adds information.
                if fit.width < .84:
                    edge *= ramp(improvement, 6., 14.)*ramp(fit.confidence,.65,.9)
                if np.mean(self.obs[ix][within]<.45*r.floor)>.21:
                    continue
            if final:
                protect *= ramp(gain, 0., 5.)
            elif fit.kind=='ring':
                # Existing signed-curve fits are preferable when supported.
                protect *= ramp(9.-part.noise, 0., 5.)*ramp(improvement, 15., 27.)
            delta[ix] = (new[ix]-prior[ix])*conf*protect*edge
        return prior+delta


def estimate(responses):
    fits = [Evidence(r) for r in responses]
    for f in fits:
        f.borrow(fits)
        f.local_ringing()
    return fits
