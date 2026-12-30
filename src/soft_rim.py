"""Re-estimate a shared soft boundary from original intensities, without a grid."""
import numpy as np
from engine55 import cdf, unit
import pixel_trace as audit


def _flank(t, v, select):
    # Sorted tangential coordinates allow short rolling windows even for a
    # long, rotated side. Bounded memory, no reflected padding.
    x, a = t[select], v[select]
    lo = np.searchsorted(x, t-2.6, side='right')
    hi = np.searchsorted(x, t+2.6)
    ok = hi-lo >= 5
    mid = np.full_like(t, np.nan)
    if ok.any():
        idx = lo[ok,None] + np.arange((hi-lo).max())
        vals = np.where(idx < hi[ok,None], a[np.minimum(idx,len(a)-1)], np.nan)
        m = np.nanmedian(vals,axis=1)
        mid[ok] = np.where(np.nanmedian(abs(vals-m[:,None]),axis=1)<=19.,m,np.nan)
    return mid


def _samples(side, raw, alpha):
    d,t = side.d,side.t
    outside = _flank(t,raw,(d>=-5.) & (d< -2.1))
    inside = _flank(t,raw/(1.-alpha),(d>=2.45) & (d<5.25))
    same = (np.minimum(outside,inside)>=110.) & (abs(outside-inside)<=26.)
    base = outside+(inside-outside)*((d+3.55)/7.4)
    good = same & (side.end>=2.) & (d>=-1.7) & (d<=2.1)
    return good,base


def _transmission(d, alpha, shift, width):
    return 1.-alpha*cdf((d-shift)/width)


def _fit(side, raw, alpha, prior, good, base, *, reference=None):
    # A fixed model from a different side has no free fit parameters.
    # Keep the original minimum for all independent searches.
    # Window callers pass integer indices, avoiding a full-side scan per window.
    t = side.t[good]
    if len(t)<(28 if reference is None else 20) or np.ptp(t)<8.:
        return
    d = side.d[good]
    outer = d<0.
    if min(outer.sum(),(~outer).sum())<10:
        return
    observed, backing = raw[good],base[good]
    residual = observed-backing*_transmission(d,alpha,*prior)
    # A wide blur darkens the outer shoulder and brightens the inner one.
    # A simple shift, a step or a dark parallel stroke is insufficient.
    if np.median(residual[outer])> -1.5 or np.median(residual[~outer])<1.5:
        return
    # Bound the cost of the search, then validate on both full flanks.
    take = slice(None,None,1+len(d)//384)
    def search(shifts,widths):
        x,w = np.meshgrid(shifts,widths)
        tr = _transmission(d[take],alpha,x.ravel()[:,None],w.ravel()[:,None])
        loss = np.minimum(27.,abs(observed[take]-backing[take]*tr)).mean(axis=1)
        k = np.argmin(loss)
        return x.flat[k],w.flat[k]
    if reference is None:
        x,w = search(np.linspace(-.4,.4,9),np.linspace(.6,1.4,9))
        x,w = search(x+np.linspace(-.08,.08,9),w+np.linspace(-.10,.10,9))
    else:
        x,w = reference
    if w<max(.74,prior[1]+.12) or w>=1.5 or abs(x)>=.47:
        return
    error = abs(observed-backing*_transmission(d,alpha,x,w))
    gain = np.minimum(27.,abs(residual))-np.minimum(27.,error)
    if gain.mean()<1. or gain.mean()<.10*np.minimum(27.,abs(residual)).mean():
        return
    for flank in (outer,~outer):
        if gain[flank].mean()<=0. or np.mean(gain[flank]>.5)<.51:
            return
        if reference is not None and (gain[flank].mean()<1. or
                np.ptp(t[flank])<8. or np.mean(gain[flank]>.5)<.55):
            return
    return float(x),float(w)


def _matches(a,b):
    return abs(a[1]-b[1])<=.22 and abs(a[0]-b[0])<=.30


def _confirm(side, observation, alpha, prior, anchor, span):
    """Require evidence on another side, never two windows of the anchor."""
    raw,good,base = observation
    if good.sum()<28:
        fit = _fit(side,raw,alpha,prior,good,base,reference=anchor)
        if fit is not None:
            return fit,good,True
        return
    # The backing may change along a long edge. Keep the normal sample
    # threshold in each window and limit writes to verified stretches.
    run = side.length-4.-span
    if run<=0.:
        return
    confirmed = np.zeros_like(good)
    best = None
    for start in np.linspace(2.,2.+run,1+int(np.ceil(2.*run/span))):
        lo,hi = np.searchsorted(side.t,[start,start+span])
        valid = lo+np.flatnonzero(good[lo:hi])
        if len(valid)<28:
            continue
        fit = _fit(side,raw,alpha,prior,valid,base)
        if fit is not None and _matches(fit,anchor):
            confirmed[valid] = True
            if best is None or len(valid)>best[0]:
                best = len(valid),fit,valid
    if best is None:
        return
    if confirmed.sum()>best[0]:
        fit = _fit(side,raw,alpha,prior,confirmed,base)
        if fit is not None and _matches(fit,anchor):
            return fit,confirmed,False
    return best[1],best[2],False


def _borrow(side, raw, alpha, prior, fit):
    # A channel cannot exceed 255 before the overlay. Repeated violations
    # give an independent local check even where ink interrupts one flank.
    d,t = side.d,side.t
    old = raw-255.*_transmission(d,alpha,*prior)
    new = raw-255.*_transmission(d,alpha,*fit)
    witness = (d>0.) & (d<2.1) & (old>4.) & (old-new>2.) & (abs(new)<old)
    samples = t[witness]
    if len(samples)<5:
        return
    lo = np.searchsorted(samples,t-3.)
    hi = np.searchsorted(samples,t+3.)
    span = samples[np.maximum(0,hi-1)]-samples[np.minimum(lo,len(samples)-1)]
    # Restrict any borrowing to supported highlights. Never extrapolate
    # across an entire short edge, even if several other sides agree.
    support = (hi-lo>=5) & (span>=2.5)
    return np.where(support,unit((raw/_transmission(d,alpha,*fit)-216.)/28.),0.)


def refine(frame, block, pixels, contour):
    alpha,params = block.opacity,block.edge_params
    anchors,observations = {},{}
    for side in contour.sides:
        k = side.index
        raw = frame.raw[side.y,side.x]
        good,base = _samples(side,raw,alpha)
        observations[k] = raw,good,base
        fit = _fit(side,raw,alpha,params[k],good,base)
        if fit is not None:
            anchors[k] = fit
    # No single side can relax the blur limit for the whole selection.
    agree = {k:f for k,f in anchors.items() if any(
        j!=k and _matches(f,g) for j,g in anchors.items())}
    verified,shared_fit = {},set()
    if len(anchors)==1:
        anchor = next(iter(anchors.values()))
        span = float(np.clip(min(s.length for s in contour.sides),18.,32.))
        for side in contour.sides:
            k = side.index
            if k in anchors:
                continue
            check = _confirm(side,observations[k],alpha,params[k],anchor,span)
            if check is not None:
                agree[k],verified[k],fixed = check
                if fixed:
                    shared_fit.add(k)
        if verified:
            agree.update(anchors)
    if len(agree)<2:
        audit.reason('initial','soft_support')
        return pixels
    shared = np.median([v for k,v in agree.items() if k not in shared_fit],axis=0)
    allowed = np.zeros_like(block.coverage,bool)
    allowed[frame.keep] = frame.writable(block.coverage)
    out = pixels
    counts = [0]*4
    borrowed = 0
    for side in contour.sides:
        k = side.index
        pos = side.y,side.x
        d,t = side.d,side.t
        raw,good,base = observations[k]
        prior = params[k]
        if k in agree:
            fit = agree[k]
            # Only adjust near a compatible pair of backing samples.
            support = t[verified.get(k,good)]
            span = np.searchsorted(support,t+2.)-np.searchsorted(support,t-2.)
            weight = unit((span-2.)/6.)
            expected = np.where(np.isfinite(base),base,255.)
            error = abs(raw-expected*_transmission(d,alpha,*fit))
            weight *= unit((42.-error)/22.)
        else:
            if verified or k in anchors or good.sum()>=28:
                continue
            fit = shared
            weight = _borrow(side,raw,alpha,prior,fit)
            if weight is None:
                continue
        # Correct the effective coverage before clipping. Subtract the old
        # prediction to retain the existing exposure and low-frequency pass.
        old = np.minimum(255.,raw/_transmission(d,alpha,*prior))
        new = np.minimum(255.,raw/_transmission(d,alpha,*fit))
        weight *= unit((side.end-1.4)/1.8)*unit((3.-abs(d))/.8)
        weight *= unit((old-88.)/60.)*unit((d+1.65)/.6)
        shift = np.clip(new-old,-24.,20.)*weight
        target = np.clip(pixels[pos]+shift,0.,255.)
        take = allowed[pos] & (np.rint(target)!=np.rint(pixels[pos]))
        if not take.any():
            continue
        if out is pixels:
            out = pixels.copy()
        out[side.y[take],side.x[take]] = target[take]
        counts[k] = int(take.sum())
        if k not in agree or k in shared_fit:
            borrowed += 1
    if any(counts):
        frame.report.update(soft_rim_pixels=sum(counts),soft_rim_counts=counts,
                            soft_rim_borrowed=borrowed,soft_rim_sigma=round(float(shared[1]),3))
        if verified:
            frame.report['soft_rim_confirmed'] = sum(bool(counts[k]) for k in verified)
    return out
