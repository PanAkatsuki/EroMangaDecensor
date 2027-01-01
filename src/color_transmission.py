"""Validate a direct RGB transmission model against local gradients on both sides."""
from dataclasses import dataclass

import numpy as np

import engine55
from color_samples import windows


@dataclass(frozen=True)
class Segment:
    side: int
    group: int
    background: np.ndarray
    observed: np.ndarray
    distance: np.ndarray
    coverage: np.ndarray


def _plane(x, rgb):
    # Normal and tangential slopes must both be identifiable. A single row
    # can estimate a constant, but extrapolating it to the edge is unsafe.
    if len(x)<12 or np.ptp(x[:,2])<1.4:
        return
    model,_,rank,_=np.linalg.lstsq(x,rgb,rcond=None)
    if rank<3 or np.max(abs(model[1:]))>6.:
        return
    residual=np.max(abs(x@model-rgb),axis=1)
    if np.percentile(residual,85)>2.8:
        return
    return model


def _segments(raw,contour):
    """Fit background and covered gradients without using the transition band."""
    result=[]
    for side in contour.sides:
        if side.length<20 or side.d.max()<4.4:
            continue
        # Keep one pixel past the last full eight-pixel interval.
        for group,sl in windows(side,8.,start=2.,tail=9.,limit=64):
            d=side.d[sl]
            center=2.+group*8.+4.
            x=np.column_stack((np.ones(len(d)),side.t[sl]-center,d))
            rgb=raw[side.y[sl],side.x[sl]]
            outside,inside=d< -2.65,d>2.65
            bg=_plane(x[outside],rgb[outside])
            if bg is None:
                continue
            covered=_plane(x[inside],rgb[inside])
            if covered is None or np.linalg.norm(bg[0]-covered[0])<35.:
                continue
            # Project only onto the observed change vector. An unrelated hue
            # change across the seam is not a valid mask measurement.
            near=abs(d)<2.1
            a,b=x[near]@bg,x[near]@covered
            step=a-b
            q=np.sum((a-rgb[near])*step,axis=1)/np.maximum(1.,np.sum(step*step,axis=1))
            error=np.max(abs(a-q[:,None]*step-rgb[near]),axis=1)
            valid=(error<5.)&(q>-.1)&(q<1.1)
            if valid.sum()<12 or valid.mean()<.70:
                continue
            result.append(Segment(side.index,int(group),bg[0],covered[0],d[near][valid],q[valid]))
        if len(result)>=256:
            break
    return result


def _fit(bg,fg):
    """A single transmission factor and three offsets, with outlier rejection."""
    if len(bg)<5:
        return
    w=np.ones(len(bg))
    for _ in range(5):
        a=np.average(bg,axis=0,weights=w)
        b=np.average(fg,axis=0,weights=w)
        centered=bg-a
        energy=(w[:,None]*centered**2).sum()
        if energy<15.**2*w.sum():
            return
        trans=(w[:,None]*centered*(fg-b)).sum()/energy
        bias=b-trans*a
        error=np.sqrt(np.mean((trans*bg+bias-fg)**2,axis=1))
        w=1./(1.+(error/3.)**2)
    if not .10<trans<.93 or w.sum()<.55*len(bg):
        return
    tint=bias/(1.-trans)
    if tint.min()< -6. or tint.max()>235.:
        return
    return float(1.-trans),np.clip(tint,0.,255.)


def _loss(bg,fg,alpha,ink):
    return np.sqrt(np.mean((bg+(ink-bg)*alpha-fg)**2,axis=1))


def measure(raw,contour,baseline,report):
    """Only change exposure if independent adjacent segments support it."""
    segments=_segments(raw,contour)
    report['color_gradient_samples']=len(segments)
    if len(segments)<10 or len({s.side for s in segments})<2:
        return baseline,()
    bg=np.stack([s.background for s in segments])
    fg=np.stack([s.observed for s in segments])
    # Alternate *retained* samples in contour order. Long edges are thinned
    # to 64 groups, so the physical group numbers can all have the same parity.
    even=np.arange(len(segments))%2==0
    validation=np.empty(len(bg))
    for train in (even,~even):
        fit=_fit(bg[train],fg[train])
        if fit is None:
            return baseline,()
        validation[~train]=_loss(bg[~train],fg[~train],*fit)
    valid=validation<4.
    if valid.sum()<max(8,.75*len(bg)):
        return baseline,()
    use=[s for s,ok in zip(segments,valid) if ok]
    if len({s.side for s in use})<2:
        return baseline,()
    report['color_gradient_valid']=len(use)
    report['color_gradient_error']=round(float(np.median(validation)),3)
    old=_loss(bg,fg,*baseline[:2])
    gain=np.median(np.minimum(old,20.)-validation)
    fit=_fit(bg[valid],fg[valid])
    # The comparison is in the attenuated source scale. A small systematic
    # gain there can still mean a large shift after inversion. Require most
    # held-out segments to prefer the candidate, not just a few bright ones.
    if (fit is not None and gain>.16 and np.mean(validation<old)>=.70
            and np.median(validation)<.81*np.median(old)):
        report['color_gradient_fit']=True
        return (*fit,len(use)),use
    return baseline,use


def _profile(segments,prior):
    """Fit the narrow transition independently of the two surface gradients."""
    if len(segments)<4:
        return
    d=np.concatenate([s.distance for s in segments])
    obs=np.concatenate([s.coverage for s in segments])
    hold=np.concatenate([np.repeat(i%2,len(s.distance)) for i,s in enumerate(segments)]).astype(bool)
    if min(hold.sum(),(~hold).sum())<24:
        return
    # A damped two-parameter update, fitted on alternating segments. Do not
    # fit extra width when the samples resolve just one partly covered row.
    z=d[~hold]
    q=obs[~hold]
    params=np.array(prior,dtype=float)
    for _ in range(5):
        shift,width=params
        arg=(z-shift)/width
        pred=engine55.cdf(arg)
        error=q-pred
        derivative=4.*pred*(1.-pred)*.39894228*(1.+.134145*arg**2)
        jac=-np.column_stack((derivative,derivative*arg))/width
        weighted=jac.T/(1.+(error/.12)**2)
        delta=np.linalg.solve(weighted@jac+.05*np.eye(2),weighted@error)
        params=np.clip(params+np.clip(delta,-.17,.17),[-1.2,.17],[1.2,1.1])
    def loss(par):
        residual=obs[hold]-engine55.cdf((d[hold]-par[0])/par[1])
        return np.mean(np.minimum(abs(residual),.15))
    old,new=loss(prior),loss(params)
    if new+.0015<old and new<.9*old and new<.03:
        return params


def align(mask,contour,segments,report,*,fits=None):
    """Recompute accepted sides from original measurements, never from a prior edit."""
    if fits is None:  # Compatibility for callers using the original four arguments.
        fits=report['color_fits']
    summary=[[round(a,3),round(b,3)] for a,b in fits]
    result=mask
    accepted=[]
    for i,(side,prior) in enumerate(zip(contour.sides,fits)):
        fit=_profile([s for s in segments if s.side==side.index],prior)
        if fit is None:
            continue
        if result is mask:
            result=mask.copy()
        shift,width=fit
        q=engine55.cdf((side.d-shift)/width)
        w=np.clip((side.end-1.25)/2.,0.,1.)
        pos=side.y,side.x
        # Replace the preceding fitted side rather than blending a second
        # time into it. Both estimates share the same fallback at corners.
        prior_shift,prior_width=prior
        prior_q=engine55.cdf((side.d-prior_shift)/prior_width)
        result[pos]=np.clip(mask[pos]+w*(q-prior_q),0.,1.)
        summary[i]=[round(float(v),4) for v in fit]
        accepted.append(side.index)
    if accepted:
        result[result<.001]=0.
        report['color_fits']=summary
        report['color_gradient_sides']=accepted
    return result
