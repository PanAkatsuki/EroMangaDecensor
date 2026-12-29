"""Repair short residual dark bands using only the two flanking tones."""
import numpy as np
import pixel_trace as audit


def _backing(t, values, use):
    if use.sum()<5 or np.ptp(t[use])<3.:
        return None
    a=values[use]
    level=np.median(a)
    error=np.abs(a-level)
    if level<85. or np.median(error)>4.5 or (error>10.).mean()>.22:
        return None
    return level


def _side(side,values,allowed):
    t,d=side.t,side.d
    gain=np.zeros_like(d)
    stable=accepted=0
    rim=(d>=-.6)&(d<=1.6)
    if not np.any(rim&allowed):
        return gain,stable,accepted
    # Tangential support is measured in image pixels along the true side.
    # Sample the backing beyond the antialiasing fringe on both sides.
    centers=np.arange(np.ceil(t[0]+1.5),t[-1]-1.,1.5)
    for lo,hi in zip(np.searchsorted(t,centers-3.4),np.searchsorted(t,centers+3.4)):
        sl=slice(lo,hi)
        if not np.any(allowed[sl]&rim[sl]):
            continue
        u,z,v=t[sl],d[sl],values[sl]
        outer=(z>=-3.9)&(z<=-1.6)
        inner=(z>=1.7)&(z<=3.7)
        outside=_backing(u,v,outer)
        if outside is None:
            continue
        inside=_backing(u,v,inner)
        if inside is None or abs(inside-outside)>10.:
            continue
        # A corner or a cropped sliver must have *overlapping* references.
        left=max(u[outer].min(),u[inner].min())
        right=min(u[outer].max(),u[inner].max())
        if right-left<3.:
            continue
        stable+=1
        predicted=outside+(inside-outside)*(z+2.75)/5.45
        loss=predicted-v
        near=rim[sl]&(u>=left-.8)&(u<=right+.8)
        # Avoid transferring a contrast step, crossing stroke or wide shadow.
        ink=(abs(loss)>31.)&(z>=-1.6)&(z<1.7)
        if ink.any():
            near &= np.min(abs(u[:,None]-u[ink]),axis=1)>1.05
        band=near&(loss>=4.)&(loss<=30.)
        if band.sum()<4 or np.ptp(u[band])<3.:
            continue
        bins=np.floor(u[band]-left+.5).astype(int)
        if np.unique(bins).size<4 or np.max(np.diff(u[band]))>2.1:
            continue
        # A thin parallel stroke can have the same peak as a seam. Require
        # either a broad trough or a matching, brighter outer fringe.
        peak=np.percentile(loss[band],80)
        # Compare the trough with actual backing variation so unresolved
        # screen dots and compression noise cannot stand in for a seam.
        scatter=np.mean(np.minimum(12.,np.abs(loss[inner|outer])))
        if peak<max(5.,4.15*scatter):
            continue
        span=np.ptp(u[band])+1.
        # On a genuine shadow the trough often straddles the contour.
        # Require a distinct inward displacement unless the bright outer
        # fringe supplies independent evidence of an inversion error.
        center=np.average(z[band],weights=loss[band])
        if center<.65:
            continue
        wide=(center>.82 and peak>=13. and
              np.minimum(loss[band],peak).sum()>=1.22*span*peak
              and (band&(z<.45)).sum()>=2 and (band&(z>=.45)).sum()>=2)
        fringe=(z>=-1.6)&(z<-.6)
        # Reject continuing shade on the outer shoulder and strong overshoot
        # at the contour itself, which indicates an unstable inverse.
        edge=near&(z<.45)
        if not fringe.any() or np.median(loss[fringe])>max(2.,.15*peak):
            continue
        if not edge.any() or np.median(loss[edge])<-.4*peak:
            continue
        bright=fringe&(v>=outside+2.)&(v<=outside+12.)
        if not wide and not (bright.sum()>=3 and bright.sum()>=.65*fringe.sum()
                            and np.ptp(u[bright])>=2. and (band&(z>.45)).sum()>=3):
            continue
        # A broad gradient darkens the shoulders as well as the center.
        shoulder=((z>=-1.55)&(z<-.6))|((z>1.6)&(z<2.35))
        if not shoulder.any() or np.median(loss[shoulder])>max(2.,peak*.28):
            continue
        accepted+=1
        lift=np.minimum(np.clip(loss*.8,0.,13.),peak)
        use=allowed[sl]&near&(loss>=2.5)&(loss<=30.)
        # Overlapping windows vote for one lift. Never sum corrections.
        gain[sl]=np.maximum(gain[sl],np.where(use,lift,0.))
    return gain,stable,accepted


def refine(reference,pixels,coverage,contour,report,write=None):
    out=pixels
    stable=accepted=count=0
    for side in contour.sides:
        pos=side.y,side.x
        values=pixels[pos]
        allowed=(coverage[pos]>0.)&(abs(reference[pos]-values)<.001)
        if write is not None:
            allowed &= write[pos]>0.
        gain,checked,passed=_side(side,values,allowed)
        stable+=checked
        accepted+=passed
        if not passed:
            continue
        target=np.minimum(255.,values+gain)
        changed=np.rint(target)!=np.rint(values)
        if changed.any():
            if out is pixels:
                out=pixels.copy()
            out[side.y[changed],side.x[changed]]=target[changed]
            count+=int(changed.sum())
    trace=audit.active()
    if trace is not None:
        audit.facts(tone_stable=trace.facts.get('tone_stable',0)+stable,
                    tone_accepted=trace.facts.get('tone_accepted',0)+accepted)
    if count:
        report['tone_rim_pixels']=report.get('tone_rim_pixels',0)+count
    return out
