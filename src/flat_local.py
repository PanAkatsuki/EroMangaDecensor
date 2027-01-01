"""Local paired-rim check for Flat intervals with an unreliable background fit."""
import numpy as np

from engine55 import SIGMA, cdf, unit
from flat_seam import _support


def _local(t,d,raw,base,now,valid,permit,opacity,grain,error):
    # Estimate the two shoulders separately. Do not choose a subset of one
    # shoulder based on how well it agrees with the opposite shoulder.
    outside=valid&(d< -2.15)
    inside=valid&(d>2.15)
    if min(outside.sum(),inside.sum())<8:
        return
    x,y=(np.median(base[m]) for m in (outside,inside))
    if min(x,y)<108. or abs(x-y)>15.:
        return
    close=abs(np.where(d<0.,x,y)-base)<=14.
    good=close&(outside|inside)
    ratios=[close[m].mean() for m in (outside,inside)]
    if min(ratios)<.35 or max(ratios)<.68:
        return
    # Recenter each cluster independently after trimming the highlights
    # and shadows. The first median can sit on the edge of the cluster.
    x,y=(np.median(base[good&m]) for m in (outside,inside))
    ref=np.where(d<0.,x,y)
    diff=ref-base
    # Trust a limited common bias, never use the fitted plane as a paint
    # target. Broad or inconsistent shoulders reduce the available gain.
    spread=np.median(abs(diff[good]))
    quality=(.55+.45*unit((min(ratios)-.35)/.45))/(1.+(error/49.)**2)
    quality*=unit((18.-abs(x-y))/10.)*unit((12.-spread)/6.)
    if quality<.12:
        return
    # Both lobes must occur on the input, at matching tangent positions.
    # This also rejects an isolated ink stroke darkened by inversion.
    # Measure the bright lobe against the brighter shoulder and the dark
    # one against the darker shoulder. Include non-voters in both medians
    # so noise on one side of a real highlight cannot authorize a pair.
    baseline=np.where(d<0.,max(x,y),min(x,y))
    excess=raw-baseline*(1.-opacity*cdf(d/SIGMA))
    front=valid&(d> -1.48)&(d<-.18)
    back=valid&(d>.10)&(d<1.82)
    if min(front.sum(),back.sum())<5:
        return
    rise=np.median(excess[front])
    dip=np.median(-excess[back])
    if (rise<max(1.65,1.25*grain,.48*spread) or dip<max(3.2,1.6*grain,.8*spread)
            or rise>2.*dip):
        return
    bright=front&(excess>max(1.8,1.2*grain,.46*spread))&(diff< -1.)&(diff> -26.)
    dark=back&(excess< -max(2.4,1.2*grain,.55*spread))&(diff>6.)&(diff<48.)
    if min(bright.sum(),dark.sum())<3:
        return
    paired=bright&(_support(t,dark,1.25)>0)
    if paired.sum()<3 or np.ptp(t[paired])<1.9:
        return
    # Require a repeated response locally. Do not bridge a gap in the
    # source, including an occluding stroke between two usable stretches.
    near=(_support(t,paired,2.35)>=2)&(_support(t,dark,2.35)>=3)
    near&=(_support(t,good&outside,3.25)>=3)&(_support(t,good&inside,3.25)>=2)
    use=near&permit&(bright|dark)&(diff*(ref-now)>0.)
    if not use.any():
        return
    # Peers at comparable normal distances put a ceiling on the change.
    # Never reset the whole local strip to a median, or reverse a prior pass.
    move=np.zeros_like(t)
    for band,limit in ((dark,24.),(bright,12.)):
        ids=np.flatnonzero(use&band)
        if not ids.size:
            continue
        peers=np.flatnonzero(band)
        agree=(abs(d[ids,None]-d[peers])<.58)&(abs(t[ids,None]-t[peers])<=3.2)
        n=agree.sum(axis=1)
        typical=np.sum(agree*abs(diff[peers]),axis=1)/np.maximum(n,1)
        trust=unit((1.65*typical+6.-abs(diff[ids]))/10.)*quality*(n>=3)
        size=np.minimum(abs(ref[ids]-now[ids]),abs(diff[ids]))
        amount=np.minimum(np.maximum(0.,size-.5),np.minimum(limit,typical))
        move[ids]=np.sign(diff[ids])*trust*amount
    if np.max(abs(move))>.5:
        return move


def refine(raw,base,final,opacity,contour,allowed,protected,report,retries):
    """Retry shorter sections only within a failed regular review window."""
    out=final
    checked=used=changed=0
    sides=set(report.get('flat_local_sides',()))
    grain=report.get('flat_noise_outside') or 0.
    for side in contour.sides:
        failed=retries.get(side.index)
        if not failed:
            continue
        t,d=side.t,side.d
        pos=side.y,side.x
        valid=contour.valid[pos]&~protected[pos]
        if contour.border_fixed is not None:
            valid&=~contour.border_fixed[pos]
        original=base[pos]
        current=final[pos]
        observed=raw[pos]
        permit=allowed[pos]&valid&(d> -1.48)&(d<1.82)
        permit&=np.rint(original)==np.rint(current)
        delta=np.zeros_like(t)
        weight=np.zeros_like(t)
        for sl,error in failed:
            segment=t[sl]
            start,end=segment[0],segment[-1]
            span=min(10.5,end-start)
            count=1+int(np.ceil((end-start-span)/3.))
            for mid in np.linspace(start+span*.5,end-span*.5,count):
                a,b=np.searchsorted(segment,[mid-span*.5-1e-6,mid+span*.5+1e-6])
                section=slice(sl.start+a,sl.start+b)
                if not permit[section].any():
                    continue
                checked+=1
                u=t[section]-mid
                move=_local(u,d[section],observed[section],original[section],current[section],
                            valid[section],permit[section],opacity,grain,error)
                if move is None:
                    continue
                used+=1
                w=unit(1.-abs(u)*1.4/span)*(move!=0.)
                delta[section]+=w*move
                weight[section]+=w
        proposal=np.clip(current+delta/np.maximum(weight,.4),0.,255.)
        # Never introduce an isolated fleck at a clipped or protected end.
        up=permit&(np.rint(proposal)>np.rint(current))
        down=permit&(np.rint(proposal)<np.rint(current))
        take=(up&(_support(t,up,2.2)>=2))|(down&(_support(t,down,2.2)>=2))
        if take.any():
            if out is final:
                out=final.copy()
            out[side.y[take],side.x[take]]=proposal[take]
            changed+=int(take.sum())
            sides.add(int(side.index))
    report['flat_local_sides']=sorted(sides)
    for name,value in (('checked',checked),('windows',used),('pixels',changed)):
        key='flat_local_'+name
        report[key]=report.get(key,0)+value
    return out
