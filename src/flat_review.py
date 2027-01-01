"""Recheck Flat rims along the measured contour, including subpixel transitions."""
import numpy as np
import flat_short
from engine55 import SIGMA, cdf, unit
from flat_seam import fit_background, _support


def _shoulders(d,values):
    # When the joint plane fails on a textured area, trust two nearby
    # shoulders only if both have a compact majority at a similar level.
    outer=(d< -2.12)
    inner=(d>2.36)
    anchors=outer|inner
    if min(outer.sum(),inner.sum())<8:
        return
    q=np.array([np.median(values[mask]) for mask in (outer,inner)])
    if min(q)<118 or abs(q[0]-q[1])>24:
        return
    ref=np.interp(d,[np.median(d[outer]),np.median(d[inner])],q)
    err=ref-values
    dev=np.array([np.median(abs(err[mask])) for mask in (outer,inner)])
    if dev.max()>17. or dev.min()>10.:
        return
    good=anchors&(abs(err)<np.clip(np.where(outer,dev[0],dev[1])*2.9,8.,29.))
    if any(good[m].mean()<.58 for m in (inner,outer)):
        return
    return ref,err,max(2.,float(np.mean(dev)*1.3)),good


def _bias(t,d,src,current,raw,alpha,confirmed,grain,fit):
    if fit is None and confirmed:
        fit=_shoulders(d,current)
    if fit is None:
        return
    pred,left,noise,good=fit
    original=pred-src
    # Confirm the pair on the *input*, even when the first correction
    # removed one lobe already. A lone parallel pen stroke is insufficient.
    front=(d> -1.58)&(d<-.22)
    back=(d>.34)&(d<1.91)
    if min(front.sum(),back.sum())<6:
        return
    excess=raw-pred*(1.-alpha*cdf(d/SIGMA))
    dark=back&(excess< -max(1.65,.43*noise))&(original>max(3.,.70*noise))&(original<62.)
    bright=front&(excess>max(.56,.36*noise))&(original<8.)&(original> -39.)
    if not confirmed:
        # Without prior support require the raw excess to dominate local
        # noise on BOTH halves. Never use intensity from inversion here.
        band=(d> -1.40)&(d<-.28)
        floor=max(.68,.94*noise,1.04*grain)
        for half in (t<0.,t>=0.):
            z=excess[band&half]
            if len(z)<3 or np.median(z)<floor or np.mean(z>.5*floor)<.61:
                return
    if (dark.sum()<max(3,.24*back.sum()) or bright.sum()<max(3,.24*front.sum())
            or min(np.ptp(t[dark]),np.ptp(t[bright]))<np.ptp(t)*.39):
        return
    if np.median(original[dark])<max(3.6,1.14*noise):
        return
    # Evaluate both peaks including the samples that did not vote. Weak
    # outer ripples are credible on clean stock, but not on rough paper.
    da=abs(d-np.median(d[dark]))
    db=abs(d-np.median(d[bright]))
    a=da<=max(.41,np.min(da[dark])+.01)
    b=db<=max(.49,np.min(db[bright])+.01)
    if (np.median(original[a])<max(2.2,.74*noise) or
            np.median(excess[b])<max(.67,.37*noise)):
        return
    ok=(_support(t,good&(d<0),2.15)>=3)&(_support(t,good&(d>0),2.15)>=3)
    ok &= (_support(t,dark,3.)>=2)&(_support(t,bright,3.)>=1)
    # Learn the signed response along the normal. Use overlapping supports
    # instead of a fixed pair of bands with a blind spot at the contour.
    target=(d> -1.75)&(d<2.26)&(current>60.)&(abs(original)<64.)
    i=np.flatnonzero(target)
    j=np.flatnonzero(target&ok&(original*left>0.)&(abs(left)>.65))
    if len(j)==0:
        return
    same=abs(d[j,None]-d[i])<.36
    agree=same&(original[i]*np.sign(left[j,None])>max(1.,noise*.45))
    enough=(agree.sum(axis=1)>=np.maximum(3,.54*same.sum(axis=1)))
    if not enough.any():
        return
    j=j[enough]
    agree=agree[enough]
    # Use the common pre-correction amplitude as a ceiling, allowing a
    # missed stretch to recover even when its neighbors are already clean.
    typical=np.nanmedian(np.where(agree,abs(original[i]),np.nan),axis=1)
    value=abs(left[j])
    trust=unit((current[j]-60.)/60.)*unit((pred[j]-83.)/52.)
    trust*=unit((typical*1.8+8.-value)/8.)
    fade=unit((2.32-d[j])/.44)*unit((d[j]+1.86)/.38)
    budget=np.minimum(typical*1.35+2.,np.where(left[j]>0,39.,26.))
    mag=np.minimum(np.minimum(value,abs(original[j])),budget)
    move=np.zeros_like(left)
    move[j]=np.sign(left[j])*np.maximum(0.,mag-.24*noise)*trust*fade*.975
    if np.max(abs(move))>.5:
        return move


def _bridge(t,d,src,now,raw,alpha,proposed,permit,*,short=False):
    """Compare the side estimate with two local shoulders at each position.

    A long window can miss the last few pixels or span a real change of tone.
    Only use this check on independently confirmed sides, never on a lone
    dark line. Work from the unmodified samples for both estimates.
    """
    if np.ptp(t)<8.:
        if not short:
            return proposed,0,0
        # A single centered window, only after local ringing was confirmed.
        mids=np.array([.5*(t[0]+t[-1])])
    else:
        mids=np.linspace(t[0]+3.9,t[-1]-3.9,1+int(np.ceil((np.ptp(t)-7.8)/2.5)))
    offsets=np.searchsorted(t,mids-4.75)
    stops=np.searchsorted(t,mids+4.75,'right')
    size=stops-offsets
    ids=offsets[:,None]+np.arange(size.max())
    valid=ids<stops[:,None]
    ids=np.minimum(ids,len(t)-1)
    candidates=np.any(valid&permit[ids],axis=1,keepdims=True)
    count=int(candidates.sum())
    z=d[ids]
    u=t[ids]-mids[:,None]
    tone=now[ids]
    before=src[ids]
    def quant(a,mask):
        # Median of valid rows, including exact ties in axis-aligned boxes.
        n=mask.sum(axis=1,keepdims=True)
        a=np.sort(np.where(mask,a,np.inf),axis=1)
        k=np.maximum(1,n)
        v=np.take_along_axis(a,((k-1)//2),axis=1)+np.take_along_axis(a,k//2,axis=1)
        return np.where(n>0,.5*v,0.)
    outside=valid&(z< -2.15)
    inside=valid&(z>2.38)
    x=quant(tone,outside)
    y=quant(tone,inside)
    lo=quant(abs(tone-x),outside)
    hi=quant(abs(tone-y),inside)
    # Two clear, separated plateaus imply a real change of material.
    # Retain the independent levels from the long-window fit in that case.
    separated=abs(x-y)>np.maximum(9.,2.7*(lo+hi))
    use=candidates&(np.minimum(x,y)>109.)&~separated&(abs(x-y)<33.)
    use&=(np.maximum(lo,hi)<23.)&(lo+hi<32.)
    use&=(outside.sum(1,keepdims=True)>=7)&(inside.sum(1,keepdims=True)>=6)
    if not use.any():
        return proposed,count,0
    # Preserve the slope when the background varies across the strip.
    anchor=quant(z,outside)
    ramp=np.clip((z-anchor)/np.maximum(quant(z,inside)-anchor,4.),0.,1.)
    estimate=x+(y-x)*ramp
    old=estimate-before
    front=valid&(z> -1.52)&(z<-.18)
    back=valid&(z>.32)&(z<1.86)
    excess=raw[ids]-estimate*(1.-alpha*cdf(z/SIGMA))
    lift=quant(excess,front)
    drop=quant(-excess,back)
    dip=quant(old,back)
    peak=quant(-old,front)
    # All four comparisons use signed measurements. The restored pixels
    # alone cannot prove a shadow or a highlight belongs to the mask.
    use&=(front.sum(1,keepdims=True)>=4)&(back.sum(1,keepdims=True)>=5)
    # If the strongest peak is close to the boundary, one lobe can be
    # shallow. Require the opposite peak to be prominent in the source.
    use&=(lift>1.45)&(drop>1.4)&(dip>2.)&(dip<48.)&(peak> -4.)&(peak<35.)
    use&=((dip>4.)|((lift>9.)&(peak>8.)))
    use&=(peak+dip>10.)&(lift+drop>6.)
    if not use.any():
        return proposed,count,0
    valid&=use&(z> -1.7)&(z<2.23)
    # Follow the local polarity, including offsets near d=0. Separate
    # limits avoid extending a strong inner correction into a weak halo.
    high=np.clip(1.55*dip+11.,16.,55.)
    low=np.clip(1.65*peak+15.,15.,40.)
    consistent=((old>0)&(z>-.46))|((old<0)&(z<.58))
    allowance=np.where(old>0,high,low)
    trust=unit((allowance+8.-abs(old))/12.)*unit((tone-85.)/55.)
    trust*=unit((2.3-z)/.48)*unit((z+1.8)/.35)
    trust*=unit((24.-abs(x-y)*.35-(hi+lo)*.30)/12.)
    w=valid*consistent*unit(1.-abs(u)/5.8)
    correction=estimate-tone
    # Limit the correction to a true remnant; no second pass on a line
    # whose tone already agrees with both shoulders.
    want=np.sign(old)*np.minimum(abs(old),np.maximum(0.,correction*np.sign(old)-.35))
    want=np.clip(want,-27.,39.)
    proposal=proposed[ids]+(want-proposed[ids])*trust
    total=np.bincount(ids.ravel(),(w*proposal).ravel(),minlength=len(t))
    weight=np.bincount(ids.ravel(),w.ravel(),minlength=len(t))
    mix=unit(weight/.41)*.92
    return (1.-mix)*proposed+mix*total/np.maximum(weight,.01),count,int(use.sum())


def refine(raw,base,final,alpha,contour,allowed,report,*,short=None,retries=None):
    out=final
    checked=used=changed=0
    if contour is None or not .12<alpha<.86:
        return out
    sides=set(report.get('flat_review_sides',()))
    for side in contour.sides:
        confirmed=side.index in report.get('flat_seam_sides',())
        source=flat_short.select(side,short,review=True)
        if source is None:
            continue
        augmented=source is not side
        t,d=source.t,source.d
        pos=source.y,source.x
        permit=allowed[pos]&(d> -1.75)&(d<2.26)
        if not permit.any():
            continue
        grain=report.get('flat_noise_outside') or 0.
        original=base[pos]
        now=final[pos]
        observed=raw[pos]
        delta=np.zeros_like(t)
        weight=np.zeros_like(t)
        span=min(15.,np.ptp(t))
        count=1+int(np.ceil((np.ptp(t)-span)/5.))
        for mid in np.linspace(t[0]+span*.5,t[-1]-span*.5,count):
            sl=slice(np.searchsorted(t,mid-span*.5-1e-6),np.searchsorted(t,mid+span*.5+1e-6,'right'))
            if not permit[sl].any():
                continue
            checked+=1
            u=t[sl]-mid
            fit,error=fit_background(u,d[sl],now[sl],getattr(source,'anchors',9))
            if (retries is not None and fit is None and error is not None
                    and not augmented and not confirmed):
                retries.setdefault(side.index,[]).append((sl,error))
            move=_bias(u,d[sl],original[sl],now[sl],observed[sl],alpha,confirmed,grain,fit)
            if move is None:
                continue
            w=unit(1.-1.45*abs(t[sl]-mid)/span)
            delta[sl]+=move*w
            weight[sl]+=w
            used+=1
        proposed=delta/np.maximum(weight,.33)
        if confirmed:
            proposed,n,k=_bridge(t,d,original,now,observed,alpha,proposed,permit,short=augmented)
            checked+=n
            used+=k
        new=np.clip(now+proposed,0.,255.)
        take=permit&(np.rint(new)!=np.rint(now))
        if take.any():
            if out is final:
                out=final.copy()
            out[source.y[take],source.x[take]]=new[take]
            changed+=int(take.sum())
            sides.add(side.index)
    report['flat_review_sides']=sorted(sides)
    for suffix,value in (('checked',checked),('windows',used),('pixels',changed)):
        key='flat_review_'+suffix
        report[key]=report.get(key,0)+value
    return out
