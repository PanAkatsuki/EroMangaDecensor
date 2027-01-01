"""Correct paired narrow undershoot and overshoot on smooth monochrome fills.

Work in signed distance to the actual contour, with positive distance inside.
Each window reads the same inverse. A crossing stroke or a single dark line
must not by itself authorize changes elsewhere along an edge.
"""
import numpy as np
import flat_short
from engine55 import SIGMA, cdf, unit


def _background(t,d,tone,minimum=9):
    return fit_background(t,d,tone,minimum)[0]


def fit_background(t,d,tone,minimum=9):
    """Return the reliable ramp or, for a rough window, its fit error."""
    outer=d<-2.15
    inner=d>2.45
    anchors=(inner|outer)&(tone>65.)
    if min((anchors&inner).sum(),(anchors&outer).sum())<minimum:
        return None,None
    x=np.stack((np.ones_like(t),t,d),axis=1)
    a=x[anchors]
    b=tone[anchors]
    # Start from the medians so black strokes have little leverage.
    mid=np.where(d[anchors]<0,np.median(tone[anchors&outer]),np.median(tone[anchors&inner]))
    weights=1./(1.+((b-mid)/12.)**2)
    for _ in range(3):
        wt=a.T*weights
        beta=np.linalg.solve(wt@a+np.diag([.001,1.,4.]),wt@b)
        err=b-a@beta
        noise=max(1.,1.48*np.median(abs(err)))
        weights=1./(1.+(err/(2.*noise+2.))**2)
    # A poor fit is not a reference for global corrections. Keep the
    # measured error for a separate, local check of the rejected interval.
    if noise>18.:
        return None,noise
    if beta[0]<95. or abs(beta[1])>3. or abs(beta[2])>4.6:
        return None,None
    pred=x@beta
    residual=pred-tone
    # For a step across the boundary, use two independent levels.
    # A flat step on its own should have zero residual on either side.
    if abs(beta[2])>1.:
        trend=t*beta[1]
        left=np.median((tone-trend)[outer&anchors])
        right=np.median((tone-trend)[inner&anchors])
        levels=trend+np.where(d<0.,left,right)
        offset=levels-tone
        if abs(beta[2])>2.7 or np.median(abs(offset[anchors]))<np.median(abs(err)):
            pred,residual=levels,offset
    good=abs(residual)<max(8.,2.5*noise)
    for flank in (outer,inner):
        if (good&flank).sum()<.64*flank.sum():
            return None,None
    return (pred,residual,noise,good&(inner|outer)),None


def _band(t,d,delta,select,threshold,span,*,halo=False):
    """Estimate the location, width and amplitude of a repeated normal peak."""
    use=select&(delta>=threshold)
    if use.sum()<max(4,(.30 if halo else .38)*span) or np.ptp(t[use])<.54*span:
        return
    center=np.median(d[use])
    radius=np.clip(2.6*np.median(abs(d[use]-center))+.32,.67,1.23)
    band=select&(abs(d-center)<radius)
    if (use&band).sum()<(.38 if halo else .49)*band.sum():
        return
    core=use&band
    if core.sum()<4 or np.ptp(t[core])<.54*span:
        return
    level=np.median(delta[core])
    if level>54. or np.median(abs(delta[core]-level))>(.64 if halo else .52)*level:
        return
    return center,radius,level,core


def _support(t,mask,reach):
    coords=t[mask]
    return np.searchsorted(coords,t+reach)-np.searchsorted(coords,t-reach)


def _measure(t,d,tone,raw,alpha,minimum=9):
    backing=_background(t,d,tone,minimum)
    if backing is None:
        return
    pred,delta,noise,good=backing
    span=np.ptp(t)
    # The inner dip must exceed the normal full-opacity attenuation.
    # Require a return to the background within the next few pixels.
    dark=(d>.08)&(d<2.12)&(tone>60.)&(delta<np.minimum(66.,.32*pred))
    dark &= raw < (1.-alpha)*pred-max(1.,.35*noise)
    dip=_band(t,d,delta,dark,max(7.,.80*noise),span)
    if dip is None:
        return
    center,radius,level,core=dip
    if not .25<=center<=1.78 or level<max(10.,1.23*noise):
        return
    bright=(d> -1.72)&(d<.10)&(delta> -38.)
    peak=_band(t,d,-delta,bright,max(2.,.39*noise),span,halo=True)
    if peak is None:
        return
    pos,width,rise,halo=peak
    if pos>-.08 or rise>level*1.95 or center-pos<.57:
        return
    # Test the signed signal over the *entire* strip, including samples
    # excluded from the peak search. This avoids selecting random outliers
    # on a noisy fill, or strokes that happen to meet a few bright pixels.
    a=(abs(d-center)<.66)
    b=(abs(d-pos)<.68)
    if (min(a.sum(),b.sum())<4 or np.median(delta[a])<max(6.,.91*noise) or
            np.median(-delta[b])<max(1.35,.24*noise)):
        return
    # Inversion itself can create a bright fringe around real line art.
    # Confirm the outer peak independently against the raw soft transition.
    front=(d<-.24)&(d> -1.48)
    if front.sum()<5:
        return
    observed=raw[front]-pred[front]*(1.-alpha*cdf(d[front]/SIGMA))
    if np.median(observed)<max(3.,.32*noise,.24*(1.-alpha)*level) or np.mean(observed>2.)<.50:
        return
    # Both peaks and both shoulders must be local. Never bridge a line
    # that interrupted the measurements in the middle of this window.
    support=(_support(t,core,2.8)>=2)&(_support(t,halo,3.25)>=1)
    # Stop at a local termination even if the rest of the window passed.
    support &= (t>=t[core][0]-.30)&(t<=t[core][-1]+.30)
    support &= (_support(t,good&(d<0),1.85)>=3)&(_support(t,good&(d>0),1.85)>=3)
    strength=unit((pred-85.)/45.)*unit((tone-58.)/45.)*support
    max_dip=np.minimum(67.,1.85*level+10.)
    strength*=unit((max_dip-delta)/10.)*unit((delta+1.8*rise+9.)/7.)
    inner=unit((radius+.58-abs(d-center))/.66)
    outer=unit((width+.47-abs(d-pos))/.55)
    limit=np.where(delta>0,inner,outer)
    # Keep small natural fluctuations rather than replacing a strip with a plane.
    mag=np.maximum(0.,abs(delta)-min(2.,.20*noise))
    # Subtract a common bias on textured shoulders. Driving every sample
    # to the local plane would erase the normal fluctuations between them.
    rough=unit((noise-3.)/8.)
    bias=np.where(delta>0,level,rise)
    mag=np.minimum(mag, (1.-.70*rough)*mag+.70*rough*bias*.83)
    return np.sign(delta)*mag*strength*limit*.985


def correct(raw,pixels,contour,alpha,report,write,*,short=None):
    out=pixels
    if contour is None or not .12<alpha<.86:
        return out
    checked=used=up=down=0
    sides=set(report.get('flat_seam_sides',()))
    for side in contour.sides:
        source=flat_short.select(side,short)
        if source is None:
            continue
        t,d=source.t,source.d
        pos=source.y,source.x
        allowed=write[pos]&(d> -1.7)&(d<2.35)
        if not allowed.any():
            continue
        fixed=contour.border_fixed
        base=pixels[pos].astype(float)
        observed=raw[pos].astype(float)
        delta=np.zeros_like(t)
        weight=np.zeros_like(t)
        span=min(18.,np.ptp(t))
        centers=np.linspace(t[0]+span*.5,t[-1]-span*.5,1+int(np.ceil((np.ptp(t)-span)/6.)))
        for mid in centers:
            lo=np.searchsorted(t,mid-.5*span)
            hi=np.searchsorted(t,mid+.5*span,side='right')
            sl=slice(lo,hi)
            if not allowed[sl].any():
                continue
            checked+=1
            if fixed is not None and fixed[source.y[sl],source.x[sl]].any():
                continue
            move=_measure(t[sl]-mid,d[sl],base[sl],observed[sl],alpha,getattr(source,'anchors',9))
            if move is None:
                continue
            w=unit(1.-abs(t[sl]-mid)*1.65/span)
            delta[sl]+=w*move
            weight[sl]+=w
            used+=1
        new=np.clip(base+delta/np.maximum(.30,weight),0.,255.)
        diff=np.rint(new)-np.rint(base)
        take=allowed&(diff!=0)
        if not take.any():
            continue
        if out is pixels:
            out=pixels.copy()
        out[source.y[take],source.x[take]]=new[take]
        up+=int((diff[take]>0).sum())
        down+=int((diff[take]<0).sum())
        sides.add(side.index)
    for key,value in [('checked',checked),('windows',used),('pixels',up+down),
                      ('lightened',up),('darkened',down)]:
        name='flat_seam_'+key
        report[name]=report.get(name,0)+value
    report['flat_seam_sides']=sorted(sides)
    return out
