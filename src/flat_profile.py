"""Estimate a shifted, blurred coverage boundary on smooth flat fills."""
import numpy as np
from engine55 import SIGMA, cdf, unit
from flat_seam import _background, _support


def _fit(t,d,raw,current,alpha):
    # Only raw, fully covered or uncovered shoulder samples estimate the
    # backing. The partially covered transition is held out of this fit.
    backing=_background(t,d,np.where(d<0.,raw,raw/(1.-alpha)))
    if backing is None:
        return
    pred,_,noise,good=backing
    if noise>8.:
        return
    outer=(d> -1.55)&(d<-.16)
    inner=(d>.48)&(d<1.66)
    if min(outer.sum(),inner.sum())<6:
        return
    # Ringing can resemble a sharper edge but a monotone coverage curve
    # cannot explain an undershoot beyond full attenuation. Leave it to
    # the narrow seam pass, even if a sharper fit improves the center.
    under=(1.-alpha)*pred-raw
    # On an axis-aligned edge only one of the two inner rows may carry
    # the dip. Check its support as well as the full strip's median.
    if (np.median(under[inner])>max(1.,.4*noise)
            or np.mean(under[inner]>max(1.5,.65*noise))>.30):
        return
    supported=(_support(t,good&(d<0),2.)>=4)&(_support(t,good&(d>0),2.)>=4)
    use=supported&(abs(d)<2.2)&(pred>90.)&(pred<262.)&(under<max(8.,2.*noise))
    if use.sum()<30 or np.ptp(t[use])<9.:
        return
    # Robust subpixel fit to raw intensity. Clipping outliers here stops
    # a dark crossing from moving the edge of the entire segment.
    x=d[use]
    base=pred[use]
    obs=raw[use]
    shift,width=0.,SIGMA
    for _ in range(5):
        z=(x-shift)/width
        err=obs-base*(1.-alpha*cdf(z))
        slope=base*alpha*np.exp(-.5*z*z)/((2.*np.pi)**.5*width)
        jac=np.stack((slope,slope*z),axis=1)
        weights=jac.T/(1.+(err/13.)**2)
        delta=np.linalg.solve(weights@jac+np.diag([360.,530.]),weights@err)
        shift=np.clip(shift+delta[0],-.55,.55)
        width=np.clip(width+delta[1],.26,1.18)
    if abs(shift)<.10 and abs(width-SIGMA)<.085:
        return
    transmission=1.-alpha*cdf((d-shift)/width)
    error=raw-pred*transmission
    # A sharper edge fits the central rows of a ringing profile. Check
    # the remaining bright and dark lobes in the adjacent rows.
    front=(d<-.94)&(d> -1.95)
    back=(d>.94)&(d<1.95)
    if (min(front.sum(),back.sum())>=6 and np.median(error[front])>1.1
            and np.median(error[back])< -1.1):
        return
    proposal=raw/transmission
    old=abs(current-pred)
    new=abs(proposal-pred)
    gain=np.minimum(old,28.)-np.minimum(new,28.)
    # Require improvement across both halves of this segment, not just
    # a concentrated patch. Reject profile fits leaving an appreciable bias.
    for half in (t<0,t>=0):
        keep=use&half&(abs(d)<1.55)
        if (keep.sum()<10 or np.median(new[keep])>max(4.,1.6*noise)
                or gain[keep].mean()<max(2.,.65*noise)
                or np.mean(gain[keep]>.9)<.42):
            return
    # Invert the fitted transmission without painting in the predicted
    # backing. Ink, shadows and any samples made worse keep the old value.
    trust=unit((max(13.,3.*noise)-new)/max(6.,1.5*noise))
    return np.where(use&(old>new+.5),trust*(proposal-current),0.)


def refine(raw,pixels,coverage,dist,opacity,contour,write,report):
    """Share the actual contour and ownership mask across both shape types."""
    out=pixels
    checked=accepted=count=0
    if contour is None or not .12<opacity<.86:
        return out
    for side in contour.sides:
        t,d=side.t,side.d
        if len(t)<95 or np.ptp(t)<11.:
            continue
        pos=side.y,side.x
        allowed=write[pos]&(coverage[pos]>0.)&(abs(dist[pos])<2.2)
        if not allowed.any():
            continue
        fixed=contour.border_fixed
        base=pixels[pos].astype(float)
        observed=raw[pos].astype(float)
        delta=np.zeros_like(t)
        weight=np.zeros_like(t)
        span=min(24.,np.ptp(t))
        centers=np.linspace(t[0]+span*.5,t[-1]-span*.5,1+int(np.ceil((np.ptp(t)-span)/9.)))
        for mid in centers:
            sl=slice(np.searchsorted(t,mid-.5*span),np.searchsorted(t,mid+.5*span,'right'))
            if not allowed[sl].any():
                continue
            checked+=1
            if fixed is not None and fixed[side.y[sl],side.x[sl]].any():
                continue
            move=_fit(t[sl]-mid,d[sl],observed[sl],base[sl],opacity)
            if move is None:
                continue
            w=unit(1.-abs(t[sl]-mid)*1.6/span)
            weight[sl]+=w
            delta[sl]+=move*w
            accepted+=1
        new=np.clip(base+delta/np.maximum(.35,weight),0.,255.)
        take=allowed&(np.rint(new)!=np.rint(base))
        if take.any():
            if out is pixels:
                out=pixels.copy()
            out[side.y[take],side.x[take]]=new[take]
            count+=int(take.sum())
    for key,value in (('checked',checked),('windows',accepted),('pixels',count)):
        name='flat_profile_'+key
        report[name]=report.get(name,0)+value
    return out
