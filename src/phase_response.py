"""Signed residuals on a verified halftone lattice, in native pixel coordinates."""
import numpy as np
from local_screen import unit

# Strong aligned texture supporting a real shadow or stroke, not a fringe.
_PROTECT = object()


def _estimate(err, wave, d, use, fold, noise):
    """Compare interleaved periods. Neither a single stroke nor a few dots vote."""
    if use.sum()<14:
        return
    levels=[]
    slopes=[]
    for group in (use & fold, use & ~fold):
        if group.sum()<6:
            return
        x,y=wave[group],err[group]
        level=np.median(y)
        y=np.clip(y-level,-2.*noise-4.,2.*noise+4.)
        levels.append(level+y.mean())
        # A sloping highlight can align with one row of dots. Compare dot
        # amplitudes only among samples at the same normal distance.
        row=np.floor((d[group]+1.5)*4.).astype(int)
        count=np.maximum(1,np.bincount(row))
        x=x-(np.bincount(row,weights=x)/count)[row]
        y=y-(np.bincount(row,weights=y)/count)[row]
        slopes.append((x@y)/(x@x+len(x)*4.))
    level=np.mean(levels)
    gain=0.
    if slopes[0]*slopes[1]>0.:
        gain=np.clip(np.sign(slopes[0])*min(abs(s) for s in slopes),-.38,.38)
    # The two groups of periods must support the same mean bias.
    sign=np.sign(level)
    if (min(sign*np.asarray(levels))<max(1.,.30*abs(level)) or
            np.mean(sign*err[use]>0.)<.62):
        level=0.
    # The smaller slope is a conservative amount to apply. It cannot prove
    # that the texture is unchanged when only one group has weak evidence.
    return level,gain,np.mean(slopes)


def _response(t,d,a,grid,fit):
    """Two separate shoulders around the contour. Fit from the flanks only."""
    pred,err,noise,coef=fit
    tone=coef[0]+coef[1]*(t-t.mean())/max(np.ptp(t),1.)+coef[2]*d/5.
    wave=pred-tone
    if noise>20. or abs(coef[2])>max(5.,min(14.,1.6*noise)) or coef[0]<74.:
        return
    # If clipping has flattened the peaks, the harmonic model underestimates
    # the bright phases and overestimates the dark ones. Keep the existing
    # high-contrast screen estimator in charge of those bands.
    reference=(d< -1.55)|(d>2.45)
    clipped=((a<36.)&(pred<64.))|((a>248.)&(pred>224.))
    if np.mean(clipped[reference])>.125:
        return
    # Ignore crossing ink rejected by the robust fit. Unexplained samples
    # may be a minority only, and both reference bands must remain populated.
    clear=(a>44.)&(abs(err)<max(42.,3.*noise))
    for region in (d< -1.55,d>2.45):
        flank=region&clear
        x=wave[flank]
        if len(x)<max(16,.65*region.sum()) or np.mean(x*x)<max(5.,.8*noise)**2:
            return
        if not .60<(x@(a-tone)[flank])/(x@x)<1.40:
            return
        if abs(np.median(err[flank]))>max(4.,noise*.60):
            return
    # A change extending into both flanks is usually a real tone boundary.
    near_out=err[(d>=-3.)&(d< -1.55)&clear]
    near_in=err[(d>2.45)&(d<4.)&clear]
    if (min(len(near_out),len(near_in))<8 or
            abs(np.median(near_out)-np.median(near_in))>max(4.,noise)):
        return
    # Compare like phases across several dots while ignoring ink and clipped highlights.
    safe=(a>52.)&(a<253.)&(pred>58.)&(pred<252.)&(abs(err)<max(40.,3.*noise))
    fold=(np.floor((t-t[0])/grid.period).astype(int)%2)==0
    outer=(d>=-1.45)&(d<-.05)
    inner=(d>=.10)&(d<1.60)
    tail=(d>=1.65)&(d<2.45)&safe
    if tail.sum()<8:
        return
    bands=[]
    for region in (outer,inner):
        use=region&safe
        if use.sum()<.65*region.sum():
            return
        stats=_estimate(err,wave,d,use,fold,noise)
        if stats is None:
            return
        bands.append(stats)
    (lo,go,_),(hi,gi,mean_gain)=bands
    threshold=max(3.,noise*.52)
    if max(abs(lo),abs(hi))>36.:
        return
    # Opposite biases indicate excess or insufficient antialiasing.
    # For a single band, require a change of dot amplitude as independent
    # evidence. An additive shadow or a light line is not a transmission error.
    pair=lo*hi<0. and min(abs(lo),abs(hi))>=max(threshold,.33*max(abs(lo),abs(hi)))
    strength=np.std(wave[inner&safe])
    contrast=(strength>=2.*noise and abs(hi)<=max(4.,abs(gi)*strength) and
              abs(gi)*strength>=max(3.,.50*noise) and
              abs(gi)>=.11 and abs(go)<.60*abs(gi))
    single=(abs(hi)>=max(6.,noise*.85) and hi*gi>0. and abs(gi)>=.06
            and abs(hi)>1.45*abs(lo) and abs(np.median(err[tail]))<.50*abs(hi))
    if not pair and not single and not contrast:
        center=err[(abs(d-.35)<.48)&safe]
        # A truncated inner flank cannot rule out an actual dark rim.
        if (d.max()>2.45+.65*grid.period and len(center)>=10 and
                strength>=max(10.,1.4*noise) and abs(mean_gain)<.055
                and np.median(center)>max(5.,noise)):
            return _PROTECT
        return
    if not pair:
        lo=go=0.
        if not single:
            hi=0.
    # Taper each signed estimate independently. Preserve the observed dot
    # phase, adjusting only the measured bias and consistent amplitude error.
    left=unit((d+1.5)/.75)*unit((.12-d)/.60)
    right=unit((d+.12)/.60)*unit((2.12-d)/1.08)
    target=left*(lo+go*wave)+right*(hi+gi*wave)
    step=np.sign(err)*np.minimum(abs(err),np.maximum(0.,np.sign(err)*target))
    protect=unit((a-48.)/48.)*unit((pred-52.)/46.)*unit((254.-a)/9.)
    protect*=unit((max(42.,3.2*noise)-abs(err))/15.)
    return np.clip(.91*step,-24.,24.)*protect*safe


def correct(prior, out, contour, grid, active, limit, previous, shifts, model, alpha):
    """Write signed corrections and mark protected samples for the dark-only fallback."""
    hits=up=down=0
    for side in contour.sides:
        t=side.t
        if len(t)<48 or np.ptp(t)<max(14.,4.*grid.period):
            continue
        pos=side.y,side.x
        # Keep the phase calculation on unmodified samples. Even a clipped
        # polygon tile may have useful reference pixels outside its write mask.
        allowed=active[pos]&~previous[pos]&(prior[pos]==out[pos])
        if limit is not None:
            allowed &= limit[pos]>0.
        offset=shifts[side.index][0] if shifts is not None else 0.
        d=side.d-offset
        allowed &= (d> -1.45)&(d<2.12)
        if not allowed.any():
            continue
        a=prior[pos]
        span=min(np.ptp(t),float(np.clip(8.*grid.period,24.,46.)))
        centers=np.linspace(t[0]+span/2.,t[-1]-span/2.,
                            1+int(np.ceil(2.5*(np.ptp(t)-span)/span)))
        total,weight=np.zeros_like(t),np.zeros_like(t)
        protected=np.zeros_like(t,dtype=bool)
        passed=0
        for mid in centers:
            lo,hi=np.searchsorted(t,(mid-span/2.,mid+span/2.))
            sl=slice(lo,hi)
            if not allowed[sl].any():
                continue
            fit=model(side.x[sl],side.y[sl],t[sl],d[sl],a[sl],grid)
            if fit is None:
                continue
            step=_response(t[sl],d[sl],a[sl],grid,fit)
            if step is None:
                continue
            if step is _PROTECT:
                protected[sl]=True
                continue
            blend=unit(1.-2.*abs(t[sl]-mid)/span)
            total[sl]+=blend*step
            weight[sl]+=blend
            passed+=1
        previous[side.y[protected],side.x[protected]]=True
        if not passed:
            continue
        step=total/np.maximum(.55,weight)
        step*=unit((side.end-1.5)/2.5)*unit(alpha/.24)*unit((1.-alpha)/.12)
        if limit is not None:
            step*=limit[pos]
        new=np.clip(a+step,0.,255.)
        take=allowed&(np.rint(new)!=np.rint(a))
        if take.any():
            coords=side.y[take],side.x[take]
            out[coords]=new[take]
            # A stronger lift may still win using the same original samples.
            # A signed darkening must never be reversed by the lift pass.
            previous[coords]=new[take]<a[take]
            up+=int(np.count_nonzero(take&(new>a)))
            down+=int(np.count_nonzero(take&(new<a)))
            hits+=passed
    return hits,up,down
