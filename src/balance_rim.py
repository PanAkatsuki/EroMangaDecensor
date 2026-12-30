"""Signed edge balance using a verified grid or stable flanking tones.

Only the two flanks enter the local screen model. Estimate shared offsets
and contrast errors on the contour and its inner shoulder separately.
"""
import numpy as np
import pixel_trace as audit
import compact_rim
from local_screen import unit
from phase_rim import _model


def _response(err, wave, band, fold, noise):
    """Estimate a signed shift from both interleaved strips and both phases."""
    if band.sum()<12:
        return None
    pos=band & (wave>0.)
    neg=band & (wave<=0.)
    first,second=band&fold,band&~fold
    if min(pos.sum(),neg.sum(),first.sum(),second.sum())<4:
        return None
    level=err[band].mean()
    se=noise/np.sqrt(band.sum())
    sign=np.sign(level)
    groups=[err[m].mean() for m in (pos,neg,first,second)]
    if min(sign*np.asarray(groups))<max(.8,.24*abs(level)):
        return None
    # Do not introduce contrast unless both halves support the same change.
    slopes=[]
    for m in (first,second):
        x=wave[m]-wave[m].mean()
        slopes.append(x@err[m]/(x@x+len(x)*noise**2))
    gain=0.
    if slopes[0]*slopes[1]>0.:
        gain=np.clip(np.sign(slopes[0])*min(map(abs,slopes)),-.25,.25)
    return level,se,gain


def _window(side,values,grid,sl):
    x,y,t,d=(v[sl] for v in (side.x,side.y,side.t,side.d))
    a=values[sl]
    # Work on the actual edge coordinates, never sampling reflected padding.
    outside,inside=d< -1.55,d>2.45
    if min(inside.sum(),outside.sum())<16:
        return
    model=_model(x,y,t,d,a,grid)
    if model is None:
        return
    pred,err,scatter,coef=model
    tone=coef[0]+coef[1]*(t-t.mean())/max(np.ptp(t),1.)+coef[2]*d/5.
    wave=pred-tone
    noise=max(2.,scatter)
    if abs(coef[2])>32. or coef[0]<80. or noise>52.:
        return
    # Reject a grid that only fits one side, or an unrelated change in tone.
    for flank in (outside,inside):
        q=wave[flank]
        power=np.mean(q*q)
        if power<max(7.,.31*noise)**2:
            return
        if not .43<np.mean(q*(a-tone)[flank])/power<1.65:
            return
        if abs(np.median(err[flank]))>max(6.,.48*noise):
            return
    fold=(np.floor((t-t[0])/grid.period).astype(int)%2)==0
    safe=(pred>56.)&(a>45.)&(np.abs(err)<max(54.,3.6*noise))
    delta=np.clip(-err,-max(35.,1.9*noise),max(35.,1.9*noise))
    core=(d>=-.70)&(d<.77)&safe
    shoulder=(d>=1.05)&(d<2.10)&safe
    peak=_response(delta,wave,core,fold,noise)
    if peak is None:
        return
    level,se,gain=peak
    if abs(level)<max(5.,2.45*se) or abs(level)>48.:
        return
    # Both sides of the geometric boundary must show the same excursion.
    for m in (core&(d<0.),core&(d>=0.)):
        if m.sum()<4 or delta[m].mean()*np.sign(level)<.30*abs(level):
            return
    # A parallel stroke, a real step or a broad shadow must not be
    # mistaken for a bright/dark fringe. Require a reversal inside.
    if shoulder.sum()<10 or delta[shoulder].mean()*np.sign(level)>-max(1.,.07*abs(level)):
        return
    inner=_response(delta,wave,shoulder,fold,noise)
    inner_delta=0.
    if inner is not None:
        bias,uncertainty,contrast=inner
        if bias*level<0. and abs(bias)>max(2.,.9*uncertainty):
            inner_delta=np.clip(bias+contrast*wave,-12.,12.)*unit(abs(bias)/(2.*uncertainty))
    # Correct the measured bias, without copying dots into the edge.
    center=unit((.96-abs(d))/.48)
    tail=unit((.75-abs(d-1.65))/.47)
    primary=level+np.clip(gain*wave,-.4*abs(level),.4*abs(level))
    shift=np.clip(primary,-30.,30.)*center+inner_delta*tail
    protect=unit((a-42.)/46.)*unit((pred-48.)/38.)
    protect*=unit((max(55.,3.3*noise)-abs(err))/max(12.,noise))
    # Fade with decreasing support and near vertices. A correction may
    # approach the fitted tone, never reverse the sign of the residual.
    trust=.66+.30*unit((abs(level)/max(1.,se)-2.45)/2.)
    shift*=trust*protect*unit((side.end[sl]-1.25)/2.5)
    return np.sign(err)*np.minimum(abs(err),np.maximum(0.,-np.sign(err)*shift))


def _tone_window(side,values,sl):
    """A one-pixel reversal across the contour, without assuming a dot pitch."""
    d,t,v=side.d[sl],side.t[sl],values[sl]
    # Estimate the backing away from both the fringe and its first shoulder.
    # Reject ink, unrelated tones and dense texture before testing for a pair.
    flanks=[]
    for region in ((d>=-5.)&(d< -1.6),(d>=2.)&(d<5.)):
        a=v[region]
        if a.size<16 or np.ptp(t[region])<7.:
            return
        mid=np.median(a)
        dev=np.abs(a-mid)
        scatter=np.median(dev)
        if mid<95. or scatter>12. or (dev>25.).mean()>.18:
            return
        flanks.append((mid+np.clip(a-mid,-18.,18.).mean(),scatter))
    (outer,sa),(inner,sb)=flanks
    if abs(inner-outer)>10.:
        return
    noise=.5*(sa+sb)
    expected=outer+(inner-outer)*np.clip((d+3.3)/6.8,0.,1.)
    error=expected-v
    # A stroke can cross the boundary at an angle. Exclude its neighbours
    # from the observations as well as from the final correction.
    ink=(abs(d)<1.65)&(abs(error)>40.)
    safe=abs(error)<36.
    if ink.any():
        safe &= np.min(abs(t[:,None]-t[ink]),axis=1)>1.1
    bands=((d>=-1.)&(d<0.),(d>=0.)&(d<1.))
    middle=.5*(t[0]+t[-1])
    biases=[]
    for band in bands:
        use=band&safe
        if use.sum()<8 or use.sum()<.70*band.sum():
            return
        diff=error[use]
        level=.5*(np.median(diff)+diff.mean())
        if not max(3.5,.55*noise)<=abs(level)<=26.:
            return
        # Require the same direction along both halves of the edge. A
        # crossing or an isolated bright spot cannot justify an entire strip.
        for half in (use&(t<middle),use&(t>=middle)):
            if half.sum()<3 or np.sign(level)*error[half].mean()<.22*abs(level):
                return
        if np.mean(np.sign(level)*diff>1.)<.70:
            return
        biases.append(level)
    a,b=biases
    # Oblique low-contrast screens can run parallel to the contour. Require
    # the reversal to stand out from the scatter of the neighbouring rows.
    if a*b>=0. or abs(a-b)<max(9.,2.35*noise):
        return
    # Subtract a common bias from each row so the texture within the row
    # survives. Taper near corners and outliers, and never transfer pixels.
    bias=np.where(bands[0],a,b)
    protect=safe&(bands[0]|bands[1])
    strength=unit((side.end[sl]-1.25)/2.5)*unit((31.-abs(error-bias))/12.)
    strength*=unit((16.+np.sign(bias)*error)/12.)
    return .93*np.clip(bias,-17.,17.)*strength*protect


def refine(reference,pixels,active,contour,grid,report,write):
    out=pixels
    # Only borrow support for sides where no regular window can fit.
    if grid is None:
        extra,requested,tested,accepted={},0,0,0
    else:
        short=[s for s in contour.sides if compact_rim.short(s,grid.period)]
        extra,requested,tested,accepted=compact_rim.proposals(pixels,contour,grid,short)
    compact_pixels=compact_edges=up=down=0
    writable=False
    for side in contour.sides:
        t=side.t
        pos=side.y,side.x
        data=pixels[pos]
        allowed=(write[pos]>0.)&(active[pos]>0.)&(np.abs(reference[pos]-data)<.001)
        if grid is None:
            allowed&=(side.d>=-1.)&(side.d<1.)
        else:
            allowed&=(side.d> -1.15)&(side.d<2.55)
        if not np.any(allowed):
            continue
        writable=True
        compact=side.index in extra
        if compact:
            total,weight=extra[side.index],1.
        else:
            if grid is None:
                if np.ptp(t)<9.:
                    continue
                # Two half-windows, each with room for at least four pairs
                # even when some samples are lost to ink or a corner.
                width=min(np.ptp(t),18.)
            else:
                if compact_rim.short(side,grid.period):
                    continue
                width=min(np.ptp(t),np.clip(13.*grid.period,32.,56.))
            centers=np.linspace(t[0]+width/2.,t[-1]-width/2.,
                                1+int(np.ceil(2.*(np.ptp(t)-width)/width)))
            total,weight=np.zeros_like(t),np.zeros_like(t)
            for mid in centers:
                lo=np.searchsorted(t,mid-.5*width-1.e-6)
                hi=np.searchsorted(t,mid+.5*width+1.e-6)
                sl=slice(lo,hi)
                if not allowed[sl].any():
                    continue
                tested+=1
                step=_tone_window(side,data,sl) if grid is None else _window(side,data,grid,sl)
                taper=.10+.90*unit(1.-2.*np.abs(t[sl]-mid)/width)
                weight[sl]+=taper
                if step is not None:
                    total[sl]+=step*taper
                    accepted+=1
        target=np.clip(data+total/np.maximum(weight,1.e-6),0.,255.)
        delta=np.rint(target)-np.rint(data)
        change=allowed&(total!=0.)&(delta!=0.)
        if change.any():
            if compact:
                compact_edges+=1
                compact_pixels+=int(change.sum())
            if out is pixels:
                out=pixels.copy()
            out[side.y[change],side.x[change]]=target[change]
            up+=int((delta[change]>0.).sum())
            down+=int((delta[change]<0.).sum())
    trace=audit.active()
    if trace is not None:
        audit.facts(balance_writable=writable or trace.facts.get('balance_writable',False),
                    compact_requested=trace.facts.get('compact_requested',0)+requested,
                    compact_edges=trace.facts.get('compact_edges',0)+compact_edges,
                    balance_checked=trace.facts.get('balance_checked',0)+tested,
                    balance_accepted=trace.facts.get('balance_accepted',0)+accepted)
    if compact_pixels:
        report['compact_rim_pixels']=report.get('compact_rim_pixels',0)+compact_pixels
    if up+down:
        for key,n in [('balance_up',up),('balance_down',down),('balance_pixels',up+down)]:
            report[key]=report.get(key,0)+n
    return out
