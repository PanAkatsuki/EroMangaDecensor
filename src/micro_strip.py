"""Very short strips with a measured lattice and no deep interior samples."""
import numpy as np

import pixel_trace as audit
import thin_strip
from local_screen import unit


def eligible(frame):
    short,long = sorted(frame.bar[3:])
    grid = frame.grid
    if grid is None or not 3.5<=short<6.5 or long<max(2.*short,4.*grid.period):
        return False
    # A single pair of flank fits cannot represent a long, varying strip.
    if long>min(64.,14.*grid.period):
        return False
    # Let existing strip verification own boxes with a usable deep sample.
    return (short>=1.1*grid.period and thin_strip.phase_budget((short,long),grid.period) is None
            and grid.votes>=max(5,.32*grid.windows) and not frame.report.get('page_screen_peers'))


def _waves(x,y,grid):
    phase = np.column_stack([2.*np.pi*(a*x+b*y) for a,b in grid.waves])
    return np.column_stack((np.cos(phase),np.sin(phase)))


def _measure(values,u,v,waves,area):
    """Fit two complex amplitudes independently of a local brightness slope."""
    if area.sum()<16:
        return
    def center(a):
        a=a[area]
        return (a-a.mean())/max(1.,np.ptp(a))
    design=np.column_stack((np.ones(area.sum()),center(u),center(v),waves[area]))
    z=values[area].astype(float)
    weights=np.ones(len(z))
    for _ in range(3):
        coef,_,_,sv=np.linalg.lstsq(design*weights[:,None],z*weights,rcond=None)
        if sv[-1]<.07*sv[0]:
            return
        error=z-design@coef
        scatter=1.4826*np.median(np.abs(error-np.median(error)))
        weights=np.minimum(1.,max(4.,1.65*scatter)/np.maximum(abs(error),1.e-5))
    carrier=coef[3:5]+1j*coef[5:]
    amp=np.abs(carrier)
    noise=max(1.,np.sqrt(np.mean(np.minimum(error**2,max(6.,3.*scatter)**2))))
    snr=min(amp)*np.sqrt((len(z)-7)*.5)/noise
    if min(amp)<max(3.,.40*max(amp)):
        return
    return carrier,float(snr)


def _reference(values,u,v,waves,areas,core,length):
    matches=[_measure(values,u,v,waves,a) for a in (*areas,core,core&(u<length/2.),core&(u>=length/2.))]
    if any(m is None for m in matches):
        return
    first,second,inner,left,right=[m[0] for m in matches]
    outer=(first+second)/2.
    if min(abs(outer))<3.:
        return
    error=[np.max(abs(np.angle(s/outer,deg=True))) for s in (first,second,inner,left,right)]
    ratio=abs(np.asarray((first,second,inner,left,right))/outer)
    snr=[m[1] for m in matches]
    audit.facts(micro_check=(min(snr),float(max(error))))
    if (min(snr[:3])<2.5 or min(snr[3:])<1.8 or max(error[:2])>20.
            or error[2]>32. or max(error[3:])>42. or ratio.min()<.45 or ratio.max()>1.65):
        return
    # Pool only verified phases. Never copy an exterior pixel into the strip.
    wave=.60*outer+.40*inner
    return waves@np.r_[wave.real,wave.imag]


def _tone(flat,areas,core,u,v,width,length):
    """Check nearby paper on both sides and in both halves before lifting."""
    levels=[]
    for area,dist in zip(areas,(-v,v-width)):
        near=area&(dist<3.1)
        for half in (u<length/2.,u>=length/2.):
            samples=flat[near&half]
            if len(samples)<7 or np.percentile(samples,85)-np.percentile(samples,15)>22.:
                return
            levels.append(np.median(samples))
    if np.ptp(levels)>11.:
        return
    target=float(np.median(levels))
    loss=target-flat
    floor=float(np.median(loss[core]))
    if not 4.<floor<min(36.,.19*target):
        return
    # Reject a line that covers only one row or crosses at one end.
    for part in (u<length/2.,u>=length/2.,v<width/2.,v>=width/2.):
        local=loss[core&part]
        if len(local)<6 or np.mean(local>floor*.3)<.60 or np.median(local)<floor*.4:
            return
    return target,floor


def refine(frame,reference,pixels,active):
    """Use both flanks in place of unavailable deep rows. Never expand a mask."""
    from engine55 import geometry
    grid=frame.grid
    bar=frame.bar
    length,width=sorted(bar[3:],reverse=True)
    axes=geometry(pixels.shape,bar)[0]
    along,across=(axes[3],axes[0]) if bar[3]>=bar[4] else (axes[0],axes[3])
    d=np.minimum.reduce(axes)
    valid=np.zeros(pixels.shape,bool)
    valid[frame.keep]=True
    # Keep reflected padding and the corners out of the estimates.
    near=1.35+np.clip(grid.period,2.7,4.5)
    y,x=np.nonzero(valid&(d> -near)&(along>0.)&(along<length))
    u,v,depth=along[y,x],across[y,x],d[y,x]
    coverage=active[y,x]
    values=reference[y,x].astype(float)
    zone=(u>1.)&(u<length-1.)&(coverage<.01)
    sides=(zone&(v< -1.35),zone&(v>width+1.35))
    core=(depth>.8)&(coverage>.83)
    audit.facts(micro_samples=tuple(int(q.sum()) for q in (*sides,core)))
    if min(s.sum() for s in sides)<26 or core.sum()<34:
        audit.reason('strip','micro_short')
        return pixels
    waves=_waves(x,y,grid)
    signal=_reference(values,u,v,waves,sides,core,length)
    if signal is None:
        audit.reason('strip','micro_reject')
        return pixels
    flat=values-signal
    # A crossing stroke can bias even a well aligned screen. A sharp tone
    # boundary between the flanks similarly invalidates a shared estimate.
    if (min(flat[core])<np.median(flat[core])-43.
            or abs(np.median(flat[sides[0]])-np.median(flat[sides[1]]))>19.):
        audit.reason('strip','micro_ink')
        return pixels
    # Average the residual along the long axis, preserving shading across it.
    du=(u[:,None]-u[core])/grid.period
    dv=(v[:,None]-v[core])
    weights=np.exp(-.5*(du**2+(dv/.72)**2))
    weights*=unit((39.-abs(flat[:,None]-flat[core]))/17.)
    local=weights@flat[core]/np.maximum(1.e-6,weights.sum(axis=1))
    delta=local-flat
    # Restrict noise reduction to samples close to the local screen model.
    gain=unit((np.median(abs(delta[core]))-1.15)/3.)
    filtered=flat+.72*gain*unit((27.-abs(delta))/13.)*delta
    level=None if frame.box.override is not None else _tone(flat,sides,core,u,v,width,length)
    guard=unit((depth-.62)/.60)
    change=(filtered-flat)*guard
    if level is not None:
        target,loss=level
        audit.facts(micro_loss=loss)
        # A matched tone can span the rim. Fade near tips, strong ink and highlights.
        error=target-flat
        trust=unit((loss+27.-error)/17.)*unit((depth+.12)/.90)
        lift=np.clip(target-filtered,0.,min(25.,1.30*loss))
        change+=.88*trust*lift
    change*=unit((values-55.)/42.)*unit((253.-values)/15.)
    change*=unit((np.minimum(u,length-u)-.35)/1.10)
    allowed=(depth>0.)&(coverage>.5)&(abs(reference[y,x]-pixels[y,x])<.001)
    if frame.phase_limit is not None:
        allowed&=frame.phase_limit[y,x]>.95
    new=np.clip(values+change,0.,255.).astype(pixels.dtype)
    changed=allowed&(np.rint(new)!=np.rint(pixels[y,x]))
    if not changed.any():
        audit.reason('strip','weak_clean')
        return pixels
    out=pixels.copy()
    out[y[changed],x[changed]]=new[changed]
    count=int(changed.sum())
    frame.report.update(micro_phase_pixels=count,phase_pixels=count,
                        micro_rim_pixels=int(np.count_nonzero(changed&(depth<=1.5))))
    if level is not None:
        frame.report['micro_tone_loss']=round(level[1],3)
    return out
