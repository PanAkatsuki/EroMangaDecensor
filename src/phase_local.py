"""Late phase filtering for parts of a box that cannot prove a full lattice.

Only the frequencies and their reference angles come from outside the box.
The fit, shade and dot amplitudes are measured on unmodified local samples.
"""
import math
import cv2
import numpy as np

from local_screen import _gap, unit
from phase_match import _project, _rim
import pixel_trace as audit


def _reference(raw,depth,outer,grids):
    # An ambiguous set of page grids cannot authorize a partial match.
    hp=np.clip(raw-cv2.GaussianBlur(raw,(0,0),1.25),-8.,8.)
    found=None
    for grid in grids:
        if found and _gap(found[0].waves,grid.waves)<min(.006,.018/grid.period):
            continue
        projected=_project(hp,_rim(outer,depth,grid.period),grid.waves)
        if projected is None:
            continue
        z,snr=projected
        if min(abs(z))<.45 or min(snr)<2.1 or max(snr)<4.:
            continue
        if found:
            return
        found=grid,z
    return found


def _windows(x,y,bar,period):
    # Keep the two ends independent. Within a long half, overlap windows
    # and taper their contributions so that tile boundaries are not visible.
    x0,y0,angle,w,h=bar
    c,s=math.cos(math.radians(angle)),math.sin(math.radians(angle))
    dx,dy=x+.5-x0,y+.5-y0
    u,v=c*dx+s*dy-w/2.,-s*dx+c*dy-h/2.
    if h>w:
        u,v=v,u
    size=np.clip(4.*period,10.,20.)
    def spans(t,split):
        a,b=t.min(),t.max()
        if b-a<=size and not split:
            return [(a,b)]
        edges=(a,0.,b) if split and a<0<b else (a,b)
        segments=[]
        for l,r in zip(edges,edges[1:]):
            if r-l<=size:
                segments.append((l,r))
            else:
                n=1+math.ceil(1.7*(r-l-size)/size)
                segments.extend((k,k+size) for k in np.linspace(l,r-size,n))
        return segments
    def within(t,l,r):
        return (t>=l-1.e-5)&(t<=r+1.e-5)
    for l,r in spans(u,len(u)>=52):
        row=np.flatnonzero(within(u,l,r))
        for top,bottom in spans(v,False):
            ids=row[within(v[row],top,bottom)]
            if len(ids)<24:
                continue
            along=u[ids] if r-l>=bottom-top else v[ids]
            edge=np.minimum.reduce((u[ids]-l,r-u[ids],v[ids]-top,bottom-v[ids]))
            yield ids,along,unit((edge+1.)/2.)


def _model(basis,values):
    coef,_,_,sv=np.linalg.lstsq(basis,values,rcond=None)
    if sv[-1]<.025*sv[0]:
        return
    return coef,coef[3:5]+1j*coef[5:7]


def _window(x,y,values,along,grid,reference,snr):
    # Fit the local gradient and both frequencies simultaneously. Without
    # the gradient, a pen stroke may appear to be a periodic signal.
    angles=2.*np.pi*np.column_stack((x,y))@np.asarray(grid.waves).T
    design=np.column_stack((np.ones(len(x)),x-x.mean(),y-y.mean(),
                            np.cos(angles),np.sin(angles)))
    model=_model(design,values)
    if model is None:
        return
    coef,z=model
    if np.hypot(*coef[1:3])>7. or not 62.<coef[0]<243.:
        return
    residual=values-design@coef
    sigma=float(np.std(residual))
    if sigma<1.8 or sigma>36. or np.percentile(abs(residual),95)>56.:
        return
    # The directional test asks whether two spatially disjoint portions
    # reproduce the exterior phase. Inner SNR only modulates the blend.
    phase=abs(np.angle(z/reference,deg=True))
    used=phase<=32.
    if not used.any():
        return
    halves=np.array_split(np.argsort(along,kind='stable'),2)
    observed=[]
    for sub in halves:
        part=_model(design[sub],values[sub])
        if part is None:
            return
        wave=part[1]
        observed.append(wave)
        used&=(abs(np.angle(wave/reference,deg=True))<=45.)
        used&=(abs(np.angle(wave*z.conj(),deg=True))<=40.)
        used&=(abs(wave)>=.36*abs(z))&(abs(wave)<=1.9*abs(z))
    if not used.any():
        return
    # A second, equally strong but contradictory pattern is not evidence
    # for continuing the reference across the box.
    peak=max(abs(z[used]))
    if np.any((phase>75.)&(abs(z)>.65*peak)):
        return
    # A coincidental phase in random grain often fails to predict the other
    # half. Cross-predict the oscillation only, not the background gradient.
    agreement=1.
    for sub,other in zip(halves,reversed(observed)):
        wave=np.where(used,other,0.)
        prediction=design[sub,3:5]@wave.real+design[sub,5:]@wave.imag
        sample=values[sub]-design[sub,:3]@coef[:3]
        error=np.mean((sample-prediction)**2)
        agreement=min(agreement,1.-error/max(1.,np.mean(sample**2)))
    strength=(.32+.68*unit(snr/3.5))*unit(abs(z)/6.)
    confidence=float(max(strength[used]))*unit((agreement-.055)/.35)
    if confidence<=0.:
        return
    # Never synthesize dots from the outside. Leave the locally fitted
    # components intact and shrink only noise above the quantization floor.
    strength=confidence*(.78 if used.all() else .55)*unit((sigma-1.8)/5.)
    guard=unit((values-33.)/43.)*unit((254.-values)/18.)
    guard*=unit((min(56.,3.2*sigma+5.)-abs(residual))/(sigma+4.))
    return -strength*np.clip(residual,-24.,24.)*guard,used


def refine(frame,block,before,depth,inside,outer,grids):
    pixels=block.pixels
    raw=np.ascontiguousarray(frame.raw,dtype='f')
    audit.facts(phase_local_checked=True)
    proposal=_reference(raw,depth,outer,grids)
    if proposal is None:
        audit.reason('verify','phase_mismatch')
        return pixels
    grid,reference=proposal
    # The edge pass can test this frequency even if no interior window
    # survives. It validates the two flanks separately from the core.
    frame.exterior_grid=grid
    margin=max(1.,.38*grid.period)
    core=inside&(depth>margin)
    # Keep eroded / already-owned boundary samples out of the fit, too.
    allowed=np.zeros_like(core)
    allowed[frame.keep]=frame.writable(block.coverage)
    core&=allowed&(abs(pixels-before)<.001)
    y,x=np.nonzero(core)
    if len(y)<32:
        return pixels
    # Exclude exterior values from the inner high-pass, even on tiny masks.
    weight=core.astype('f')
    mean=cv2.GaussianBlur(raw*weight,(0,0),1.25)/np.maximum(
        .000001,cv2.GaussianBlur(weight,(0,0),1.25))
    _,snr=_project(np.clip(raw-mean,-8.,8.),core,grid.waves,32)
    base=pixels[y,x].astype(float)
    taper=unit((depth[y,x]-margin)/1.4)
    total=np.zeros(len(x))
    mass=np.zeros(len(x))
    parts=[]
    for ids,along,blend in _windows(x,y,frame.bar,grid.period):
        fitted=_window(x[ids],y[ids],base[ids],along,grid,reference,snr)
        if fitted is None:
            continue
        shift,used=fitted
        total[ids]+=blend*shift
        mass[ids]+=blend
        parts.append((ids[shift*blend!=0.],used))
    if not parts:
        audit.reason('verify','phase_mismatch')
        return pixels
    proposed=np.clip(base+taper*total/np.maximum(1.,mass),0.,255.).astype(pixels.dtype)
    changed=np.rint(proposed)!=np.rint(base)
    count=int(changed.sum())
    if not count:
        audit.reason('verify','weak_clean')
        return pixels
    used=[axes for ids,axes in parts if changed[ids].any()]
    axes=(np.flatnonzero(np.any(used,axis=0))+1).tolist()
    out=pixels.copy()
    out[y[changed],x[changed]]=proposed[changed]
    period=round(float(grid.period),4)
    frame.screen.local_applied=True
    frame.report.update(phase_local_axes=len(axes),phase_local_used=axes,
        phase_local_windows=len(used),phase_local_snr=snr.tolist(),phase_local_period=period,
        phase_local_pixels=count,phase_pixels=count,phase_match_period_px=period,
        surface_used=frame.mode,period_fallback=False,screen_route='phase_local',
        screen_local_periods=[period],period_detected_px=round(float(grid.period),5))
    return out
