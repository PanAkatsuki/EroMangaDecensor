"""Recheck narrow rims using only the verified part of a weak screen."""
import numpy as np

import pixel_trace as audit
from local_screen import unit


def _basis(x,y,fit):
    f,g = np.asarray(fit.waves)
    cols = [np.ones(len(x))]
    for fx,fy in (f,g,f+g,f-g):
        angle = 2.*np.pi*(fx*x+fy*y)
        cols.extend((np.cos(angle),np.sin(angle)))
    return np.column_stack(cols)


def _window(t,d,error,inner,outer,period):
    # Match independent flanks over several periods. In a thin strip the
    # number of inner rows depends on the angle and subpixel placement.
    if t.size<2:
        return
    span = np.ptp(t)
    if span<4.*period:
        return
    for ref,area,fraction in ((outer,d< -1.65,.14),(inner,d>2.55,.38)):
        if ref.sum()<max(7,.45*span,fraction*area.sum()):
            return
        if np.ptp(t[ref])<.45*span:
            return
    left,right = error[outer],error[inner]
    if max(left.std(),right.std())>16. or abs(left.mean()-right.mean())>6.5:
        return
    # Remove the local slope from the residual after subtracting the screen.
    offset = np.interp(d,[d[outer].mean(),d[inner].mean()],[left.mean(),right.mean()])
    raw = error-offset
    loss = np.clip(raw,-24.,24.)
    # Estimate a profile in the normal direction. Fractional weights
    # keep a horizontal edge from losing an entire group of pixels.
    nodes = np.array([-.95,-.20,.35,1.,1.65,2.30,3.05])
    weights = unit(1.-abs(d-nodes[:,None])/.72)
    mass = weights.sum(axis=1)
    if min(mass[:6])<.42*span:
        return
    levels = weights@loss/np.maximum(mass,1.)
    fringe,outer_lip,early,a,b,late,deep = levels
    if abs(fringe)>3.5 or abs(outer_lip)>6. or max(a,b)>16.:
        return
    # A true dip has a shoulder beyond its darkest row. A thin pen
    # mark, a step and a wide shadow fail different parts of this test.
    if min(a,b)<4.5 or a+b<16. or late<1. or max(early,late)<2.:
        return
    if outer_lip< -2. and fringe< -1.:
        return
    if (a+b)*.5-max(fringe,deep)<3. or (a+b)*.5-outer_lip<2.:
        return
    # A wider inversion transition can put the bottom of the dip deeper.
    shift = .3 if b>a else 0.
    core = (d>=.35+shift)&(d<2.25+shift)
    skirt = (d>=-1.55)&(d<-.4)
    if not core.any() or not skirt.any():
        return
    if np.mean(abs(raw[core])>32.)>.10 or np.mean(abs(raw[skirt])>26.)>.14:
        return
    deficit = loss[core].mean()
    noise = max(5.,right.std(),left.std())
    if deficit<max(5.5,2.5*noise/np.sqrt(core.sum())):
        return
    # Test separate stretches along the edge and both underlying dot tones.
    sections = np.minimum(3,((t-t.min())*4./span).astype(int))
    counts = np.bincount(sections[core],minlength=4)
    sums = np.bincount(sections[core],weights=loss[core],minlength=4)
    if np.count_nonzero((counts>=3)&(sums>2.*counts))<3:
        return
    return a,b,raw,core


def _broad_loss(t,d,error,inner,outer,period):
    """Require evidence across the side beyond the overlapping windows."""
    lo,hi = np.searchsorted(t,[t-period,t+period])
    def count(group):
        n = np.r_[0,group.cumsum()]
        return n[hi]-n[lo]
    use = (count(inner)>=4)&(count(outer)>=2)
    near = use&(d>=.55)&(d<1.4)
    deep = use&(d>=1.4)&(d<2.55)
    if min(near.sum(),deep.sum())<max(8,3.*period):
        return False
    # Check the deeper row against the darker flank too. A thin parallel
    # stroke can produce many overlapping hits at a single distance.
    left,right = error[outer&use],error[inner&use]
    if min(left.size,right.size)<5:
        return False
    ref = max(left.mean(),right.mean())
    # A straight ink line may be weaker near one end and pass several
    # local checks. Test its unsmoothed center over the full supported run.
    center = use&(d>=.5)&(d<1.7)
    wings = use&(((d>=-.2)&(d<.5))|((d>=1.7)&(d<2.5)))
    if center.sum()>=8 and wings.sum()>=8:
        signal = np.clip(error-ref,-32.,32.)
        peak = signal[center].mean()
        if peak>16. and signal[wings].mean()<.5*peak:
            return False
    loss = np.clip(error-ref,-23.,23.)
    return loss[deep].mean()>max(2.7,.32*loss[near].mean())


def _side(src,side,fit,coeff,inside,outside):
    y,x,t,d = side.y,side.x,side.t,side.d
    period = fit.period
    span = np.ptp(t)
    width = 5.65*period
    if span<=width:
        return
    inner,outer = inside[y,x],outside[y,x]
    if min(inner.sum(),outer.sum())<7:
        return
    prediction = _basis(x,y,fit)@coeff
    error = prediction-src[y,x]
    if not _broad_loss(t,d,error,inner,outer,period):
        return
    centers = np.linspace(t[0]+.5*width,t[-1]-.5*width,1+int(np.ceil((span-width)/period)))
    corrections = {}
    for i,center in enumerate(centers):
        lo,hi = np.searchsorted(t,[center-.5*width,center+.5*width])
        s = slice(lo,hi)
        hit = _window(t[s],d[s],error[s],inner[s],outer[s],period)
        if hit is None:
            continue
        a,b,raw,core = hit
        # A wrong screen amplitude creates opposite errors on light and dark dots.
        bright = prediction[s]>coeff[0]
        if any(len(z)<5 or np.clip(z,-24.,24.).mean()<1.
               for z in (raw[core&bright],raw[core&~bright])):
            continue
        corrections[i] = s,a,b,raw
    amount = np.zeros_like(t,dtype=float)
    hits = 0
    for i,(s,a,b,raw) in corrections.items():
        if i-1 not in corrections and i+1 not in corrections:
            continue
        hits += 1
        # Apply a smooth gain, without synthesizing replacement dots. Bound
        # the lift by the observed deficit and taper off near strokes.
        curve = np.interp(d[s],[-.15,.85,1.70,2.55],[0.,a,b,0.])
        feather = unit((width*.5-abs(t[s]-centers[i]))/period)
        trust = unit((31.-abs(raw-curve))/13.)
        lift = .85*np.minimum(np.clip(curve,0.,12.),np.maximum(0.,raw))
        amount[s] = np.maximum(amount[s],lift*trust*feather)
    if hits:
        return amount,hits


def refine(reference,pixels,active,contour,fit,samples,limit,report,*,original=None):
    inside,outside = samples
    if original is not None:
        stable = np.rint(original)==np.rint(reference)
        inside = inside&stable
        outside = outside&stable
    if inside.sum()<24 or outside.sum()<16:
        audit.facts(strip_edge_sides=0,strip_edge_windows=0)
        audit.reason('narrow','strip_no_sample')
        return pixels
    use = inside|outside
    y,x = np.nonzero(use)
    coeff = np.linalg.lstsq(_basis(x,y,fit),reference[use],rcond=None)[0]
    out = pixels
    sides = windows = count = 0
    for side in contour.sides:
        result = _side(reference,side,fit,coeff,inside,outside)
        if result is None:
            continue
        amount,hits = result
        y,x = side.y,side.x
        old = pixels[y,x]
        # Keep previous corrections, including the interior phase filter.
        write = (active[y,x]>0.)&(np.rint(old)==np.rint(reference[y,x]))
        if original is not None:
            write &= stable[y,x]
        if limit is not None:
            write &= limit[y,x]>.99
        new = np.minimum(255.,old+amount)
        write &= (old>65.)&(old<250.)&(np.rint(new)>np.rint(old))
        if not write.any():
            continue
        if out is pixels:
            out = pixels.copy()
        out[y[write],x[write]] = new[write]
        sides += 1
        windows += hits
        count += int(write.sum())
    audit.facts(strip_edge_sides=sides,strip_edge_windows=windows)
    if count:
        report.update(fit.summary(),strip_period_px=round(float(fit.period),4),
                      surface_used=report['surface_requested'],screen_route='strip',period_fallback=False)
        report.update(narrow_edge_pixels=count,phase_edge_pixels=count,phase_edge_windows=windows,
                      verified_rim_sides=sides)
    else:
        audit.reason('narrow','strip_no_dip')
    return out
