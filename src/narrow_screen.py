"""Recheck a weak screen on narrow rectangles without changing the inversion."""
import numpy as np

from adaptive_screen import _blur
from local_screen import _depth, unit
from phase_regular import _directions, _near_gain, _scatter
import phase_screen


def _phasors(detail,mask,fit):
    y,x = np.nonzero(mask)
    v = np.clip(detail[mask],-35.,35.)
    v = v-v.mean()
    return np.array([2.*np.mean(v*np.exp(-2j*np.pi*(fx*x+fy*y))) for fx,fy in fit.waves])


def _continuous(detail,inside,outside,fit,angle):
    # Project the actual pixels, not a fitted wave shared between the two
    # sides. Both peaks must recur separately on each half of the screen.
    y,x = np.nonzero(inside)
    t = x*np.cos(angle)+y*np.sin(angle)
    left = np.zeros_like(inside)
    left[y,x] = t<np.median(t)
    ref = _phasors(detail,inside,fit)
    if min(abs(ref))<7. or min(abs(ref))<.53*max(abs(ref)):
        return False
    for region,threshold in ((left,.92),(inside&~left,.92),(outside,.87)):
        if region.sum()<36:
            return False
        ratio = _phasors(detail,region,fit)/ref
        if min(abs(ratio))<.5 or max(abs(ratio))>1.75 or min(np.cos(np.angle(ratio)))<threshold:
            return False
    return True


def refine(pixels,active,bar,keep,fit,limit,report,verified=None):
    if fit.votes<2 or min(bar[3:])<2.3*fit.period:
        return pixels
    pairs = phase_screen.offsets(fit,lite=True)
    axes = _directions(pairs)
    if len(axes)<2:
        return pixels
    depth = _depth(pixels.shape,bar)
    valid = np.zeros(pixels.shape,bool)
    valid[keep] = True
    outside = valid&(active<=0.)&(depth< -1.65)&(depth> -max(4.,1.4*fit.period))
    editable = valid&(active>0.)
    if limit is not None:
        editable &= limit>.99
    src = np.ascontiguousarray(pixels,dtype='f')
    # Restrict smoothing to the predominant tone inside the mask.
    _,_,coeff,sigma,noise,amp = phase_screen._measure(src,fit,outside,.55,True,lite=True)
    a,b,c,d = coeff
    q = np.minimum(a*a+b*b,c*c+d*d)/(amp*amp+sigma*sigma+1.)
    tone = _blur(src,fit.period)
    detail = src-tone
    stable = editable&(depth>1.65)&(q>.30)&(amp>8.)&(tone>70.)&(tone<235.)
    if stable.sum()<96:
        return pixels
    center = np.median(tone[stable])
    level = np.median(amp[stable])
    inside = stable&(abs(tone-center)<14.)&(abs(amp-level)<.30*level)
    outside &= (q>.075)&(amp>.6*level)&(amp<1.5*level)&(abs(tone-center)<25.)
    angle = np.radians(bar[2]+(90. if bar[3]<bar[4] else 0.))
    # A small coherent island must not authorize smoothing a second
    # screen of similar brightness but different spacing in the same box.
    similar = editable&(depth>1.65)&(abs(tone-center)<14.)
    if inside.sum()<max(96,.65*similar.sum()):
        return pixels
    if not _continuous(detail,inside,outside,fit,angle):
        return pixels
    # Preserve the independent flank samples even if interior smoothing
    # turns out to be unnecessary. Exclude the entire prospective rim.
    if verified is not None:
        verified.append((inside&(depth>2.55),outside))
    # The outside strip may fit only one direction. Require excess
    # variation on BOTH inside axes even in that case.
    samples = [_scatter(detail,coeff,axis,outside,min_pairs=26) for axis in axes]
    refs = [v for v in samples if v is not None]
    if not refs:
        return pixels
    ratios = []
    for axis,ref in zip(axes,samples):
        current = _scatter(detail,coeff,axis,inside)
        if current is None:
            return pixels
        ratios.append((current,max(1.5,ref if ref is not None else max(refs))))
    weight = unit((depth-1.35)/1.4)*unit((q-.24)/.22)
    weight *= unit((21.-abs(tone-center))/11.)*unit((.40-abs(amp-level)/level)/.23)
    weight *= unit((src-65.)/32.)*unit((251.-src)/18.)*editable
    usable = (editable&(depth>.95)&(q>.20)&(abs(tone-center)<24.)).astype('f')
    correction = weight*phase_screen._average(src,usable,pairs,coeff,sigma,noise,fit.period,lite=True)
    gain = _near_gain(detail,correction,coeff,axes,inside,ratios)
    if gain<=0.:
        return pixels
    out = np.clip(pixels+gain*correction,0.,255.)
    count = int(np.count_nonzero(np.rint(out)!=np.rint(pixels)))
    if not count:
        return pixels
    report.update(fit.summary(),strip_period_px=round(float(fit.period),4),
                  surface_used=report['surface_requested'],screen_route='strip',period_fallback=False,
                  phase_pixels=count,phase_regular_pixels=count,near_phase_samples=int(outside.sum()),
                  phase_regular_gain=round(gain,4))
    return out
