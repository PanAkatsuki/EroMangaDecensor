"""Recover a continuous line screen only after two-axis grid verification fails."""
import math
import cv2
import numpy as np

from adaptive_screen import _offset
from local_screen import _depth, unit
import pixel_trace as audit
import surfaces


def _frequency(hp, outside):
    """Find a subpixel peak on the uncovered paper alone."""
    h,w = (cv2.getOptimalDFTSize(n*2) for n in hp.shape)
    spectrum = abs(np.fft.fft2(hp*outside,(h,w),axes=(0,1)))
    j,i = np.unravel_index(np.argmax(spectrum),spectrum.shape)
    if spectrum[j,i]<9.*outside.sum():
        return
    fx = np.fft.fftfreq(w)[i]+_offset(spectrum[j,i-1],spectrum[j,i],spectrum[j,(i+1)%w])/w
    fy = np.fft.fftfreq(h)[j]+_offset(spectrum[j-1,i],spectrum[j,i],spectrum[(j+1)%h,i])/h
    if .13<math.hypot(fx,fy)<.46:
        return fx,fy


def _response(hp, mask, cosine, sine):
    """Amplitude, phase, explained energy and robust residual in one sample."""
    y = hp[mask]
    design = np.column_stack((cosine[mask],sine[mask]))
    a,b = np.linalg.lstsq(design,y,rcond=None)[0]
    error = y-design@np.array([a,b])
    quality = 1.-float(error@error)/max(1.,float(y@y))
    return complex(a,b),quality,float(np.median(abs(error)))


def _detect(src, outer, inner):
    if min(outer.sum(),inner.sum())<120:
        return
    hp = src-cv2.GaussianBlur(src,(0,0),1.3)
    frequency = _frequency(hp,outer)
    if frequency is None:
        return
    fx,fy = frequency
    y,x = np.ogrid[:src.shape[0],:src.shape[1]]
    angle = (2.*np.pi*(fx*x+fy*y)).astype('f')
    c,s = np.cos(angle),np.sin(angle)
    a,qa,na = _response(hp,outer,c,s)
    b,qb,nb = _response(hp,inner,c,s)
    if qa<.70 or qb<.53 or abs(a)<20. or not .54*abs(a)<abs(b)<1.18*abs(a):
        return
    delta = abs(np.angle(b/a,deg=True))
    if delta>16.:
        return
    # Both halves must support the same wave. A little hatched patch
    # beside a stroke is insufficient evidence for the whole rectangle.
    iy,ix = np.nonzero(inner)
    left = x<=np.median(ix) if ix.std()>iy.std() else y<=np.median(iy)
    for mask in (inner,outer):
        for half in (mask&left,mask&~left):
            if half.sum()<42:
                return
            u,q,_ = _response(hp,half,c,s)
            if q<.35 or abs(np.angle(u/a,deg=True))>22. or abs(u)<.46*abs(a):
                return
    # A clean line screen or intentional hatching needs no enhancement.
    if nb<max(3.,1.25*na) and abs(b)>.91*abs(a):
        return
    period = 1./math.hypot(fx,fy)
    response = 1.-math.exp(-.5*(2.*math.pi*1.3/period)**2)
    wave = (a.real*c+a.imag*s)/response
    inside = (b.real*c+b.imag*s)/response
    return period,frequency,delta,wave,inside


def _correct(src,depth,outer,inner,fit):
    period,_,_,wave,inside = fit
    sigma = 1.35*period
    def mean(x):
        return cv2.GaussianBlur(x,(0,0),sigma)
    # Fit the slow shading separately on each side. Exclude the transition
    # from both fits and downweight any crossing marks in the references.
    def backing(mask,pattern):
        tone = src-pattern
        w = mask.astype('f')
        level = mean(w*tone)/np.maximum(mean(w),1.e-6)
        w *= unit((42.-abs(tone-level))/20.)
        mass = mean(w)
        level = mean(w*tone)/np.maximum(mass,1.e-6)
        return level,mass
    a,wa = backing(outer,wave)
    b,wb = backing(inner,inside)
    close = unit((wa-.015)/.12)*unit((18.-abs(a-b))/10.)
    level = b+close*.68*(a-b)
    predicted = level+wave
    error = predicted-src
    # Retain ink and reject local departures from the shared line pattern.
    mismatch = src-np.where(depth>0.,inside,wave)-np.where(depth< -2.6,a,level)
    scatter = np.sqrt(np.maximum(0.,mean(mismatch**2)))
    safe = unit((24.-scatter)/10.)*unit((59.-abs(error))/24.)*unit((src-54.)/40.)
    safe *= unit((wb-.02)/.14)*unit((depth+1.4)/1.1)
    rim = unit((3.2-depth)/1.9)
    gain = .52+.26*rim
    adjust = error*gain+.40*(1.-rim)*(wave-inside)
    return np.clip(adjust,-30.,30.)*safe


def refine(reference,pixels,active,bar,valid,write,report):
    if min(bar[3:])<10 or reference.size>1_000_000:
        return pixels
    depth = _depth(reference.shape,bar)
    outer = valid&(depth< -2.6)&(depth> -10.)&(active<=0.)
    inner = valid&(depth>2.6)&(active>.95)
    src = np.ascontiguousarray(reference,dtype='f')
    fit = _detect(src,outer,inner)
    if fit is None:
        audit.record('line_screen',pixels)
        audit.reason('line_screen','line_missing')
        return pixels
    delta = _correct(src,depth,outer,inner,fit)
    editable = valid&write&(active>0.)&(delta!=0.)&(abs(reference-pixels)<.001)
    target = np.clip(pixels+delta,0.,255.)
    changed = editable & (np.rint(target)!=np.rint(pixels))
    n = int(changed.sum())
    if not n:
        audit.record('line_screen',pixels)
        audit.reason('line_screen','balance_covered')
        return pixels
    out = pixels.copy()
    out[changed] = target[changed]
    period,frequency,phase,_,_ = fit
    period = round(float(period),4)
    rim = depth<=2.6
    report.update(surface_used=surfaces.GRID,period_fallback=False,screen_route='line',
                  period_detected_px=period,line_period_px=period,
                  line_frequency_xy=[round(float(z),7) for z in frequency],
                  line_phase_deg=round(float(phase),2),line_pixels=n,
                  line_rim_pixels=int((changed&rim).sum()))
    audit.record('line_screen',out,~rim)
    audit.record('line_rim',out,rim)
    return out
