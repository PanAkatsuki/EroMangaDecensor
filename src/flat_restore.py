"""Flat artwork restoration. All estimates read the same inverted patch.

Fit a local plane on each side of an edge with symmetric kernels. A plane
has almost no curvature even when it has a visible slope. Structure, the
noise floor and the observed paper white determine which edits are safe.
"""
import cv2
import numpy as np

import pixel_trace as audit
from local_screen import unit


def _blur(data,sigma):
    return cv2.GaussianBlur(data,(0,0),sigma)


def _noise(raw,inside,opacity):
    # A diagonal Haar detail rejects constant tones and linear ramps.
    both=inside[:-1,:-1]&inside[:-1,1:]&inside[1:,:-1]&inside[1:,1:]
    if np.count_nonzero(both)<16:
        return 0.
    d=(raw[1:,1:]-raw[:-1,1:])-(raw[1:,:-1]-raw[:-1,:-1])
    return float(np.median(np.abs(d[both]))*.7413/max(.08,1.-opacity))


def _paper(src,depth):
    # Do not map light-gray stock to white. The unmasked reference must
    # contain an extended patch of actual paper, not just a single glint.
    candidates=(depth< -2.)&(depth> -8.)&(src>=245.)
    if candidates.sum()<20:
        return None
    values=src[candidates]
    white=float(np.percentile(values,75))
    if white<252. or np.median(abs(values-white))>3.5:
        return None
    return white


def refine(raw,pixels,coverage,dist,opacity,report,write):
    """Return the filtered patch. Only owned samples may change."""
    if opacity<=0. or opacity>=.95:
        return pixels
    writable=(write>0)&(coverage>0.)
    if not writable.any():
        return pixels
    src=np.asarray(pixels,dtype=np.float32)
    # Use the *raw* input to measure noise. Clipping inverted highlights
    # would systematically underestimate it.
    inside=(dist>1.45)&(coverage>.92)&(src>38.)
    noise=_noise(np.asarray(raw,dtype=np.float32),inside,opacity)
    sigma=float(np.clip(noise,1.2,9.))
    # Filter with full symmetric support. Requiring agreement at two
    # scales protects outlines, stipple, subtle steps and fine highlights.
    small=_blur(src,.84)
    plane=_blur(src,1.75)
    spread=np.sqrt(np.maximum(0.,_blur((src-small)**2,1.15)))
    slope=np.hypot(cv2.Sobel(small,cv2.CV_32F,1,0),cv2.Sobel(small,cv2.CV_32F,0,1))*.125
    confidence=unit((2.*sigma+2.-spread)/(sigma+1.))
    confidence*=unit((1.7*sigma+3.-abs(small-plane))/(sigma+2.))
    confidence*=unit((2.*sigma+4.-slope)/(sigma+3.))
    confidence*=unit((src-28.)/44.)*unit((3.2*sigma+2.-abs(src-small))/(1.6*sigma+1.))
    # Very high power often indicates a printed pattern. Preserve it.
    confidence*=unit((17.-noise)/7.)
    amount=confidence*unit((noise-.7)/2.)*unit((dist-.32)/1.75)
    smooth=src+amount*(.68*plane+.32*small-src)
    out=np.where(writable & (np.rint(smooth)!=np.rint(src)),smooth,pixels)
    audit.record('flat_smooth',out)
    white=_paper(src,dist)
    final=out
    if white is not None:
        # Only follow paper connected to the outside. A white speech
        # bubble elsewhere in the crop cannot brighten an island of gray.
        bright=(small>=white-min(8.,2.2+sigma))&(src>white-18.)
        count,labels=cv2.connectedComponents(bright.astype('uint8'),connectivity=8)
        touches=np.zeros(count,bool)
        touches[labels[(dist< -1.8)&bright]]=True
        touches[0]=False
        weight=confidence*unit((small-white+6.)/4.)*unit((plane-white+9.)/6.)
        weight*=unit((src-white+17.)/10.)*unit((dist+.65)/1.6)
        # Blend the two proposals from the same source. Never add their
        # deltas, which would clip faint shading around a contour.
        target=src+weight*np.maximum(0.,white-src)
        take=writable & touches[labels] & (target>out) & (np.rint(target)>np.rint(out))
        final=np.where(take,target,out)
    audit.record('flat_paper',final)
    report['flat_noise']=round(noise,3)
    report['flat_white']=None if white is None else round(white,2)
    for name,a,b in (('flat_smooth',pixels,out),('flat_paper',out,final)):
        count=int(np.count_nonzero(np.rint(a)!=np.rint(b)))
        report[name+'_pixels']=report.get(name+'_pixels',0)+count
    return final


def apply(frame,block):
    from engine55 import geometry
    write=np.zeros_like(block.coverage,dtype=bool)
    write[frame.keep]=frame.writable(block.coverage)
    fixed=getattr(frame.rim_contour,'border_fixed',None)
    if fixed is not None:
        write &= ~fixed
    sides,_,_=geometry(frame.raw.shape,frame.bar)
    return refine(frame.raw,block.pixels,block.coverage,np.minimum.reduce(sides),
                  block.opacity,frame.report,write)
