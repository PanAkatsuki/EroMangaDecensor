"""Build extra support for undersampled Flat edges without moving the outline."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Samples:
    y: np.ndarray
    x: np.ndarray
    t: np.ndarray
    d: np.ndarray
    anchors: int


def regular(side):
    return len(side.t)>=66 and np.ptp(side.t)>=8. and side.d.max()>=3.45


def select(side, short, *, review=False):
    """Use the same verified samples for both passes on a short edge."""
    sample = short.get(side.index) if short else None
    if sample is not None:
        return sample
    if regular(side):
        return side
    # With no augmented samples the residual check can still use a
    # narrow standard strip. It must independently verify both lobes.
    if review and len(side.t)>=65 and np.ptp(side.t)>=7. and side.d.max()>=3.15:
        return side
    return None


def interior(z, depth):
    # Within the projection of this side, a sample nearer the adjacent
    # side can still describe the fill. Stay clear of BOTH transition
    # bands. These samples are for the fit only, never correction targets.
    return (z>2.45)&(z<=5.8)&(depth>2.45)&(abs(z-depth)<2.5)


def collect(contour, depth, protected, writable):
    """Offer a short window when the normal strip lacks enough support.

    Keep the nearest-edge ownership for all writes. A gap along a long
    contour (e.g. a clipped tile or a concave notch) is not a short side.
    """
    extra={}
    vertices=np.asarray(contour.vertices)
    h,w=depth.shape
    claimed=None
    for side in contour.sides:
        length=side.length
        # Two standard 1.25 px endpoint margins, 8 px of usable span,
        # plus at most one diagonal pixel of rasterization uncertainty.
        if length>8.+2*1.25+np.sqrt(2.) or regular(side):
            continue
        a=vertices[side.index]
        b=vertices[(side.index+1)%len(vertices)]
        x0,y0=np.maximum(0,np.floor(np.minimum(a,b)-6).astype(int))
        x1,y1=np.minimum((w,h),np.ceil(np.maximum(a,b)+6).astype(int))
        if x0>=x1 or y0>=y1:
            continue
        roi=np.s_[y0:y1,x0:x1]
        if not writable[roi].any():
            continue
        y,x=np.mgrid[roi]
        dx,dy=(b-a)/length
        u=x+.5-a[0]
        v=y+.5-a[1]
        t=u*dx+v*dy
        z=v*dx-u*dy
        dist=depth[roi]
        margin=np.clip(.25*(length-6.),.45,1.25)
        usable=contour.valid[roi]&~protected[roi]&(t>margin)&(t<length-margin)&(abs(z)<=5.8)
        if contour.border_fixed is not None:
            usable&=~contour.border_fixed[roi]
        local=usable&(abs(z-dist)<.02)
        if claimed is None:
            # Pixel centers on an angle bisector can have equal distances.
            # Respect the original assignment even on the 45-degree case.
            claimed=np.full(depth.shape,-1,dtype=np.int32)
            for other in contour.sides:
                claimed[other.y,other.x]=other.index
        owner=claimed[roi]
        local&=(owner<0)|(owner==side.index)
        if not (local&writable[roi]&(abs(z)<2.25)).any():
            continue
        # First establish coverage ON this side. Extra reference pixels
        # cannot create an edge or extend its measured length.
        band=local&(abs(z)<2.4)
        if band.sum()<12:
            continue
        span=np.ptp(t[band])
        if span<max(4.5,.58*length) or not (local&(z>2.45)).any():
            continue
        use=local|(usable&interior(z,dist))
        anchors=int(np.clip(np.ceil(span),6,9))
        outer=use&(z< -2.15)
        inner=use&(z>2.45)
        if min(inner.sum(),outer.sum())<anchors:
            continue
        # A single column of supporting pixels is not an independent
        # estimate, even when enough points happen to fall in that column.
        if min(np.ptp(t[inner]),np.ptp(t[outer]))<1.:
            continue
        if use.sum()<max(32,.55*(length-2*margin)*11.6):
            continue
        order=np.argsort(t[use],kind='stable')
        extra[side.index]=Samples(*(field[use][order] for field in (y,x,t,z)),anchors)
        owner[local]=side.index
    return extra
