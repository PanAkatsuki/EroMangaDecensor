"""Shared colour samples from visible, tangentially sorted contour strips."""
import cv2
import numpy as np


def luma(a):
    return .299*a[...,0]+.587*a[...,1]+.114*a[...,2]


def blur(a,s=1.):
    return cv2.GaussianBlur(a,(0,0),s)


def windows(side,width,*,start=0.,tail=0.,limit=None):
    """Yield (physical group, slice) for occupied intervals along a side.

    Contour stores samples in increasing tangent order. Split only where the
    group changes. Keep the original origin even on a clipped page, and spend
    a sampling limit exclusively on intervals with pixels in the patch.
    """
    if not side.t.size:
        return
    groups=np.floor((side.t-start)/width).astype(np.int64)
    stops=np.r_[0,np.flatnonzero(np.diff(groups))+1,len(groups)]
    ids=groups[stops[:-1]]
    valid=np.flatnonzero((ids>=0)&(start+width*ids<side.length-tail))
    if limit is not None and len(valid)>limit:
        valid=valid[np.linspace(0,len(valid)-1,limit,dtype=int)]
    for i in valid:
        yield int(ids[i]),slice(int(stops[i]),int(stops[i+1]))


def collect(raw,depth,contour):
    """Pair references from the same tangent interval, including concave sides."""
    pairs=[]
    for side in contour.sides:
        if side.length<7:
            continue
        rgb=raw[side.y,side.x]
        for _,sl in windows(side,10.):
            valid=side.end[sl]>2.
            z=side.d[sl]
            a=rgb[sl][valid&(z< -2.15)]
            b=rgb[sl][valid&(z>2.15)]
            if min(len(a),len(b))>=7:
                pairs.append((a,b))
    return pairs
