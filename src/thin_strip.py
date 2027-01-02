"""Sample budgets for small, elongated uniform rectangles."""
import math


def capacity(sides,margin):
    w,h = sides
    return max(0.,w-2.*margin)*max(0.,h-2.*margin)


def compact(sides):
    """A usable core and two separate ends, even after excluding the rim."""
    short,long = sorted(sides)
    # Conventional exclusion of 3.5 px per side leaves less than one row.
    return short<8. and long>=1.6*short and capacity(sides,1.5)>=32.


def phase_budget(sides,period):
    """Decouple the usable sample area from the nominal width of the box."""
    if compact(sides):
        return interior_budget(sides,period)


def interior_budget(sides,period):
    """Sampling budget when the full-size phase filter has no complete inner row."""
    short,long = sorted(sides)
    if long<max(1.6*short,5.*period) or short<1.85*period:
        return
    margin = max(1.5,.55*period)
    deep = max(margin+.55,.77*period)
    area = capacity(sides,margin)
    support = capacity(sides,deep)
    if area<max(32.,4.*period**2) or support<max(18.,2.*period**2):
        return
    n = min(96,math.ceil(max(32.,4.*period**2,.6*area)))
    m = min(96,math.ceil(max(18.,2.*period**2,.55*support)))
    return margin,deep,n,m


def bright_budget(area):
    # A tiny core still needs multiple rows. The usual minimum is retained
    # when enough area is available to distinguish a white patch from ink.
    return max(10,min(20,math.ceil(.16*area)))


def end_lift(src,active,contour,bar,unchanged):
    """Look across the *end* of a strip when corner exclusion leaves no row.

    Use the full short edge for measurement only. A bright exterior by
    itself cannot authorize lifting the interior or an adjacent stroke.
    """
    from local_screen import unit
    from noisy_paper import _phase
    import cv2
    import engine55
    import numpy as np

    width = min(bar[3:])
    axes = engine55.geometry(src.shape,bar)[0]
    valid = contour.valid
    if unchanged is not None:
        valid = valid & unchanged
    result = np.zeros_like(src)
    ends = 0
    for i in ((1,3) if bar[3]>bar[4] else (0,2)):
        d,t = axes[i],axes[i-1]
        across = valid&(t>=0.)&(t<width)
        outer = across&(d< -1.65)&(d> -4.8)
        if outer.sum()<2.2*width or np.mean(src[outer]>=248.)<.90:
            continue
        level = float(np.median(src[outer]))
        if level<251. or np.std(src[outer])>4.:
            continue
        # An uninterrupted highlight crosses the boundary and continues
        # behind it. Do not confuse a single pale stroke or ramp with loss.
        rim = across&(d>=-.85)&(d<1.45)
        back = across&(d>.35)&(d<min(2.9,width*.45))
        if min(rim.sum(),back.sum())<1.6*width:
            continue
        if (np.mean(src[rim]>=230.)<.60 or np.mean(src[back]>=230.)<.55
                or np.mean(src[back]<215.)>.18 or np.mean(src[back]>level-7.)<.12):
            continue
        loss = level-np.median(src[rim])
        if not 4.<loss<17. or np.median(src[back])<level-24.:
            continue
        # A narrow, coherent run of pale ink can pass the brightness
        # checks on a diagonal end. Reject a line in any orientation.
        low = (src<level-8.)&(src>=222.)
        marks = rim&low
        if marks.sum()>=4:
            minor,major = np.linalg.eigvalsh(np.cov([t[marks],d[marks]]))
            if major>1. and minor<.24:
                continue
        radius = width*.5
        valid_half = np.zeros_like(valid)
        for half in (t<radius,t>=radius):
            outer_half,front,deep = outer&half,rim&half,back&half
            if outer_half.sum()<5 or min(front.sum(),deep.sum())<5:
                continue
            if (np.mean(src[outer_half]>=248.)<.85 or np.mean(src[deep]>=225.)<.65
                    or np.sum(front&(src>=level-5.))<1
                    or np.sum(deep&(d>1.6)&(src>=level-10.))<1):
                continue
            if (front&low).sum()<2 or (deep&low).sum()<2:
                continue
            valid_half |= half
        if not valid_half.any():
            continue
        # Require a direct connection to paper. A dark stroke disconnects
        # the seed and prevents a white reference from leaking past it.
        area = across&(d> -4.8)&(d<1.7)&(src>=223.)
        _,labels = cv2.connectedComponents(area.astype('uint8'),connectivity=8)
        linked = np.isin(labels,np.unique(labels[outer&area])) & area
        on_edge = linked&valid_half&(active>0.)&(src>226.)&(src<level-1.)
        on_edge &= cv2.dilate((src<204.).astype('uint8'),None)==0
        wave = _phase(np.maximum(src,230.),[])
        on_edge &= wave<.32
        if np.count_nonzero(on_edge)<3:
            continue
        fade = unit((d+1.4)/.85)*unit((1.7-d)/1.1)
        fade *= unit((src-226.)/10.)*unit((.32-wave)/.085)
        lift = np.minimum(min(8.,.70*loss),np.maximum(level-src,0.))*fade*on_edge
        if np.count_nonzero(lift>=.5)>=3:
            np.maximum(result,lift,out=result)
            ends += 1
    return result,ends
