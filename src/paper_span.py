"""Local white paper along a clear section of an otherwise busy edge."""
import cv2
import numpy as np
import pixel_trace as audit

from local_screen import unit
from noisy_paper import _phase


def _measure(z,t,d,x,y,grid):
    # The immediate exterior must be clean paper. Use the longer sample
    # when possible, falling back to the near strip if ink cuts across it.
    for stop in (5.7,4.25):
        outer = (d < -1.7)&(d > -stop)
        a = z[outer]
        if len(a)>=12 and np.mean(a>=247.)>=.88 and np.median(a)>=251.:
            break
    else:
        return
    level = float(np.median(a))
    edge = z[(d>-.6)&(d<1.)]
    if len(edge)<6 or np.mean(edge<202.)>.12:
        return
    # Verify a second row inside the mask so a rim alone cannot qualify.
    for stop in (4.8,3.85,3.35):
        check = (d>1.2)&(d<stop)
        core = check&(z>=220.)
        if core.sum()>=12 and core.sum()>=.84*check.sum():
            break
    else:
        return
    vals = z[core]
    loss = level-float(np.median(vals))
    if not 5.0<loss<22.:
        return
    dim = np.percentile(vals,90)<level-9.
    edge_loss = level-np.median(edge)
    if edge_loss<max(5.,.67*loss):
        return
    # If even the highlights are gray, require a distinct trough right at
    # the contour. A uniformly gray fill cannot serve as its own reference.
    # The relaxed highlight test also needs a known period to veto pale dots.
    if dim and (grid is None or edge_loss-loss<max(4.,.20*loss)):
        return
    halves = t<np.median(t[core])
    for half in (halves,~halves,d<2.55,d>=2.55):
        part = z[core&half]
        if len(part)<4 or level-np.median(part)<max(2.5,.34*loss):
            return
    # Protect genuine gray steps, highlights in a gradient and pale screens.
    residual = (vals-np.median(vals)).clip(-14.,14.)
    energy = np.mean(residual**2)
    if not 4.<energy<100.:
        return
    if dim:
        near,far = z[core&(d<2.55)],z[core&(d>=2.55)]
        if energy<12. or abs(np.median(near)-np.median(far))>5.:
            return
    if grid is not None:
        power = sum(abs(np.mean(residual*np.exp(2j*np.pi*(fx*x[core]+fy*y[core]))))**2
                    for fx,fy in grid.waves)
        if 2.*power>.39*energy:
            return
    return level,loss,stop,dim


def _spans(src,side,shift,grid):
    # Side samples are ordered by tangential position, also on polygons.
    t,d,y,x = side.t,side.d-shift,side.y,side.x
    z = src[y,x]
    if (z[d< -1.7]>250.).sum()<11 or (z[d>1.2]>220.).sum()<12:
        return
    # Preselect bright stretches before doing the more expensive fits.
    centers = np.arange(np.ceil(t[0])+2.,t[-1]-1.,1.)
    for radius in (5.,3.):
        lo,hi = np.searchsorted(t,[centers-radius,centers+radius])
        def count(mask):
            total = np.r_[0,np.cumsum(mask)]
            return total[hi]-total[lo]
        good = count((d< -1.7)&(z>=247.))>=11
        good &= count((d>1.2)&(d<4.8)&(z>=220.))>=12
        good &= count((d>1.2)&(d<4.8)&(z>=220.)&(z<250.))>=6
        for k in np.flatnonzero(good):
            s = slice(lo[k],hi[k])
            fit = _measure(z[s],t[s],d[s],x[s],y[s],grid)
            if fit is not None:
                yield centers[k],radius,fit


def _paired_spans(candidates):
    """Require matching losses on distinct sides, away from a shared corner."""
    accepted = set()
    for side,windows in candidates.items():
        for cx,cy,seed in windows:
            level,loss = seed[-2:]
            for other,peers in candidates.items():
                if side==other:
                    continue
                if any((cx-x)**2+(cy-y)**2>=12.**2 and abs(level-p[-2])<=3.
                       and abs(loss-p[-1])<=.20*min(loss,p[-1]) for x,y,p in peers):
                    accepted.add(side)
                    yield seed
                    break
    trace = audit.active()
    if trace is not None:
        audit.facts(span_candidates=trace.facts.get('span_candidates',0)+len(candidates),
                    span_paired=trace.facts.get('span_paired',0)+len(accepted))


def refine(pixels,active,grid,contour,report,write=None):
    src = np.ascontiguousarray(pixels,dtype='f')
    offsets = report.get('edge_fit_px') if contour.depth is None else None
    seeds = []
    candidates = {}
    phase = None
    for side in contour.sides:
        shift = offsets[side.index][0] if offsets is not None else 0.
        spans = list(_spans(src,side,shift,grid))
        if len(spans)<2 or np.ptp([s[0] for s in spans])<1.9:
            continue
        if phase is None:
            phase = _phase(src,[grid] if grid is not None else [])
        verified = []
        for center,radius,(level,loss,stop,dim) in spans:
            lo,hi = np.searchsorted(side.t,[center-radius,center+radius])
            y,x = side.y[lo:hi],side.x[lo:hi]
            d = side.d[lo:hi]-shift
            # A pale screen can be nearly white. Check periodicity on
            # the unmasked side, where noise has not been amplified.
            if grid is not None:
                wave = phase[y,x]
                if wave[d< -1.7].mean()>.14 or wave[(d>-.6)&(d<1.)].mean()>.14:
                    continue
            take = (side.d[lo:hi]>-1.45)&(d> -1.45)&(d<stop)
            verified.append((center,radius,dim,(y[take],x[take],d[take],level,loss)))
        # A dim stretch must never supply the missing vote for a normal one.
        positions = {False:set(),True:set()}
        for center,_,dim,_ in verified:
            positions[dim].add(center)
        for center,radius,dim,seed in verified:
            # Require a second corroborating stretch at least two bins away.
            peers = positions[dim]
            if not any(center+i in peers or center-i in peers for i in range(2,int(radius)+2)):
                continue
            if dim:
                y,x = seed[:2]
                candidates.setdefault(side.index,[]).append((x.mean(),y.mean(),seed))
            else:
                seeds.append(seed)
    if candidates:
        seeds.extend(_paired_spans(candidates))
    if not seeds:
        audit.reason('span','span_unpaired' if candidates else 'span_missing')
        return pixels
    # Grow only through connected highlights. Neither a line nor one
    # isolated bright screen dot should transmit the estimated correction.
    ink = cv2.dilate((src<170.).astype('uint8'),None)>0
    editable = contour.valid&(active>0.)
    bright = cv2.blur((src>=220.).astype('f'),(3,3))
    paper = editable&(src>219.)&(bright>=.65)&(phase<.25)
    strength = np.zeros_like(src)
    level_map = np.zeros_like(src)
    edge = np.zeros_like(src)
    for y,x,d,level,loss in seeds:
        valid = paper[y,x]&(d>1.15)
        y0,x0 = y[valid],x[valid]
        strength[y0,x0] = np.maximum(strength[y0,x0],loss)
        level_map[y0,x0] = np.maximum(level_map[y0,x0],level)
        rim = (d<=1.4)&editable[y,x]&~ink[y,x]&(src[y,x]>202.)
        iy,ix = y[rim],x[rim]
        fade = unit((d[rim]+1.45)/.85)*unit((src[iy,ix]-202.)/13.)
        fade *= unit((.28-phase[iy,ix])/.12)
        amount = np.clip(level-src[iy,ix],0.,min(41.,2.1*loss+11.))
        edge[iy,ix] = np.maximum(edge[iy,ix],.94*fade*amount)
    for _ in range(4):
        strength = np.maximum(strength,cv2.dilate(strength,None)*.8*paper)
        level_map = cv2.dilate(level_map,None)*paper
    fade = unit((bright-.62)/.27)*unit((src-219.)/13.)*unit((.25-phase)/.11)
    fade *= unit((strength-1.)/3.)
    delta = np.maximum(edge,.94*fade*np.clip(level_map-src,0.,strength+9.))
    if write is not None:
        delta *= write
    result = pixels+delta
    count = int(np.count_nonzero(np.rint(result)!=np.rint(pixels)))
    if not count:
        audit.reason('span','span_protected')
        return pixels
    report['side_paper_pixels'] = report.get('side_paper_pixels',0)+count
    return result
