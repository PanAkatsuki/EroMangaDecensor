"""Edge-preserving phase checks for the two ends of an ultra-thin rectangle."""
import math
import numpy as np
import pixel_trace as audit
from local_screen import unit
from thin_strip import phase_budget


def _residual(src, inside, depth):
    """Estimate tone from nearby interior samples of similar brightness.

    Use a bounded neighborhood, even on very long bars. The range scale is
    twice the ordinary +/-8 projection clip. Never sample across the mask.
    """
    support = inside & (depth>1.)
    y,x = np.nonzero(support)
    residual = np.zeros_like(src,dtype='f')
    center = src[y,x].astype('f')
    mass = np.ones_like(center)
    total = np.zeros_like(center)
    for j in range(-4,5):
        for i in range(-4,5):
            if not (i or j):
                continue
            yy,xx = y+j,x+i
            valid = (yy>=0)&(xx>=0)&(yy<src.shape[0])&(xx<src.shape[1])
            ids = np.flatnonzero(valid)
            ids = ids[support[yy[ids],xx[ids]]]
            delta = center[ids]-src[yy[ids],xx[ids]]
            weight = math.exp(-.5*(i*i+j*j)/1.25**2)/(1.+(delta/16.)**4)
            total[ids] += delta*weight
            mass[ids] += weight
    residual[y,x] = np.clip(total/mass,-8.,8.)
    return residual


def _along(shape,bar):
    x,y,angle,w,h = bar
    sy,sx = np.ogrid[:shape[0],:shape[1]]
    c,s = math.cos(math.radians(angle)),math.sin(math.radians(angle))
    if w>=h:
        return c*(sx+.5-x)+s*(sy+.5-y)-w*.5
    return -s*(sx+.5-x)+c*(sy+.5-y)-h*.5


def _score(project,hp,mask,grid,outer,minimum):
    sample = project(hp,mask,grid.waves,minimum)
    if sample is None:
        return
    z,snr = sample
    return (float(min(snr)),float(max(np.abs(np.angle(z/outer,deg=True)))),
            float(min(abs(z))))


def _passes(score,cutoff,deep=False):
    if score is None:
        return False
    snr,angle,amplitude = score
    return snr>=cutoff and angle<=(36. if deep else 32.) and amplitude>=(.5 if deep else .65)


def _check(project,hp,depth,inside,along,grid,outer,budget):
    margin,central,n,m = budget
    core = inside & (depth>margin)
    deep = inside & (depth>central)
    whole = _score(project,hp,core,grid,outer,n)
    center = _score(project,hp,deep,grid,outer,m)
    coherent = _passes(whole,2.7) and _passes(center,1.9,True)
    # Retain the full thresholds on a stand-alone segment. When the entire
    # grid also agrees, account for the smaller projection on each half.
    check = dict(period=float(grid.period),whole=whole,center=center,parts=[])
    for segment in (along<0.,along>=0.):
        part = core & segment
        mid = deep & segment
        first = _score(project,hp,part,grid,outer,max(20,(n+1)//2))
        second = _score(project,hp,mid,grid,outer,max(12,(m+1)//2))
        cut = max(1.9,2.7*math.sqrt(part.sum()/max(1,core.sum()))) if coherent else 2.7
        central_cut = max(1.5,1.9*math.sqrt(mid.sum()/max(1,deep.sum()))) if coherent else 1.9
        passed = _passes(first,cut) and _passes(second,central_cut,True)
        check['parts'].append(dict(snr=first,deep=second,minimum=cut,deep_min=central_cut,
                                   passed=bool(passed),samples=int(part.sum())))
    return check


def retry(src,ordinary,depth,inside,outside,grids,bar,trial_key,project,rim):
    """Keep a unique supported frequency and return just its trusted area."""
    robust = along = None
    matches = []
    for grid in grids:
        budget = phase_budget(bar[3:],grid.period)
        if budget is None:
            continue
        ref = project(ordinary,rim(outside,depth,grid.period),grid.waves)
        # The ordinary combined SNR gate needs at least 3.85 outside
        # at the minimum 2.7 inside. Require that support before retrying.
        if ref is None or min(abs(ref[0]))<.45 or min(ref[1])<3.85:
            continue
        if robust is None:
            robust = _residual(src,inside,depth)
            along = _along(src.shape,bar)
        check = _check(project,robust,depth,inside,along,grid,ref[0],budget)
        trace = audit.active()
        if trace is not None:
            trace.facts.setdefault(trial_key+'_local',[]).append(check)
        flags = tuple(part['passed'] for part in check['parts'])
        if any(flags):
            matches.append((grid,flags))
    if len(matches)!=1:
        return
    grid,flags = matches[0]
    # Only fade inside the accepted half. Never blur a selection mask into
    # the rejected side. Exclude the rim and preserve the active mask.
    margin = phase_budget(bar[3:],grid.period)[0]
    allowed = (inside & (depth>margin)).astype('f')
    if not all(flags):
        signed = -along if flags[0] else along
        allowed *= unit(signed/max(1.,.65*grid.period))
    return grid,flags,allowed
