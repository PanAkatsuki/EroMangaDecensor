"""Late, box-local screen detection for rectangles without a full-size core."""
import math
import cv2
import numpy as np

import adaptive_screen
import pixel_trace as audit
import surfaces
import thin_strip
from local_screen import _gap
from weak_screen import WeakVotes


def _bounded(frame):
    # Existing primary grids, larger boxes and edited inner polygons stay out.
    sides=frame.bar[3:]
    return (frame.mode==surfaces.GRID and frame.uniform and not frame.modified
            and frame.grid is None and min(sides)>=6.5 and max(sides)<=28.
            and thin_strip.capacity(sides,1.)>=32.)


def eligible(frame):
    # Preserve the full-lattice fallback for boxes lacking a 96-sample core.
    return _bounded(frame) and thin_strip.capacity(frame.bar[3:],2.5)<96.


def can_search(frame):
    # A slightly larger box may have enough samples but no page frequency.
    # In V2 it may search for a candidate for the local retry only.
    return _bounded(frame) if frame.v2 else eligible(frame)


def _propose(hp,valid,depth,sides,grids):
    # Two even FFT window sizes follow the geometric mean of the sides.
    # Keep each scale independent and never vote with reflected padding.
    size=round(math.sqrt(math.prod(sides)))
    large=min(32,max(20,2*size))
    small=max(16,2*round(.4*large))
    y,x=np.nonzero(depth>0.)
    if not len(y):return
    cy,cx=int(round(y.mean())),int(round(x.mean()))
    sizes=[]
    fits=[]
    for n in (large,small):
        votes=WeakVotes()
        step=math.ceil(n/4.)
        for j in (-step,0,step):
            for i in (-step,0,step):
                t,l=cy+j-n//2,cx+i-n//2
                if min(t,l)<0 or t+n>hp.shape[0] or l+n>hp.shape[1]:continue
                if not valid[t:t+n,l:l+n].all():continue
                votes.add(l,t,n,adaptive_screen._vote(hp[t:t+n,l:l+n]))
        fit=votes.propose()
        sizes.append((n,fit.votes if fit else 0,len(votes.tiles)))
        if fit:fits.append(fit)
    audit.facts(small_windows=sizes)
    if not fits:return
    # A period seen only in the surroundings must still pass independent
    # interior tests. Never use the candidate for metering or as a page vote.
    best=max(fits,key=lambda g:g.votes)
    tol=min(.014,.04/best.period)
    if any(_gap(best.waves,g.waves)>tol for g in fits):
        return
    peers=[g for g in grids if _gap(best.waves,g.waves)<=tol]
    if len(peers)>1 or (not peers and len(fits)<2 and best.votes<5):
        return
    source=peers[0] if peers else best
    audit.facts(small_peer=bool(peers))
    return adaptive_screen.Lattice(source.waves,best.votes,best.windows)


def _budget(sides,p):
    margin=max(1.,.38*p)
    middle=max(margin+.55,.61*p)
    area=thin_strip.capacity(sides,margin)
    deep=thin_strip.capacity(sides,middle)
    n=min(96,math.ceil(max(32.,3.5*p*p,.62*area)))
    m=min(96,math.ceil(max(18.,2.*p*p,.55*deep)))
    return margin,middle,n,m


def candidate(frame,depth,grids):
    raw=np.ascontiguousarray(frame.raw,dtype='f')
    hp=raw-cv2.GaussianBlur(raw,(0,0),1.25)
    valid=np.zeros(raw.shape,bool)
    valid[frame.keep]=True
    fit=_propose(hp,valid,depth,frame.bar[3:],grids)
    if fit is None:
        audit.reason('verify','small_missing')
    return fit,raw,hp


def verify(frame,depth,inside,outer,grids,*,retry=None):
    from phase_match import _agrees
    fit,raw,hp=candidate(frame,depth,grids)
    if fit is None:
        return
    budget=_budget(frame.bar[3:],fit.period)
    margin,_,n,_=budget
    # The inner high-pass must not sample the exterior. In particular a
    # blank core surrounded by a regular screen must stay blank.
    core=(inside&(depth>margin)).astype('f')
    mass=cv2.GaussianBlur(core,(0,0),1.25)
    mean=cv2.GaussianBlur(raw*core,(0,0),1.25)/np.maximum(mass,1.e-6)
    hp[inside]=(raw-mean)[inside]
    if not _agrees(np.clip(hp,-8.,8.),depth,inside,outer,fit,small_budget=budget):
        if retry is not None:
            retry.append(fit)
            return
        audit.reason('verify','phase_mismatch')
        return
    return fit,margin,n


def local_filter(pixels,limit,depth,outer,fit,required,report):
    """If broad noise estimates lack support, compare to the nearest clean ring.

    Both regions must fit the same two-direction screen on a smooth local
    tone. Only attenuate excess residuals in the interior, never copy the rim.
    """
    from local_screen import unit
    core=limit>0.
    ring=outer&(depth< -1.75)&(depth> -max(4.,1.5*fit.period))
    if core.sum()<required or ring.sum()<48:
        return pixels
    def model(zone):
        y,x=np.nonzero(zone)
        phase=2.*np.pi*(np.column_stack((x,y))@np.asarray(fit.waves).T)
        basis=np.column_stack((np.ones(len(x)),x-x.mean(),y-y.mean(),np.cos(phase),np.sin(phase)))
        samples=pixels[zone].astype(float)
        coef,_,_,sv=np.linalg.lstsq(basis,samples,rcond=None)
        if sv[-1]<.02*sv[0] or np.linalg.norm(coef[1:3])>2.5:
            return
        residual=samples-basis@coef
        wave=coef[3:5]+1j*coef[5:]
        if min(abs(wave))<3. or max(abs(residual))>28.:
            return
        return coef[0],wave,residual,np.std(residual)
    a,b=model(ring),model(core)
    if a is None or b is None:return pixels
    tone,wave,delta,sigma=b
    ratio=wave/a[1]
    if (abs(tone-a[0])>10. or max(abs(np.angle(ratio,deg=True)))>20.
            or min(abs(ratio))<.65 or max(abs(ratio))>1.55):
        return pixels
    strength=unit((sigma-1.3*a[3]-.9)/2.5)
    if strength<=0.:return pixels
    src=pixels[core]
    protect=unit((src-45.)/36.)*unit((252.-src)/16.)*unit((24.-abs(delta))/10.)
    shift=np.clip(-.82*strength*delta,-7.,7.)*limit[core]*protect
    out=pixels.copy()
    out[core]=src+shift
    changed=np.rint(out)!=np.rint(pixels)
    if not changed.any():return pixels
    report.update(phase_pixels=int(changed.sum()),small_grid_local=True,
                  phase_rim_pixels=int(np.sum(changed&(depth<3.))),phase_paper_pixels=0)
    return out
