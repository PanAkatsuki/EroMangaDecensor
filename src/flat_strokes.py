"""Review ambiguous Flat line guards without filtering across a real pen stroke."""
import numpy as np

from engine55 import SIGMA, cdf
from flat_seam import _background
from flat_review import _shoulders


def _crosses(t,d,anchors,i):
    """Project ridges from both shoulders to the candidate in tangent space."""
    # A line may enter and leave at a slant. A pair of shoulder pixels
    # whose segment passes through the target protects antialiasing too.
    a=np.flatnonzero(anchors&(d<0))
    b=np.flatnonzero(anchors&(d>0))
    # A steep stroke can reach a corner before its opposite shoulder.
    # Preserve it when its continuation would leave this edge's samples.
    if min(t[i]-t[0],t[-1]-t[i])<8.5:
        q=np.flatnonzero(anchors)
        slope=(t[q]-t[i])/(d[q]-d[i])
        z=t[i]-slope*(np.sign(d[q])*2.3+d[i])
        ends=(abs(slope)<3.35)&((z<t[0]+.4)|(z>t[-1]-.4))
        if ends.sum()>=2:
            return True
    if not len(a) or not len(b):
        return False
    f=(d[i]-d[a,None])/(d[b]-d[a,None])
    at=t[a,None]+f*(t[b]-t[a,None])
    return bool(np.any(abs(at-t[i])<1.2))


def _propose(t,d,raw,base,final,open_mask,guard,opacity,ids):
    fit=_background(t,d,base)
    if fit is None:
        fit=_shoulders(d,base)
    if fit is None:
        return
    pred,err,noise,good=fit
    # Ink must remain protected even in neighborhoods where the outer
    # samples are lighter than the local backing due to ringing.
    ridges=((d< -2.15)|(d>2.45))&(err>max(10.,noise*1.45))
    anchors=ridges&(guard|(err>max(20.,noise*2.)))
    excess=raw-pred*(1.-opacity*cdf(d/SIGMA))
    front=(d> -1.52)&(d<-.26)
    back=(d>.28)&(d<1.95)
    moved=final-base
    donor=back&open_mask&~guard&(moved>2.5)&(err>3.)&(err<58.)
    donor&=(excess< -1.75)&(abs(pred-final)<abs(err))
    # Grade the mask by geometry and contrast independently of whether
    # this window has enough ring evidence to authorize a correction.
    candidates=[k for k in ids if 3.<err[k]<min(74.,pred[k]*.38)
                and not _crosses(t,d,anchors,k)]
    if not candidates:
        return
    moves=np.zeros(len(candidates))
    if (donor.sum()<4 or np.ptp(t[donor])<4. or front.sum()<6 or
            np.median(excess[front])<max(1.6,.52*noise)):
        return candidates,moves
    for idx,k in enumerate(candidates):
        near=abs(t-t[k])<7.5
        peers=donor&near&(abs(d-d[k])<.58)
        if peers.sum()<3 or np.ptp(t[peers])<3.:
            continue
        # Require evidence on each side along the edge. At the end of
        # a strip the inward half must itself have two separate groups.
        both=t[peers].min()<t[k]<t[peers].max()
        if not both and (peers.sum()<4 or np.ptp(t[peers])<4.):
            continue
        halo=front&near&(excess>max(1.2,.37*noise))
        if halo.sum()<3 or np.ptp(t[halo])<3. or excess[k]>-1.6:
            continue
        if any((near&good&flank).sum()<5 for flank in (d<0,d>0)):
            continue
        common=np.median(err[peers])
        if err[k]>1.75*common+14.:
            continue
        # Transfer just the recurring part of the dark lobe. The cap
        # leaves at least half of the pixel's own contrast intact.
        moves[idx]=min(.5*err[k], .62*np.median(moved[peers]), 14.)
    return candidates,moves


def refine(raw,base,final,opacity,contour,allowed,protected,report):
    output=final
    active=(allowed>0)&protected
    total=int(active.sum())
    checked=accepted=soft=changed=0
    sides=set(report.get('flat_strokes_sides',()))
    if total and contour is not None and .12<opacity<.86:
        for side in contour.sides:
            pos=side.y,side.x
            t,d=side.t,side.d
            candidates=active[pos]&(d>.18)&(d<2.05)&(base[pos]>85.)
            if not candidates.any():
                continue
            # Target intervals are disjoint. Supporting windows overlap
            # but always read the same frozen pre-review signal.
            cells=np.floor(t/5.)
            for cell in np.unique(cells[candidates]):
                mid=cell*5.+2.5
                lo,hi=np.searchsorted(t,[mid-21.,mid+21.])
                sl=slice(lo,hi)
                ids=np.flatnonzero(candidates[sl]&(cells[sl]==cell))
                p=side.y[sl],side.x[sl]
                checked+=1
                result=_propose(t[sl]-mid,d[sl],raw[p],base[p],final[p],
                                allowed[p]>0,protected[p],opacity,ids)
                if result is None:
                    continue
                selected,move=result
                soft+=len(selected)
                ix=lo+np.asarray(selected)
                selected_pos=side.y[ix],side.x[ix]
                before=final[selected_pos]
                after=np.minimum(before+move,255.)
                take=np.rint(after)!=np.rint(before)
                if not take.any():
                    continue
                if output is final:
                    output=final.copy()
                output[side.y[ix[take]],side.x[ix[take]]]=after[take]
                sides.add(int(side.index))
                accepted+=1
                changed+=int(take.sum())
    report['flat_strokes_sides']=sorted(sides)
    for name,value in (('pixels',changed),('windows',accepted),('checked',checked),
                       ('hard',total-soft),('soft',soft)):
        key='flat_strokes_'+name
        report[key]=report.get(key,0)+value
    return output
