"""Grid proposals reserved for contour fitting. Never vote on the interior."""
import cv2
import numpy as np

from adaptive_screen import _vote
from phase_match import _project, _rim
from weak_screen import WeakVotes


def _local(hp,contour):
    # Inspect a bounded set of real edge neighborhoods. Reject duplicate
    # crops, reflected padding, and ambiguous sets of independent peaks.
    points=[(s.x,s.y) for s in contour.sides if len(s.t)>=18]
    if not points:
        return
    x,y=(np.concatenate(col) for col in zip(*points))
    tiles=WeakVotes()
    size=28
    for index in np.linspace(0,len(x)-1,min(len(x),16),dtype=int):
        i,j=int(x[index])-size//2,int(y[index])-size//2
        if min(i,j)<0 or i+size>hp.shape[1] or j+size>hp.shape[0]:
            continue
        if (i,j) in tiles.tiles or not contour.valid[j:j+size,i:i+size].all():
            continue
        tiles.add(i,j,size,_vote(hp[j:j+size,i:i+size]))
    return tiles.propose()


def _supports(grid,hp,depth,valid):
    # Only original samples participate. A page frequency can be used with
    # a weak interior, but the flank model must then pass per segment.
    outside=_rim(valid,depth,grid.period)
    outer=_project(hp,outside,grid.waves,48)
    if outer is None:
        return False
    z,quality=outer
    if min(abs(z))>.42 and min(quality)>=2.1 and max(quality)>=4.:
        return True
    # Keep the full usable core of short boxes. A clipped half-period at
    # the inner limit can shift the phase estimate at low contrast.
    inner=_project(hp,valid&(depth>1.55)&(depth<max(10.,6.*grid.period)),grid.waves,24)
    if inner is None:
        return False
    w,snr=inner
    aligned=(abs(np.angle(w*z.conj(),deg=True))<35.)&(abs(z)>.32)&(abs(w)>.28)
    return bool((aligned.all() and min(quality)>1.55 and max(quality)>2.) or
                (aligned.all() and min(quality)>1.1 and min(snr)>3.) or
                np.any(aligned&(quality>3.6)&(snr>2.)))


def choose(raw,depth,contour,candidates):
    src=np.ascontiguousarray(raw,dtype='f')
    high=src-cv2.GaussianBlur(src,(0,0),1.25)
    hp=np.clip(high,-8.,8.)
    selected=[g for g in candidates if _supports(g,hp,depth,contour.valid)]
    if selected:
        return (selected[0] if len(selected)==1 else None),len(candidates)
    local=_local(high,contour)
    if local is not None and _supports(local,hp,depth,contour.valid):
        return local,len(candidates)+1
    return None,len(candidates)+int(local is not None)
