"""Detect a dark inner fringe that survives uniform inversion.

Measure on the original attenuation and the first inverse, before any
edge edits. A candidate needs a dip at a common depth along the edge,
with a return to the backing on both sides. Only fill untouched samples.
"""
from dataclasses import dataclass
import numpy as np

import pixel_trace as audit
from local_screen import unit


@dataclass
class Band:
    span: slice
    center: float
    backing: float
    inside: float
    drop: float
    depth: float
    broad: bool


def _backing(v):
    if len(v)<12:
        return
    mid=np.median(v)
    spread=np.median(abs(v-mid))
    if mid<145. or spread>6. or np.mean(abs(v-mid)>16.)>.23:
        return
    return mid,spread


def _measure(side,raw,reference,grid):
    t,d=side.t,side.d
    if side.length<12. or not np.any((d>.7)&(d<1.85)):
        return [],0
    # Nearby windows overlap, but a single outlier cannot vote twice
    # for distinct edges. All positions are in the side's local frame.
    centers=np.linspace(t[0]+4.5,t[-1]-4.5,max(1,int(np.ceil((t[-1]-t[0]-9.)/3.))+1))
    windows=np.searchsorted(t,centers[:,None]+np.array([-6.,6.]))
    out=[]
    stable=0
    for center,(start,stop) in zip(centers,windows):
        sl=slice(start,stop)
        u,z,v,g=t[sl],d[sl],reference[sl],raw[sl]
        inner=(z>=2.35)&(z<4.85)
        outer=(z>=-4.85)&(z< -1.75)
        inside=_backing(v[inner])
        if inside is None:continue
        outside=_backing(v[outer])
        if outside is None:continue
        a,sa=outside
        b,sb=inside
        if abs(a-b)>11. or (grid is not None and max(sa,sb)>4.5):
            continue
        stable+=1
        backing=a+(b-a)*np.clip((z+3.3)/6.9,0.,1.)
        loss=backing-v
        # The source itself must get darker than the covered interior.
        # A misplaced contour alone cannot pass this test.
        low=np.median(g[inner])
        center_row=(z>=.72)&(z<1.84)
        signal=center_row&(loss>6.)&(loss<43.)&(g<low-2.5)
        if signal.sum()<6 or signal.sum()<.55*center_row.sum():continue
        along=u[signal]
        if np.ptp(along)<5. or np.max(np.diff(along))>3.2:continue
        drop=float(np.median(loss[signal]))
        if not max(13.,2.5*max(sa,sb))<=drop<=34.:continue
        if np.median(abs(loss[signal]-drop))>.46*drop:continue
        # A natural shadow at the contour can leave a shallow tail after
        # inversion. Require an independent source dip on the inner shoulder.
        shoulder=(z>=1.36)&(z<1.96)
        if shoulder.sum()<3 or low-np.median(g[shoulder])<max(4.5,.038*low):
            continue
        # Reject a wide shadow, a step in shading or a trough centered
        # on the outer line. A dark tail also needs to recover promptly.
        front=(z>=-.88)&(z<.35)
        tail=(z>=2.)&(z<2.85)
        if min(front.sum(),tail.sum())<5:continue
        if np.median(loss[front])>drop*.35 or np.median(loss[tail])>.45*drop:continue
        dark=(z>.15)&(z<2.2)&(loss>5.)&(loss<43.)
        depth=float(np.average(z[dark],weights=np.minimum(loss[dark],drop)))
        if not .84<=depth<=1.68:continue
        # A single edge needs evidence in both shoulders; a one-row
        # parallel stroke is too ambiguous without another agreeing edge.
        shoulders=((z>=.34)&(z<.93),(z>=1.38)&(z<2.03))
        broad=all(q.sum()>=4 and np.median(loss[q])>.45*drop for q in shoulders)
        # A single pixel row can straddle the shoulder bins after rotation.
        # Require a wider integrated trough and a fading inner tail.
        tail=(z>=1.72)&(z<2.36)
        if broad:
            area=np.clip(loss[(z>.18)&(z<2.38)]-1.,0.,drop).sum()
            broad=(area>1.18*drop*(np.ptp(u)+.7) and
                   (tail&(loss>.22*drop)).sum()>=max(2,.36*tail.sum()))
        out.append(Band(sl,center,a,b,drop,depth,broad))
    return out,stable


def _gain(side,v,bands,peers):
    gain=np.zeros_like(v)
    approved=0
    for band in bands:
        if not band.broad and not any(abs(b.depth-band.depth)<.38 and
                .52<band.drop/b.drop<1.95 for b in peers):
            continue
        approved+=1
        sl=band.span
        t,d=side.t[sl],side.d[sl]
        target=band.backing+(band.inside-band.backing)*np.clip((d+3.3)/6.9,0.,1.)
        loss=target-v[sl]
        # Keep a gap at a stroke crossing either the fringe or its backing.
        ink=t[(abs(d)<3.8)&(loss>max(39.,band.drop*1.95))]
        distance=np.min(abs(t[:,None]-ink),axis=1) if len(ink) else 10.
        weight=unit((distance-.55)/1.1)*unit((6.-abs(t-band.center))/2.5)
        weight*=unit((d-.24)/.55)*unit((2.26-d)/.63)
        weight*=unit((loss-2.)/5.)*unit((min(45.,band.drop*2.1)-loss)/9.)
        amount=weight*np.minimum(.89*np.maximum(0.,loss-1.),min(26.,band.drop*1.17))
        gain[sl]=np.maximum(gain[sl],amount)
    return gain,approved


def _follow(side,raw,v,bands,peers,gain):
    """Check gaps along a confirmed side using shorter, nearer samples.

    Require two other edges with a similar profile. Use their typical loss
    only as a cap. Each candidate must have its own local trough and support.
    """
    if not bands or len(peers)<2:return
    depth,drop=np.median([(b.depth,b.drop) for b in bands],axis=0)
    checks=[any(abs(b.depth-depth)<.36 and .62<drop/b.drop<1.6 for b in group) for group in peers]
    if sum(checks)<2:return
    t,d=side.t,side.d
    centers=np.arange(t[0]+2.5,t[-1]-2.,2.)
    windows=np.searchsorted(t,centers[:,None]+np.array([-2.8,2.8]))
    for c,(lo,hi) in zip(centers,windows):
        sl=slice(lo,hi)
        u,z,a,g=t[sl],d[sl],v[sl],raw[sl]
        mid=abs(z-depth)<.58
        if mid.sum()<4 or np.all(gain[sl][mid]>0.):continue
        front=(z>=-1.9)&(z<.12)
        back=(z>=2.18)&(z<4.23)
        if min(front.sum(),back.sum())<6:continue
        x,y=np.median(a[front]),np.median(a[back])
        if abs(x-y)>14. or min(x,y)<173.:continue
        expected=x+(y-x)*np.clip((z+.89)/4.1,0.,1.)
        loss=expected-a
        if np.median(abs(loss[front|back]))>9.:continue
        if np.any((abs(z)<2.8)&(loss>max(54.,2.7*drop))):continue
        dip=mid&(g<np.median(g[back])-2.5)&(loss>max(6.,.4*drop))&(loss<2.4*drop)
        if dip.sum()<max(3,.52*mid.sum()) or np.ptp(u[dip])<2.1:continue
        if np.median(loss[dip])>1.95*drop:continue
        shoulder=(z>=.36)&(z<2.06)
        weight=unit((2.8-abs(u-c))/1.2)*unit((.96-abs(z-depth))/.52)
        weight*=unit((loss-4.)/6.)*unit((2.45*drop-loss)/(.65*drop))
        delta=shoulder*weight*np.clip(.76*(loss-2.),0.,min(18.,drop))
        gain[sl]=np.maximum(gain[sl],delta)


def refine(raw,reference,pixels,coverage,contour,grid,report,write):
    measured=[]
    stable=0
    for side in contour.sides:
        pos=side.y,side.x
        bands,n=_measure(side,raw[pos],reference[pos],grid)
        stable+=n
        if bands:measured.append((side,bands))
    out=pixels
    passed=count=0
    hits={}
    for side,bands in measured:
        pos=side.y,side.x
        previous=pixels[pos]
        other=[b for s,group in measured if s.index!=side.index for b in group]
        gain,n=_gain(side,reference[pos],bands,other)
        if n and grid is None and len(measured)>=3:
            _follow(side,raw[pos],reference[pos],bands,
                    [group for s,group in measured if s.index!=side.index],gain)
        passed+=n
        allowed=(write[pos]>0.)&(coverage[pos]>0.)&(abs(reference[pos]-previous)<.001)
        new=np.minimum(255.,previous+gain)
        take=allowed&(np.rint(new)>np.rint(previous))
        if take.any():
            if out is pixels:out=pixels.copy()
            out[side.y[take],side.x[take]]=new[take]
            hits[side.index]=int(take.sum())
            count+=hits[side.index]
    if count:
        report['dark_rim_pixels']=report.get('dark_rim_pixels',0)+count
    trace=audit.active()
    if trace is not None:
        f=trace.facts
        f['dark_stable']=f.get('dark_stable',0)+stable
        f['dark_passed']=f.get('dark_passed',0)+passed
        totals=f.setdefault('dark_counts',[0]*contour.count)
        for i,n in hits.items():totals[i]+=n
    return out
