"""Local white-paper checks when a distant corner sample meets line art."""
import numpy as np

import pixel_trace as audit
from local_screen import unit
from noisy_paper import _phase


def _white(values, minimum, fraction=.8):
    return (len(values)>=minimum and np.median(values)>=251.
            and np.mean(values>=248.)>=fraction)


def _wrap(x,y,a,valid,width):
    """Require paper on both near flanks and a dip on both inner arms."""
    arms=[]
    for d,t in ((x,y),(y,x)):
        reach=valid&(t>.5)&(t<width)
        outside=a[reach&(d> -2.)&(d<-.45)]
        if not _white(outside,6,.85):
            return
        rim=reach&(d>=.15)&(d<2.55)
        values=a[rim]
        if len(values)<10 or np.min(values)<221.:
            return
        level=float(np.median(outside))
        loss=level-np.median(values)
        affected=rim&(a<level-5.)
        # Exclude an isolated mark and broad flat changes in shade.
        if (not 5.<loss<20. or affected.sum()<5 or np.ptp(t[affected])<.52*width
                or np.std(values)<2.):
            return
        arms.append((level,loss))
    level,loss=np.mean(arms,axis=0)
    inside=(x>=.05)&(y>=.05)&(x<width)&(y<width)&valid
    depth=np.minimum(x,y)
    rim=inside&(depth<2.55)
    if np.min(a[inside])<221. or np.median(a[inside&~rim])-np.median(a[rim])<5.:
        return
    # Keep the bright interior, and fade rather than creating a new seam.
    fade=unit((depth+.55)/.7)*unit((3.1-depth)/.85)
    fade*=unit((width+.45-np.maximum(x,y))/1.55)*unit((a-221.)/12.)
    return .88*fade*np.clip(level-a,0.,min(24.,1.55*loss+4.))


def _extension(d,t,a,now,valid,width):
    """Extend a confirmed halo only along the edge carrying that same band."""
    reach=valid&(t>.45)&(t<width+1.5)
    flank=a[reach&(d> -3.25)&(d<-.65)]
    back=a[reach&(d>2.15)&(d<4.6)]
    if not _white(flank,12,.90) or not _white(back,10,.68):
        return
    level=float(np.median(flank))
    # Sample two one-pixel rows, without counting a third row on aligned edges.
    band=valid&(d>=-.5)&(d<1.5)
    # Require a link to already corrected paper further down this edge.
    link=band&(t>3.5)&(t<width+5.)&(now-a>=8.)&(now>=243.)
    if link.sum()<5 or np.ptp(t[link])<2.5:
        return
    # A pen line normally lacks a matching shoulder on the inside.
    losses=[]
    for row in (d<.5,d>=.5):
        strip=band&row&reach
        v=a[strip]
        if (len(v)<5 or np.min(v)<183. or np.mean(v<level-14.)<.70
                or np.median(v)>level-19. or np.std(v)>17.):
            return
        losses.append(level-np.median(v))
    if min(losses)<.43*max(losses) or max(losses)>59.:
        return
    # Do not cross ink between the last corroborating sample and the tip.
    barrier=t[band&(t>0.)&(t<width+1.5)&(a<183.)]
    if len(barrier):
        return
    target=(d>-.55)&(d<1.65)&(t>.12)&(t<width+.45)
    fade=unit((d+.57)/.62)*unit((1.72-d)/.55)*unit((width+.45-t)/1.4)
    fade*=unit((a-180.)/12.)*unit((t-.12)/.78)
    return .91*fade*target*np.clip(level-a,0.,min(54.,max(losses)+5.))


def refine(before,pixels,active,bar,keep,grid,limit,report,write):
    """Only measure untouched pixels after the normal halo pass."""
    from screen_tone import _profile
    valid=np.zeros_like(active,dtype=bool)
    valid[keep]=True
    eligible=valid&write&(active>0.)&(abs(before-pixels)<.001)
    if limit is not None:
        eligible &= limit>0.
    if not eligible.any():
        return pixels
    sides=_profile(pixels.shape,bar)
    width=min(float(np.clip(2.35*grid.period,6.5,8.)),.48*min(bar[3:]))
    phase=None
    out=pixels
    counts=[0]*4
    checked=0
    for k,x in enumerate(sides):
        y=sides[k-1]
        # Use the nearby white diagonal. A more distant stroke should
        # not veto the corner, but an isolated highlight is not enough.
        patch=valid&(x> -3.65)&(x<width+5.)&(y> -3.65)&(y<width+5.)
        if not np.any(patch&eligible):
            continue
        yy,xx=np.nonzero(patch)
        pos=(slice(yy.min(),yy.max()+1),slice(xx.min(),xx.max()+1))
        u,v=x[pos],y[pos]
        ok=valid[pos]
        a=before[pos]
        diag=ok&(u> -3.65)&(u<-.45)&(v> -3.65)&(v<-.45)
        core=ok&(u>2.6)&(v>2.6)&(u<width)&(v<width)
        if not _white(a[diag],6) or not _white(a[core],10,.72):
            continue
        checked+=1
        if phase is None:
            phase=_phase(before.astype('f',copy=False),[grid])
        wave=phase[pos]
        if np.median(wave[core])>.095:
            continue
        candidates=[_wrap(u,v,a,ok,width)]
        if report.get('paper_halo_pixels'):
            for d,t in ((u,v),(v,u)):
                candidates.append(_extension(d,t,a,pixels[pos],ok,width))
        lifts=[q for q in candidates if q is not None]
        if not lifts:
            continue
        delta=np.maximum.reduce(lifts)*unit((.16-wave)/.08)
        if limit is not None:
            delta*=limit[pos]
        new=a+delta
        take=eligible[pos]&(np.rint(new)>np.rint(a))
        if take.any():
            if out is pixels:
                out=pixels.copy()
            out[pos][take]=new[take]
            counts[k]=int(take.sum())
    audit.facts(corner_near_checked=checked,corner_near_counts=counts)
    count=sum(counts)
    if count:
        report.update(near_corner_pixels=count,corner_paper_pixels=count,
                      white_pixels=count,white_mean_lift=round(float((out-pixels).sum()/count),3))
    else:
        audit.reason('corner','corner_no_dip' if checked else 'corner_no_paper')
    return out
