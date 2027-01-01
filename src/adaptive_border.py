"""Measure extra attenuation along the actual contour, independently by segment.

The base inverse has already measured the opacity inside the box. Test a
transparent border against an ordinary blurred transition of the same
opacity, using unmodified raw samples. Never invert the whole image twice.
"""
import numpy as np

import engine55
import edge_transmission
import surfaces
import pixel_trace as audit
from rim_geometry import Contour


def _backing(t, d, y, x, raw, opacity, grid):
    """Estimate the signal behind the edge from both shoulders only."""
    outer=d< -1.85
    inner=d>3.1
    if min(outer.sum(),inner.sum())<12:
        return
    baseline=np.where(d<0.,raw,raw/(1.-opacity))
    anchors=outer|inner
    visible=anchors&(baseline>42.)&(baseline<265.)
    if visible.sum()<.62*anchors.sum() or min((visible&inner).sum(),(visible&outer).sum())<7:
        return
    # A low-order gradient handles the paper around line art even when
    # another part of the same box has a strong lattice.
    u=(t-t.mean())/max(1.,np.ptp(t))
    design=[np.ones_like(t),u,d/5.]
    if grid is not None and np.std(baseline[visible])>7.:
        for fx,fy in grid.waves:
            phase=2.*np.pi*(fx*x+fy*y)
            design.extend((np.sin(phase),np.cos(phase)))
    mat=np.stack(design,axis=1)
    reg=np.diag([.001]+[.08]*(len(design)-1))
    # Reweight crossings instead of interpolating across them. In a
    # concavity the contour contains only pixels belonging to this side.
    a=mat[visible]
    b=baseline[visible]
    weights=np.ones_like(b)
    for _ in range(3):
        wt=a.T*weights
        coef=np.linalg.solve(wt@a+reg,wt@b)
        residual=b-a@coef
        noise=max(1.,1.48*np.median(abs(residual)))
        weights=1./(1.+(residual/(2.2*noise+2.))**2)
    if abs(coef[1])>45. or abs(coef[2])>17. or coef[0]<96. or noise>13.:
        return
    pred=mat@coef
    for flank in (inner,outer):
        support=visible&flank
        if np.median(abs(baseline[support]-pred[support]))>max(6.,noise):
            return
    return pred,noise


def _profile(d,t,raw,pred,opacity,noise,hint):
    """Fit a soft outer transition and the additional inner darkening.

    A narrow line, an offset rectangle or an ordinary soft edge should not
    explain both a sustained transmission dip and its subsequent recovery.
    """
    valid=(pred>78.)&(pred<263.)&(raw>21.)
    a=1.-raw/np.maximum(pred,1.)
    valid &= (a>-.15)&(a<min(.93,opacity+.38))
    core=(d>.27)&(d<2.55)
    if (valid&core).sum()<max(12,.60*core.sum()):
        return
    threshold=max(.036,1.7*noise/np.median(pred[core&valid]))
    # The source must actually be darker than its covered backing. A
    # different width or subpixel offset alone never gives that evidence.
    dip=valid&core&(a>opacity+threshold)
    if dip.sum()<max(7,.18*core.sum()) or np.ptp(t[dip])<.48*np.ptp(t):
        return
    # A shadow extends into the outside reference. A one-row line lacks
    # the second shoulder, even when aligned to the pixel lattice. Reject
    # either before attempting a more expensive joint fit.
    front=valid&(d> -2.25)&(d< -1.14)
    back=valid&(d>1.43)&(d<2.43)
    if min(front.sum(),back.sum())<6:
        return
    if np.median(a[back])-opacity<.019:
        return
    if np.median(a[front]-opacity*engine55.cdf(d[front]/.53))>.014:
        return
    support=valid&(d>=-1.45)&(d<3.4)
    loc=np.flatnonzero(support)
    if len(loc)<24:
        return
    # Penalize an unconstrained expansion into the neighboring paper.
    # Search the onset and width together so an early dip cannot push
    # the fitted outer contour outwards.
    offsets=np.array([-.36,-.18,0.,.18,.36])
    widths=np.array([1.05,1.45,1.9,2.45])
    shifts,blur=np.meshgrid(offsets,[.34,.53,.75])
    z=(d[loc]-shifts.ravel()[:,None])/blur.ravel()[:,None]
    cover=engine55.cdf(z)
    base=opacity*cover
    shape=cover[:,None,:]-engine55.cdf(z[:,None,:]-widths[None,:,None]/blur.ravel()[:,None,None])
    # Clip gross outliers when fitting the extra opacity. A single ink
    # crossing cannot drive the local border correction.
    excess=a[loc]-base
    cap=min(.30,.92-opacity)
    gain=(shape*np.clip(excess[:,None,:],-.12,cap)).sum(axis=2)/np.maximum(1.,(shape*shape).sum(axis=2))
    gain=np.clip(gain,0.,cap)
    scale=max(.03,2.*noise/180.)
    def loss(delta):
        return np.mean(np.minimum(abs(delta),3.*scale),axis=-1)
    errors=loss(excess[:,None,:]-gain[:,:,None]*shape)
    i,j=np.unravel_index(np.argmin(errors),errors.shape)
    stripe=shape[i,j]
    alpha=gain[i,j]
    simple=loss(excess).min()
    if (alpha<max(.055,threshold) or errors[i,j]>.74*simple
            or simple-errors[i,j]<.008 or errors[i,j]>max(.034,1.4*noise/155.)):
        return
    tail=valid&(d>2.63)&(d<3.66)
    if tail.sum()<6:
        return
    tail_z=(d[tail]-shifts.ravel()[i]-widths[j])/blur.ravel()[i]
    if np.median(a[tail]-opacity-alpha*(1.-engine55.cdf(tail_z)))>.014:
        return
    # Alternate short runs along the side. Historical explicit border
    # markings only relax agreement, never replace the local measurement.
    fold=np.floor((t[loc]-t.min())/3.).astype(int)%2==0
    for group in (fold,~fold):
        focus=(stripe>.35)&group
        if focus.sum()<4:
            return
        ratio=np.median(excess[i,focus]/stripe[focus])/alpha
        tolerance=.52 if hint=='edge' else .42
        if abs(1.-ratio)>tolerance:
            return
    # Preserve a real shadow extending into the interior, and reject
    # isolated defects that match only the center of a model profile.
    residual=excess[i]-alpha*stripe
    trusted=(stripe>.25)&(abs(residual)<max(.046,2.*noise/165.))
    if trusted.sum()<.68*(stripe>.25).sum():
        return
    return loc,base[i]+alpha*stripe,stripe


def _estimate(side,sl,raw,pixels,opacity,grid,hint,*,flat=False):
    t,d,y,x=side.t[sl],side.d[sl],side.y[sl],side.x[sl]
    g=raw[sl]
    fit=_backing(t,d,y,x,g,opacity,grid)
    if fit is None:
        return
    pred,noise=fit
    solution=_profile(d,t,g,pred,opacity,noise,hint)
    if solution is None:
        return
    if flat:
        # A single aligned row of ink can satisfy the sampled tail of a
        # border profile. Check for extra absorption on the preceding row
        # too. A bright outer overshoot belongs to the signed rim check.
        start=(d>.14)&(d<1.18)
        front=(d> -1.75)&(d<-.73)
        if start.sum()>=6:
            base=pred[start]*(1.-opacity*engine55.cdf(d[start]/engine55.SIGMA))
            if np.median(base-g[start])<max(1.65,.56*noise):
                return
        if front.sum()>=6 and np.median(g[front]-pred[front])>max(3.5,.8*noise):
            return
    loc,alpha,stripe=solution
    old=pixels[sl][loc]
    new=g[loc]/(1.-alpha)
    # Correct transmission, not the underlying pattern. Never overwrite
    # unrelated foreground, clipped highlights or crossing dark strokes.
    error=pred[loc]-old
    fit_error=abs(pred[loc]-new)
    trust=engine55.unit((old-38.)/45.)*engine55.unit((266.-new)/9.)
    trust*=engine55.unit((max(21.,noise*3.4)-fit_error)/max(10.,noise*1.8))
    trust*=engine55.unit((stripe-.02)/.13)
    step=np.sign(error)*np.minimum(np.maximum(0.,np.sign(error)*(new-old)),abs(error))
    result=np.zeros_like(t)
    result[loc]=step*trust
    return result


def analyze_contour(raw,pixels,coverage,contour,opacity,report,*,edge_hint=None,grid=None,write=None):
    """The caller supplies either the whole rectangle or a padded polygon tile."""
    checked=accepted=count=0
    used=set(report.get('border_sides',()))
    result=pixels
    if report.get('v2_algorithm')==surfaces.GRID:
        result=edge_transmission.refine(raw,pixels,coverage,contour,opacity,report,write,grid)
        audit.record('transmission',result)
    if not .12<opacity<.85:
        if result is not pixels:
            contour.border_fixed=result!=pixels
        return result
    for side in contour.sides:
        t=side.t
        if len(t)<84 or np.ptp(t)<10. or side.d.max()<=3.1:
            continue
        pos=side.y,side.x
        allowed=(coverage[pos]>0.)&(side.d> -1.45)&(side.d<3.4)
        if result is not pixels:
            allowed&=result[pos]==pixels[pos]
        if write is not None:
            allowed&=write[pos]>0.
        if not allowed.any():
            continue
        span=min(float(np.ptp(t)),24. if grid is None else np.clip(6.*grid.period,24.,40.))
        centers=np.linspace(t[0]+span*.5,t[-1]-span*.5,1+int(np.ceil(2.5*(np.ptp(t)-span)/span)))
        src=raw[pos].astype(float)
        base=pixels[pos]
        weight,delta=np.zeros_like(t),np.zeros_like(t)
        for mid in centers:
            a,b=np.searchsorted(t,(mid-.5*span,mid+.5*span))
            sl=slice(a,b)
            if not allowed[sl].any():
                continue
            checked+=1
            step=_estimate(side,sl,src,base,opacity,grid,edge_hint,
                           flat=report.get('v2_algorithm')=='flat')
            if step is None:
                continue
            blend=engine55.unit(1.-abs(t[sl]-mid)*2./span)
            delta[sl]+=step*blend
            weight[sl]+=blend
            accepted+=1
        change=delta/np.maximum(.48,weight)
        new=np.clip(base+change,0.,255.)
        take=allowed&(np.rint(base)!=np.rint(new))
        if take.any():
            if result is pixels:
                result=pixels.copy()
            result[side.y[take],side.x[take]]=new[take]
            used.add(side.index)
            count+=int(take.sum())
    if result is not pixels:
        contour.border_fixed=result!=pixels
    report['border_checked']=report.get('border_checked',0)+checked
    report['border_windows']=report.get('border_windows',0)+accepted
    report['border_sides']=sorted(used)
    report['border_pixels']=report.get('border_pixels',0)+count
    audit.record('border',result)
    return result


def analyze(frame,block):
    """Calibrate the base inversion once, before texture and paper recovery."""
    import inner_tone
    if not frame.v2 or not frame.uniform or inner_tone.changed(frame.box) or not block.opacity:
        return block
    contour=Contour(frame.raw.shape,frame.keep,frame.bar,frame.grid)
    frame.rim_contour=contour
    write=np.zeros_like(frame.raw,bool)
    write[frame.keep]=frame.writable(block.coverage)
    base=block.pixels
    if block.edge_prior is not None:
        # The older high-contrast correction is only a candidate. Reuse
        # its unadjusted reference and keep it for unclaimed locations.
        pos,prior=block.edge_prior
        base=base.copy()
        base[pos]=prior
    fixed=analyze_contour(frame.raw,base,block.coverage,contour,block.opacity,frame.report,
                          edge_hint=frame.edge_hint,grid=frame.grid,write=write)
    if fixed is not base:
        if block.edge_prior is not None:
            remain=~contour.border_fixed[pos]
            if remain.any():
                ids=tuple(a[remain] for a in pos)
                block.edge_prior=ids,prior[remain]
                fixed[ids]=block.pixels[ids]
            else:
                block.edge_prior=None
        block.pixels=fixed
    return block
