"""Detect a faint, localized dark band on otherwise untreated halftone edges."""
import numpy as np

from local_screen import unit
from paired_rim import _continues


def _fit(basis, penalty, values):
    # Downweight ink, then progressively reject unrelated crossings.
    prior = unit((values-53.)/68.)
    w = prior
    for _ in range(4):
        mat = basis.T*w
        coef = np.linalg.solve(mat@basis+penalty, mat@values)
        error = values-basis@coef
        w = prior/(1.+(error/19.)**2)
    noise = np.sqrt(w@(error**2)/max(1.,w.sum()))
    residual = basis[:,:-2]@coef[:-2]-values
    return coef,noise,residual,w


def _measure(t,d,waves,before,after,period,offset=0.):
    if len(d)<86 or np.ptp(t)<5.*period:
        return
    # Separate a smooth tone along the side, a slope across it, a
    # persistent tone step and the two measured screen waves.
    spacing = max(5.,1.6*period)
    knots = np.arange(t.min(),t.max()+spacing,spacing)
    cols = [np.maximum(0.,1.-abs(t-k)/spacing) for k in knots]
    cols.extend((d/3.,np.clip(d,-.55,.55)))
    moved = d-offset
    shape = np.exp(-.5*(moved/.68)**2)
    basis = np.column_stack([*cols,waves,-shape,-shape*moved/.68])
    penalty = np.eye(basis.shape[1])*.035
    penalty[len(knots)+1,len(knots)+1] = .7
    # The derivative gives the subpixel center without moving the box.
    coef,noise,res,w = _fit(basis,penalty,after)
    peak = coef[-2]
    if not max(4.,.57*noise)<peak<29. or noise>19. or abs(coef[-1])>1.28*peak:
        return
    if abs(coef[-7])>19. or np.linalg.norm(coef[-6:-2])<8.:
        return
    if not offset and abs(coef[-1])>.48*peak:
        return _measure(t,d,waves,before,after,period,np.clip(.68*coef[-1]/peak,-.5,.5))
    center = offset+.68*coef[-1]/peak
    if abs(center)>.75:
        return
    distance = abs(d-center)
    core = distance<.68
    def supported(area,minimum,count):
        mass = w[area].sum()
        return mass>=count and w[area]@res[area]>=mass*minimum
    # Both halves and alternating groups of dots must agree. An isolated
    # stroke or a single dark dot should not move the entire segment.
    for split in (t<t.mean(),np.floor((t-t.min())/period)%2==0):
        for half in (split,~split):
            if not supported(core&half,max(2.,.26*peak),4.):
                return
    if not supported((distance>.58)&(distance<1.26),.20*peak,9.):
        return
    first,sigma,_,_ = _fit(basis,penalty,before)
    if not max(5.,.56*sigma,.60*peak)<first[-2]<36.:
        return
    initial = offset+np.clip(.68*first[-1]/first[-2],-.5,.5)
    if abs(initial-center)>.48 or abs(first[-1])>1.3*first[-2]:
        return
    # Estimate only the remaining dip. Already restored brightness is
    # reflected in the second measurement, not added to the first.
    amount = .82*min(peak,first[-2],17.)
    strong = peak>max(9.,.98*noise) and first[-2]>.8*sigma
    # Check if a curved shadow or a stroke crossing the edge explains
    # the same dip when given competing terms in the regression.
    along = 2.*(t-t.mean())/np.ptp(t)
    test = np.column_stack((basis[:,:-2],(d/3.)**2,along*d/3.,along*basis[:,-1],basis[:,-2:]))
    reg = .035*np.eye(test.shape[1])
    reg[len(knots)+1,len(knots)+1] = .7
    other,_,_,_ = _fit(test,reg,after)
    curvature = other[-2]/peak
    drift = abs(other[-3])/peak
    if not .35<curvature<1.65 or drift>.8:
        return
    strong = strong or (peak>max(9.,.85*noise) and first[-2]>peak and drift<.3
                        and .65<curvature<1.25)
    amount *= min(1.,curvature/.55)*min(1.,(1.-drift)/.45)
    return center,amount,res,w,strong


def _side(side,before,pixels,grid,shift,valid):
    y,x,t = side.y,side.x,side.t
    d = side.d-shift
    span = np.clip(8.7*grid.period,23.,40.)
    if side.length<span or len(t)<86:
        return
    indices = np.flatnonzero((abs(d)<3.65)&(side.end>1.9))
    if len(indices)<86:
        return
    phase = (2.*np.pi)*np.column_stack((x[indices],y[indices]))@np.asarray(grid.waves).T
    waves = np.column_stack((np.sin(phase),np.cos(phase)))
    old,new = before[y,x],pixels[y,x]
    count = 1+int(np.ceil(4.*(side.length-span)/span))
    centers = np.linspace(.5*span,side.length-.5*span,count)
    records = {}
    for k,mid in enumerate(centers):
        a,b = np.searchsorted(t[indices],(mid-.5*span,mid+.5*span))
        q = indices[a:b]
        fit = _measure(t[q],d[q],waves[a:b],old[q],new[q],grid.period)
        if fit is not None:
            records[k] = q,fit
    if not records or _continues(before,side,shift,grid,valid):
        return
    gain = np.zeros_like(d)
    hits = 0
    for k,(q,(center,amount,res,w,strong)) in records.items():
        if not strong and not any(j in records and abs(records[j][1][0]-center)<.48 for j in (k-1,k+1)):
            continue
        # Cap overlapping windows by the strongest supported estimate.
        fade = unit((.5*span-abs(t[q]-centers[k]))/(.29*span))
        expected = amount*np.exp(-.5*((d[q]-center)/.68)**2)
        guard = unit((w-.08)/.52)*unit((np.minimum(old[q],new[q])-94.)/55.)
        delta = np.minimum(expected,np.maximum(0.,res-.5))
        gain[q] = np.maximum(gain[q],fade*guard*delta)
        hits += 1
    if hits:
        return gain*unit((side.end-2.)/2.5),hits


def refine(before,pixels,active,grid,contour,bar,alpha,report,limit):
    if (min(bar[3:])<max(15.,4.25*grid.period) or not .16<alpha<.82
            or grid.votes<max(5,.36*grid.windows) or not report.get('phase_pixels')):
        return pixels
    shifts = report.get('edge_fit_px')
    if shifts is None or any(report.get(k) for k in (
            'initial_edge_selected','inverse_pixels','tone_rim_pixels','phase_edge_pixels',
            'segment_pixels','paper_edge_pixels','paper_halo_pixels','side_paper_pixels',
            'white_pixels','corner_paper_pixels','strip_candidate')):
        return pixels
    out = pixels
    changes = []
    for side in contour.sides:
        result = _side(side,before,pixels,grid,shifts[side.index][0],contour.valid)
        if result is None:
            continue
        gain,hits = result
        y,x = side.y,side.x
        gain *= (active[y,x]>0.)&contour.valid[y,x]
        if limit is not None:
            gain *= limit[y,x]
        new = np.minimum(255.,pixels[y,x]+gain)
        changed = np.rint(new)>np.rint(pixels[y,x])
        if changed.sum()<10:
            continue
        if out is pixels:
            out = pixels.copy()
        out[y[changed],x[changed]] = new[changed]
        changes.append((side.index,hits,int(changed.sum())))
    if changes:
        report.update(local_band_pixels=sum(a[2] for a in changes),
                      local_band_sides=[a[0] for a in changes],
                      local_band_windows=sum(a[1] for a in changes))
    return out
