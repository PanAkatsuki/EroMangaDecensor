"""Recover a narrow inner dip when clean halftone samples straddle the edge."""
import pixel_trace as audit
import numpy as np
from local_screen import unit


def _profile(x,y,t,d,a,grid):
    from phase_rim import _model as fit
    # A paired exterior overshoot separates a narrow dip from a parallel
    # stroke. The fit uses neither lobe as reference.
    if np.ptp(t)<12. or min((d < -2.).sum(), (d > 3.1).sum()) < 27:
        return
    # Saturated dots hide the true wave amplitude and invalidate the fit.
    flanks = (d < -2.) | (d > 3.1)
    if np.mean((a[flanks]>=253.)|(a[flanks]<=2.)) > .09:
        return
    model = fit(x,y,t,.8*d,a,grid)
    if model is None:
        return
    _,err,noise,coef = model
    waves = np.hypot(coef[3:7:2],coef[4:7:2])
    if (noise > 11. or abs(coef[2]) > 5. or abs(coef[1]) > 22.
            or min(waves) < max(12.,1.7*noise,.5*max(waves))):
        return
    outer = (d > -1.91) & (d < -.64)
    inner = (d > .60) & (d < 2.1)
    if min(outer.sum(),inner.sum()) < 12:
        return
    # Raw outliers are checked before clipping. A stroke parallel to the
    # boundary would otherwise pass as a uniform small deficit.
    if (np.mean(abs(err[inner])>36.)>.15 or np.mean(abs(err[outer])>36.)>.15
            or np.median(err[inner])>16.):
        return
    limit = np.clip(2.7*noise,12.,22.)
    clipped = np.clip(err,-limit,limit)
    inside = np.mean(clipped[inner])
    outside = np.mean(clipped[outer])
    # Reject a true tone step. A slope matching the loss on the inside
    # explains a persistent step but cannot explain a short paired halo.
    if (inside-outside < max(6.,2.+2.7*abs(coef[2]))
            or inside < max(2.4,2.7*noise/np.sqrt(inner.sum()))
            or -outside < max(2.4,2.7*noise/np.sqrt(outer.sum()))
            or np.median(err[outer]) > -1.55 or np.median(err[inner]) < 1.):
        return
    # Adjacent pieces must see the same change at the same normal distance.
    bins = np.minimum(3,((t-t.min())*4./np.ptp(t)).astype(int))
    def means(area):
        count = np.bincount(bins[area],minlength=4)
        sums = np.bincount(bins[area],clipped[area],minlength=4)
        return sums/np.maximum(count,1)
    high,low = means(inner),means(outer)
    if (high > .6).sum() < 3 or (low < -.4).sum() < 3 or (high-low > 2.).sum() < 3:
        return
    strength = unit((inside-outside-max(3.,.48*noise))/3.)
    if strength<=0.:
        return
    nodes = np.arange(-.5,3.01,.5)
    levels = []
    for node in nodes:
        s = clipped[abs(d-node)<.41]
        levels.append(.55*np.mean(s)+.45*np.median(s) if len(s)>=5 else 0.)
    # Do not let an isolated dark stroke on the boundary set the correction.
    peak = max(levels[3:6])
    if peak < 2.3 or peak > 15. or peak < levels[1]*.5:
        return
    curve = np.clip(np.interp(d,nodes,levels),0.,min(14.,peak*1.1))
    # Exclude highlights and dark ink, never cross the local prediction.
    trust = unit((min(46.,23.+2.8*noise)-abs(err-curve))/16.)
    trust *= unit((a-55.)/36.)*unit((253.-a)/15.)
    lift = np.minimum(np.maximum(err,0.),np.minimum(1.55*curve,.8*curve+.40*err))
    strong = min(inside,-outside) > max(3.5,5.5*noise/np.sqrt(min(inner.sum(),outer.sum())))
    return strength*trust*np.maximum(0.,lift),strong


def _side(a,side,active,grid,shift,profile,width,repeat):
    """Fallback for one uncorrected side, including true polygon segments."""
    x,y,t,d = side.x,side.y,side.t,side.d-shift
    if len(t)<120 or np.ptp(t)<max(15.,4.*grid.period):
        return
    target = side.targets(active)&(d>-.5)&(d<2.85)
    if not target.any():
        return
    values = a[y,x].astype(float)
    span = np.ptp(t)
    # Repeated windows must include at least one new period in total.
    if repeat and span < width+grid.period:
        return
    width = min(span,width)
    centers = np.linspace(t[0]+.5*width,t[-1]-.5*width,1+int(np.ceil(3.*(span-width)/width)))
    delta = np.zeros_like(t)
    mass = np.zeros_like(t)
    accepted = []
    strong = False
    # Keep each proposed correction separate until the adjacent windows
    # can confirm a changing screen. One short fit can straddle real ink.
    candidates = {}
    for index,center in enumerate(centers):
        lo = np.searchsorted(t,center-.5*width)
        hi = np.searchsorted(t,center+.5*width,side='right')
        s = slice(lo,hi)
        if not target[s].any():
            continue
        w = np.maximum(.08,unit(1.-2.*abs(t[s]-center)/width))
        mass[s] += w
        corr = profile(x[s],y[s],t[s],d[s],values[s],grid)
        if corr is None:
            continue
        lift,clear = corr
        strong |= clear
        candidates[index] = s,lift*w
    for index,(s,contribution) in candidates.items():
        if repeat and index-1 not in candidates and index+1 not in candidates:
            continue
        accepted.append(centers[index])
        delta[s] += contribution
    if not accepted:
        return
    delta /= np.maximum(.001,mass)
    delta *= unit((side.end-1.5)/2.)*unit((d+.5)/.55)*unit((2.85-d)/.78)
    independent = strong or accepted[-1]-accepted[0] >= .8*width
    return (y[target],x[target],delta[target],len(accepted)),independent


def recover(a,contour,active,grid,offsets,profile,width,repeat=False):
    """An isolated marginal fit must have support from another side."""
    found = []
    for side in contour.sides:
        shift = offsets[side.index][0] if offsets is not None else 0.
        candidate = _side(a,side,active,grid,shift,profile,width,repeat)
        if candidate is not None:
            found.append(candidate)
    return [result for result,independent in found if independent or len(found)>1]


def refine(reference,pixels,coverage,alpha,grid,contour,report,write=None):
    """Run last, without changing measurements made by earlier passes."""
    if grid is None or not .12<alpha<.86:
        return pixels
    import gradient_rim
    offsets = report.get('edge_fit_px') if contour.depth is None else None
    # Independent sampling and clipping. An outer polygon only controls
    # writes, never which stretches are used to confirm the signal.
    active = coverage>0.
    flat = recover(reference,contour,active,grid,offsets,_profile,np.clip(11.*grid.period,29.,48.))
    gradient = recover(reference,contour,active,grid,offsets,gradient_rim.profile,np.clip(7.5*grid.period,23.,38.),repeat=True)
    out = pixels
    audit.record('narrow',pixels)
    for i,(y,x,lift,hits) in enumerate(flat+gradient):
        if i==len(flat):
            audit.record('narrow',out)
        lift *= unit(alpha/.24)*unit((1.-alpha)/.12)
        # An earlier correction and this candidate share their original
        # reference. Keep the stronger lift and never sum the two.
        new = np.minimum(255.,reference[y,x]+lift)
        changed = (pixels[y,x]>=reference[y,x]) & (np.rint(new)>np.rint(out[y,x]))
        if write is not None:
            changed &= write[y,x]>0.
        if not changed.any():
            continue
        if out is pixels:
            out = pixels.copy()
        fresh = changed & (np.rint(out[y,x])==np.rint(pixels[y,x]))
        out[y[changed],x[changed]] = new[changed]
        count = int(fresh.sum())
        report['phase_edge_pixels'] = report.get('phase_edge_pixels',0)+count
        report['phase_edge_windows'] = report.get('phase_edge_windows',0)+hits
        key = 'narrow_edge_pixels' if i<len(flat) else 'gradient_edge_pixels'
        report[key] = report.get(key,0)+int(changed.sum())
    if not gradient:audit.record('narrow',out)
    return out
