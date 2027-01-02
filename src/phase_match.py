"""Check page and local frequency candidates against the original interior and exterior."""
import math
import thin_strip
import pixel_trace as audit

import cv2
import numpy as np

from adaptive_screen import Lattice
from local_screen import _depth, _gap, unit


def _candidates(center, references):
    # Stable even when the editor changes box order. Only original, independent
    # detections provide frequencies. Similar estimates count as one hypothesis.
    ranked = sorted(references, key=lambda entry: (
        -entry[1].votes/entry[1].windows, math.dist(center,entry[0]), entry[1].waves))
    distinct = []
    for point,grid in ranked:
        if math.dist(center,point)<2.*grid.period:
            continue
        if any(_gap(grid.waves,other.waves)<min(.006,.018/grid.period) for other in distinct):
            continue
        distinct.append(grid)
        # Limit multiple testing on pages with many different textures.
        if len(distinct)>4:
            return []
    return distinct


def _project(hp, mask, waves, minimum=96):
    y,x = np.nonzero(mask)
    if len(x)<minimum:
        return None
    samples = hp[y,x].astype(float)
    samples -= samples.mean()
    # Project onto two independently specified directions in the SAME local
    # coordinate system. No phase or pixel values are taken from the peer.
    noise = max(.12, math.sqrt(2./len(x))*samples.std())
    z = np.array([2.*np.mean(samples*np.exp(2j*np.pi*(fx*x+fy*y))) for fx,fy in waves])
    return z,abs(z)/noise


def _rim(outside,depth,p):
    return outside & (depth < -max(2.,.8*p)) & (depth > -max(9.,3.*p))


def _both_halves(hp,core,waves,reference,minimum):
    # Independent agreement along the length prevents one textured patch
    # from qualifying a whole strip. Split along the principal axis.
    y,x = np.nonzero(core)
    coords = np.column_stack((x,y))
    axis = np.linalg.eigh(np.cov(coords.T))[1][:,-1]
    ordered = np.argsort(coords@axis)
    for ids in np.array_split(ordered,2):
        half = np.zeros_like(core)
        half[y[ids],x[ids]] = True
        part = _project(hp,half,waves,minimum//2)
        if part is None or min(part[1])<1.5 or max(abs(np.angle(part[0]/reference)))>math.radians(45.):
            return False
    return True


def _agrees(hp,depth,inside,outside,grid,trial_key='trials',sides=None,*,local_retry=False,small_budget=None,strip_budget=None):
    p = grid.period
    rim = _rim(outside,depth,p)
    budget = strip_budget or small_budget or (thin_strip.phase_budget(sides,p) if sides is not None else None)
    margin,center_cut,n,m = budget or (max(2.5,p),max(3.5,1.3*p),96,96)
    core = inside & (depth>margin)
    deep = inside & (depth>center_cut)
    outer = _project(hp,rim,grid.waves)
    inner = _project(hp,core,grid.waves,n)
    trace=audit.active()
    if trace is not None:
        trial={'period':float(p),'outer':int(rim.sum()),'inner':int(core.sum())}
        if small_budget:trial['small_grid']=True
        if local_retry:trial['local_retry']=True
        if budget:
            trial.update(required=n,deep_required=m)
        trace.facts.setdefault(trial_key,[]).append(trial)
    if not budget and sides is not None and thin_strip.compact(sides):
        if trace is not None:trial['too_small']=True
        return False
    if outer is None or inner is None:
        return False
    a,sa = outer
    b,sb = inner
    if trace is not None:
        trial.update(outer_snr=float(min(sa)),inner_snr=float(min(sb)))
    if trace is not None and budget and min(abs(a))>0:
        trial['phase']=math.degrees(max(abs(np.angle(b/a))))
    # Either side can be faint, but neither can be missing. The inner
    # projection must independently exceed the noise floor in BOTH axes.
    if (min(abs(a))<.45 or min(abs(b))<.65 or min(sa)<2.1 or min(sb)<2.7
            or min(np.hypot(sa,sb))<4.7 or min(sa*sb)<9.):
        return False
    phase=max(abs(np.angle(b/a)))
    if trace is not None:trial['phase']=math.degrees(phase)
    if phase>math.radians(32.):
        return False
    center = _project(hp,deep,grid.waves,m)
    if trace is not None:trial['deep']=int(deep.sum())
    if center is None:
        return False
    c,sc = center
    accepted=(min(sc)>=1.9 and min(abs(c))>=.5
            and max(abs(np.angle(c/a)))<=math.radians(36.))
    if accepted and (budget or local_retry):
        accepted = _both_halves(hp,core,grid.waves,a,n)
        if trace is not None:trial['split_ok']=accepted
    if trace is not None:
        trial.update(accepted=bool(accepted),deep_snr=float(min(sc)))
    return accepted


def detail(raw,depth,inside,*,isolate):
    src = np.ascontiguousarray(raw,dtype='f')
    hp = np.clip(src-cv2.GaussianBlur(src,(0,0),1.25),-8.,8.)
    if isolate:
        # At this scale the mask boundary is within the Gaussian kernel.
        # Estimate the local mean from inside only, so an outer pattern
        # cannot create a matching phase in a blank interior.
        weights = (inside & (depth>1.)).astype('f')
        mass = cv2.GaussianBlur(weights,(0,0),1.25)
        mean = cv2.GaussianBlur(src*weights,(0,0),1.25)/np.maximum(mass,1.e-6)
        hp[inside] = np.clip((src-mean)[inside],-8.,8.)
    return src,hp


def detect(raw,depth,inside,outside,grids,*,trial_key='trials',sides=None,bar=None,segments=None,fallback=None):
    src,hp = detail(raw,depth,inside,isolate=sides is not None and thin_strip.compact(sides))
    accepted = [g for g in grids if _agrees(hp,depth,inside,outside,g,trial_key,sides)]
    # Never displace a confirmed page frequency or resolve an ambiguous
    # page by picking a local winner. A local retry has to pass both halves.
    if not accepted and fallback is not None:
        audit.facts(local_trial=True)
        if _agrees(hp,depth,inside,outside,fallback,trial_key,sides,local_retry=True):
            return fallback
    if (not accepted and segments is not None and bar is not None
            and thin_strip.compact(bar[3:])):
        import strip_phase
        match = strip_phase.retry(src,hp,depth,inside,outside,grids,bar,trial_key,_project,_rim)
        if match is not None:
            grid,flags,weights = match
            segments.append((flags,weights))
            accepted.append(grid)
    if len(accepted)!=1:
        return None
    # Do not attribute the source grid's votes to this box.
    return Lattice(accepted[0].waves,0,0)


def verify_raw(frame,active,grids,key='trials',*,fallback=None):
    depth = _depth(active.shape,frame.bar)
    valid = np.zeros(active.shape,bool)
    valid[frame.keep] = True
    inside = valid & (active>.95)
    if frame.phase_limit is not None:
        inside &= frame.phase_limit>.95
    outer = valid & (active<=0.)
    segments = []
    fit = detect(frame.raw,depth,inside,outer,grids,sides=frame.bar[3:],trial_key=key,
                 bar=frame.bar,segments=segments,fallback=fallback)
    if segments:
        flags,inside = segments[0]
        frame.screen.sections = tuple(flags)
        frame.report['strip_phase_sections'] = list(frame.screen.sections)
    return fit,depth,inside,outer


def refine(frame, before, pixels, active, opacity):
    """Retain the verified lattice for the final edge pass without changing metering."""
    import phase_screen
    grids = _candidates(tuple(frame.box.center()),frame.phase_references)
    local = getattr(frame,'local_candidate',None)
    fallback = None
    if local is not None and min(frame.bar[3:])>=15.:
        fallback,local = local,None
    if (local is not None and len(grids)<4 and
            all(_gap(g.waves,local.waves)>=min(.006,.018/local.period) for g in grids)):
        grids.append(local)
        audit.facts(local_trial=True)
    audit.facts(verify_candidates=len(grids)+int(fallback is not None))
    import small_grid
    small = small_grid.eligible(frame)
    if not grids and fallback is None and not small_grid.can_search(frame):
        audit.reason('verify','no_ref')
        return pixels
    fit,depth,inside,outer = verify_raw(frame,active,grids,fallback=fallback)
    small_minimum = None
    margin = 1.5
    retry_grids=[] if frame.v2 else None
    if fit is None and small:
        matched = small_grid.verify(frame,depth,inside,outer,grids,retry=retry_grids)
        if matched is not None:
            fit,margin,small_minimum = matched
        elif not retry_grids:
            return pixels
    if fit is None:
        if frame.v2 and frame.grid is None and .12<opacity<.90:
            if not small:
                retry_grids=grids+([fallback] if fallback is not None else [])
                if not retry_grids:
                    # No peer and no local candidate. This proposal never
                    # confirms a primary lattice.
                    candidate,_,_=small_grid.candidate(frame,depth,())
                    if candidate is None:
                        return pixels
                    retry_grids.append(candidate)
            # Keep the original flat fallback for all edge and white decisions.
            # A partial match does not authorize filtering the whole perimeter.
            if retry_grids:
                frame.local_retry=(depth,inside,outer,retry_grids)
                return pixels
        audit.reason('verify','phase_mismatch')
        return pixels
    # The reference only selects offsets. Blend using the local signal,
    # respecting ink, the editable interior and all prior corrections.
    limit = unit((depth-margin)/1.6)*inside*(np.rint(before)==np.rint(pixels))
    # A rejected or zero-change proposal must leave Flat metadata intact.
    retry = fit is fallback
    report = frame.report.copy() if retry else frame.report
    if retry or small_minimum is not None:
        limit *= np.abs(before-pixels)<.001
    out = phase_screen.refine(pixels,active,[fit],frame.bar,frame.keep,opacity,
                              limit,report,continuous=True,lite=True,
                              verified_strip=small_minimum is not None or thin_strip.compact(frame.bar[3:]),
                              small_minimum=small_minimum,
                              verified_outer=_rim(outer,depth,fit.period))
    if small_minimum is not None:
        if not report.get('phase_pixels'):
            out=small_grid.local_filter(pixels,limit,depth,outer,fit,small_minimum,report)
        report.update(small_grid_votes=fit.votes,small_grid_windows=fit.windows)
        if not report.get('phase_pixels'):audit.reason('verify','weak_clean')
    if retry:
        if not report.get('phase_pixels'):
            audit.reason('verify','weak_clean')
            return pixels
        report.update(weak_local_votes=fit.votes,weak_local_windows=fit.windows)
        frame.report.update(report)
        report = frame.report
    if report.get('strip_phase_sections') and not report.get('phase_pixels'):
        # A credible grid is not necessarily noisy. Preserve flat routing
        # and any white-tip diagnostics when no pixels needed adjustment.
        return pixels
    # A partial strip confirmation never authorizes the full perimeter.
    if all(frame.screen.sections):
        frame.verified_grid = fit
    period = round(float(fit.period),4)
    report.update(surface_used=frame.mode,period_fallback=False,screen_route='phase_match',
                  phase_match_period_px=period,screen_local_periods=[period],
                  period_detected_px=round(float(fit.period),5))
    return out


def _secondary_mask(src,depth,valid,active,primary,fit):
    """Use the phase of a second, locally detected screen only where it dominates."""
    from local_screen import _measure
    q,amp,tone,noise,_ = _measure(src,fit)
    primary_q = _measure(src,primary)[0]
    width = 2*max(2,round(1.25*fit.period))+1
    # Local quality falls rapidly in a noisy inversion. Test a contiguous
    # support region first, then verify its two phases on opposite sides.
    fine = cv2.blur(q,(width,width))
    main = cv2.blur(primary_q,(width,width))
    possible = valid & (fine>.065) & (main<.055) & (amp>3.)
    inner = possible & (depth>2.5) & (active>.95)
    outer = possible & (depth< -2.5) & (depth> -max(14.,4.*fit.period)) & (active<=0.)
    if min(inner.sum(),outer.sum())<96:
        return
    hp = np.clip(src-cv2.GaussianBlur(src,(0,0),1.25),-24.,24.)
    # Use each connected region's own nearby reference and tone. A good
    # region must not authorize a correction in an unrelated part of the box.
    count,labels,stats,_ = cv2.connectedComponentsWithStats(inner.astype('uint8'))
    support = np.zeros_like(src)
    for i in range(1,count):
        if stats[i,cv2.CC_STAT_AREA]<96:
            continue
        region = labels==i
        mid = np.median(tone[region])
        distance = cv2.distanceTransform((~region).astype('uint8'),cv2.DIST_L2,5)
        nearby = outer & (distance<max(18.,5.*fit.period)) & (abs(tone-mid)<18.)
        a = _project(hp,nearby,fit.waves)
        b = _project(hp,region,fit.waves)
        if a is None or b is None:
            continue
        if min(min(a[1]),min(b[1]))<4. or min(min(abs(a[0])),min(abs(b[0])))<2.:
            continue
        ratio = b[0]/a[0]
        if (max(abs(np.angle(ratio)))>math.radians(30.) or min(abs(ratio))<.5
                or max(abs(ratio))>1.8):
            continue
        reference = np.median(noise[nearby])
        if np.median(noise[region])<reference*1.12+.5:
            continue
        weight = unit((3.5-distance)/2.5)*unit((24.-abs(tone-mid))/10.)
        support = np.maximum(support,weight)
    if not np.any(support):
        return
    support *= unit((fine-.03)/.055)*unit((.08-main)/.05)*unit((depth-.7)/1.9)
    return support


def secondary(frame, base, pixels, active, opacity, candidates):
    import phase_screen
    src = np.ascontiguousarray(base,dtype='f')
    valid = np.zeros(src.shape,bool)
    valid[frame.keep] = True
    depth = _depth(src.shape,frame.bar)
    allowed = valid & (active>0.) & (np.rint(base)==np.rint(pixels))
    for pos,_ in frame.interior_updates:
        allowed[pos] = False
    out = pixels
    for fit in candidates:
        limit = _secondary_mask(src,depth,valid,active,frame.grid,fit)
        if limit is None:
            continue
        limit *= allowed
        if frame.phase_limit is not None:
            limit *= frame.phase_limit
        if np.count_nonzero(limit>.1)<48:
            continue
        detail = {'block_type_used':'uniform'}
        filtered = phase_screen.refine(base,active,[fit],frame.bar,frame.keep,opacity,
                                       limit,detail,continuous=True,lite=True)
        changed = (limit>0.) & (np.rint(filtered)!=np.rint(base))
        if changed.sum()<16:
            continue
        if out is pixels:
            out = pixels.copy()
        out[changed] = filtered[changed]
        allowed[changed] = False
        report = frame.report
        report['screen_local_periods'].append(round(float(fit.period),4))
        report['phase_grids'].extend(detail['phase_grids'])
        n = int(changed.sum())
        report['secondary_phase_pixels'] = report.get('secondary_phase_pixels',0)+n
        report['phase_pixels'] += n
        report['phase_rim_pixels'] += int(np.count_nonzero(changed & (depth<3.)))
    return out
