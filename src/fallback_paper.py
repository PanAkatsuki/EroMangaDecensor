"""Paper-only checks for a halftone request that fell back to uniform inversion."""
import pixel_trace as audit
import thin_strip
import cv2
import numpy as np

from local_screen import unit, _depth
from phase_screen import _line_kernels
from noisy_paper import _phase


# Keep two rows beyond the transition if the geometry permits.
_OUTER = 1.7
_INNER = 1.75
_ROWS = 2.


def _anchors(src, contour, thickness, *, compact=False, skip=()):
    """Measure short strips across each edge. Keep both sides of a step separate."""
    reach = min(5.6,thickness*.39)
    half = np.clip(.30*thickness,3.1,5.5)
    # The normal pass also supplies exposure votes. Keep its measurements
    # independent of the short-window retry used after inversion.
    if compact:
        # Need two rows outside so a shadow can be distinguished from
        # paper. Stay on this side of the midline inside the overlay.
        reach = _OUTER+_ROWS
        inner_reach = min(_INNER+_ROWS,.5*thickness)
    else:
        inner_reach,min_inner = reach,8
    for side in contour.sides:
        if side.index in skip:
            continue
        t,d = side.t,side.d
        v = src[side.y,side.x]
        centers = np.arange(half,side.length-half+.1,1.)
        if len(centers)<2:
            continue
        lo,hi = np.searchsorted(t,[centers-half,centers+half])
        def total(value):
            sums = np.r_[0.,np.cumsum(value,dtype=float)]
            return sums[hi]-sums[lo]
        outer = (d< -_OUTER)&(d> -reach)
        inner = (d>_INNER)&(d<inner_reach)
        rim = (d>-.8)&(d<1.5)
        n,m,k = total(outer),total(inner),total(rim)
        if compact:
            # Estimate attainable support from geometry, before looking at
            # brightness. A single row needs at least five distinct samples.
            min_inner = np.clip(np.ceil(.8*m.max()),5.,8.)
        clean = outer&(v>=248.)
        bright = inner&(v>=235.)
        transition = rim&(v>=225.)
        ok = ((n>=9)&(m>=min_inner)&(k>=8)&(total(clean)>=.78*n)
              &(total(bright)>=.73*m)&(total(transition)>=.75*k))
        if not ok.any():
            continue
        def average(group):
            return total(v*group)/np.maximum(1.,total(group))
        paper = average(clean)
        back = average(bright)
        center = average(transition)
        gap = paper-back
        # A wide shadow already becomes darker outside the boundary.
        # Veto that slope before using the exterior strip as white paper.
        near = outer&(d> -(.5*(_OUTER+reach)))&(v>=242.)
        far = clean&(d<= -(.5*(_OUTER+reach)))
        ok &= (total(near)>=4)&(total(far)>=3)&(average(far)-average(near)<2.3)
        ok &= (paper>=251.)&(gap>=-1.5)&(gap<13.)&(total(inner&(v>=247.))>=.28*m)
        # Reject a gradual fall in brightness that keeps going inwards.
        left = bright&(d<.5*(_INNER+inner_reach))
        right = bright&~left
        slope = (total(left)>=4)&(total(right)>=4)&(average(left)-average(right)>.85)
        inner_var = total((v-245.)**2*bright)/np.maximum(1.,total(bright))-(back-245.)**2
        gap = np.where(slope&(inner_var<2.),0.,gap)
        # Continuous light paper must extend across the transition.
        ok &= (center>back-17.)&(total(rim&(v<185.))<=1)
        ok &= np.r_[ok[1:],False]|np.r_[False,ok[:-1]]
        if not ok.any():
            continue
        if compact:
            # A smooth shade from the opposite edge can look like a loss
            # when only one or two rows are available. Remove the best-fit
            # plane and require fluctuations before transferring brightness.
            for i in np.flatnonzero(ok&(gap>0.)):
                window = slice(lo[i],hi[i])
                take = bright[window]
                u,z = t[window][take],d[window][take]
                light = v[window][take].astype(float)
                plane = np.column_stack((np.ones(len(u)),u-u.mean(),z-z.mean()))
                coef = np.linalg.lstsq(plane,light,rcond=None)[0]
                if np.std(light-plane@coef)<.9:
                    gap[i] = 0.
        # Require a loss over more than one row to protect a fine pen line.
        a,b = (d>-.85)&(d<.25),(d>=.25)&(d<1.55)
        low = (v>=225.)&(v<=247.)
        dip = np.minimum(paper,back)-center
        halo = (dip>2.2)&(total(a&low)>=2)&(total(b&low)>=2)
        halo &= (total(rim&low)>=.30*k)
        # A shallow halo can sit wholly inside the geometric boundary.
        # Require support across two depth intervals and several columns.
        shoulder = (d>.4)&(d<1.85)
        inner_low = shoulder&(v>=233.)&(v<249.)
        nlow = total(inner_low)
        inward = (nlow>=4)&(nlow>=.27*total(shoulder))&(gap>1.5)
        inward &= (total(inner_low&(d<1.1))>=2)&(total(inner_low&(d>=1.1))>=2)
        inward &= total(shoulder&(v<225.))==0
        loss = np.minimum(back,paper)-average(shoulder&(v>=225.))
        inward &= (loss>3.)&(back>248.)
        dip = np.where(inward,np.maximum(dip,np.minimum(8.,loss)),dip)
        halo |= inward
        if compact:
            # Keep a thin, uniformly shaded pencil line. A real soft edge
            # also has a partially darkened shoulder along its length.
            wing = (d>-.85)&(d<1.85)&(abs(d-.5)>.64)
            halo &= (total(wing&(v>232.)&(v<253.))>=3)
        halo &= np.r_[halo[1:]&ok[1:],False]|np.r_[False,halo[:-1]&ok[:-1]]
        # An extra flat reference must not spread an existing estimate
        # farther around a stroke. On its own it can still validate specks.
        if compact and skip and not np.any(ok&((gap>1.)|halo)):
            continue
        yield side, centers[ok], paper[ok], gap[ok], np.where(halo,dip,0.)[ok]


def _targets(src,contour,anchors,labels):
    # Propagate reference levels only through connected bright regions.
    seed = np.zeros(src.shape,bool)
    edge = np.zeros_like(src)
    refs = {}
    for side,centers,paper,gap,dip in anchors:
        t,d,y,x = side.t,side.d,side.y,side.x
        j = np.searchsorted(centers,t)
        a,b = np.maximum(0,j-1),np.minimum(j,len(centers)-1)
        k = np.where(abs(t-centers[a])<abs(t-centers[b]),a,b)
        fade = unit((3.75-abs(t-centers[k]))/2.)
        inner = (d>=1.5)&(d<4.8)&(fade>.2)&(labels[y,x]>0)
        seed[y[inner],x[inner]] = True
        for key in np.unique(labels[y[inner],x[inner]]):
            keys = np.unique(k[inner&(labels[y,x]==key)])
            refs.setdefault(key,[]).extend(zip(paper[keys],gap[keys]))
        # Stay on the measured part of the edge, feathering its ends.
        gain = np.minimum(17.,1.35*dip[k]+np.maximum(gap[k],0.))
        gain *= (dip[k]>0.)*fade*unit((d+1.2)/.75)*unit((2.15-d)/.85)
        edge[y,x] = np.minimum(gain,np.maximum(0.,paper[k]-src[y,x]))
    return refs,seed,edge


def _marks(src,median,check):
    """Protect extended faint strokes and recurring low-contrast dots."""
    residual = median-src
    weak = (residual>4.5)&(src>=221.)
    if not np.any(weak):
        return weak,weak
    _,labels,stats,_ = cv2.connectedComponentsWithStats(weak.astype('uint8'),connectivity=8)
    extended = (stats[:,4]>=4)&(np.maximum(stats[:,2],stats[:,3])>=3)
    ink = cv2.dilate((weak&extended[labels]).astype('uint8'),None)>0
    repeated = np.zeros_like(weak)
    # Opposite intervals also find widely spaced dots where the general
    # periodicity check has too few cycles in its local window.
    y,x = np.nonzero(weak&~ink&check)
    for i,j in zip(y,x):
        r = min(9,i,j,src.shape[0]-1-i,src.shape[1]-1-j)
        if r<3:
            continue
        patch = residual[i-r:i+r+1,j-r:j+r+1]
        nearby = (patch>max(4.,.78*residual[i,j]))&(patch<1.28*residual[i,j])
        nearby[r-1:r+2,r-1:r+2] = False
        if np.count_nonzero(nearby&nearby[::-1,::-1])>=4:
            repeated[i,j] = True
    return repeated|(ink&(residual>1.5)),repeated


def _recurs(src, candidate):
    """Protect short runs of equally spaced marks, including tilted hatching."""
    y,x = np.nonzero(candidate)
    center = src[y,x]
    # Limit comparisons to a few gray levels, including quantization error.
    tol = np.clip((255.-center)*.2,1.25,3.8)
    repeats = np.zeros(len(y),'uint8')
    pad = np.pad(src,16,constant_values=-1.)
    y += 16
    x += 16
    # Look along both senses of a lattice direction, without wrapping edges.
    def match(dy,dx,tolerance=tol):
        return np.abs(pad[y+dy,x+dx]-center)<=tolerance
    for step in range(1,9):
        for dy,dx in ((step,0),(0,step),(step,step),(step,-step)):
            pair = match(dy,dx)&match(-dy,-dx)
            repeats += pair
            repeats += pair&(match(2*dy,2*dx)|match(-2*dy,-2*dx))
    # Include common oblique hatch directions between the main axes.
    hatch_tol = np.clip(.4*(255.-center),1.25,4.)
    for dy,dx in ((2,1),(2,-1),(1,2),(1,-2)):
        aligned = sum(match(k*dy,k*dx,hatch_tol) for k in (-3,-2,-1,1,2,3))
        repeats[aligned>=4] = 2
    # On a shallow curve successive pixels may alternate between two
    # directions. Allow a one-pixel drift on either side of the center.
    for axis in (0,1):
        def arc(offset):
            return np.logical_or.reduce([match(offset,t,1.25) if axis else match(t,offset,1.25)
                                         for t in range(-abs(offset),abs(offset)+1)])
        run = arc(-1)&arc(1)&((arc(2)&arc(3))|(arc(-2)&arc(-3)))
        repeats[run] = 2
    out = np.zeros_like(candidate)
    out[y-16,x-16] = repeats>=2
    return out


def _transitions(peak, dim, size):
    """Count bright/dim neighbors along the less active image axis."""
    def count(mask):
        return cv2.boxFilter(mask.astype('f'),-1,(size,size),normalize=False,
                             borderType=cv2.BORDER_CONSTANT)
    pairs = np.zeros(peak.shape,bool)
    pairs[1:] = (peak[1:]&dim[:-1])|(dim[1:]&peak[:-1])
    vertical = count(pairs)
    pairs.fill(False)
    pairs[:,1:] = (peak[:,1:]&dim[:,:-1])|(dim[:,1:]&peak[:,:-1])
    return np.minimum(vertical,count(pairs))


def _mottle(src, median, depth, goal, gap, dist, radius, writable, repeated, unchanged):
    """Find interleaved gray and clipped samples on confirmed white paper."""
    out = np.zeros_like(src)
    paper = (goal>=252.)&(gap>1.)&(dist<=radius+2.)
    # Earlier passes can create clipped highlights. Do not use them to
    # establish that a neighboring gray patch was originally white.
    if unchanged is not None:
        paper &= unchanged
    candidate = paper&writable&~repeated&(src>=230.)&(median>=245.)&(src<goal)
    if not candidate.any():
        return out

    def count(mask):
        return cv2.boxFilter(mask.astype('f'),-1,(7,7),normalize=False,
                             borderType=cv2.BORDER_CONSTANT)

    # A ramp or single shadow can have the same histogram as noisy paper.
    # Require multiple transitions to white in both image directions.
    peak = paper&(src>=253.)
    dim = paper&(src>=233.)&(src<=250.)
    transitions = _transitions(peak,dim,7)
    noisy = (count(peak)>=7)&(count(dim)>=5)&(count(dim&(src<=246.))>=2)
    candidate &= noisy&(transitions>=3)
    if not candidate.any():
        return out

    candidate &= ~_recurs(src,candidate)
    # Test actual stroke direction instead of treating any connected group
    # as a line. Clip neighboring ink to limit its influence on the score.
    shade = np.clip(255.-src,0.,18.)
    ridge = np.zeros_like(src)
    for kernel in _line_kernels():
        np.maximum(ridge,cv2.filter2D(shade,-1,kernel),out=ridge)
    strong = cv2.dilate(ridge,None)
    confidence = unit((transitions-2.)/3.)*unit((7.5-strong)/1.55)
    # A deep dropout needs nearby clipped samples as well as a very
    # bright median. Else keep the more conservative lower bound.
    support = unit((median-248.)/3.)*unit((transitions-3.)/3.)
    confidence *= unit((median-244.)/4.)*unit((src-232.+6.*support)/6.)
    confidence *= unit((radius+2.-dist)/2.)*unit((depth+.1)/.85)
    out[candidate] = np.minimum(17.,.96*(goal[candidate]-src[candidate]))*confidence[candidate]
    return out


def _specks(src, median, inner, safe, goal, alpha):
    """Only lift small isolated deficits surrounded by much brighter paper."""
    out = np.zeros_like(src)
    threshold = np.clip(2.7/(1.-alpha),5.,9.)
    low = (median-src>=threshold)&(src>=228.)&(median>=245.)
    if not np.any(low&inner&safe):
        return out
    # Label the whole signal before clipping so a cut stroke cannot become a dot.
    _,ids,stats,_ = cv2.connectedComponentsWithStats(low.astype('uint8'),connectivity=8)
    for key in np.unique(ids[inner&safe&low]):
        x,y,w,h,area = stats[key]
        if area>3 or max(w,h)>2 or x<1 or y<1 or x+w>=src.shape[1] or y+h>=src.shape[0]:
            continue
        pos = np.s_[y-1:y+h+1,x-1:x+w+1]
        dot = ids[pos]==key
        ring = (cv2.dilate(dot.astype('uint8'),None)>0)&~dot
        around = src[pos][ring]
        center = float(np.median(around))
        if (not (inner[pos]&safe[pos])[dot].all() or center<246.
                or around.min()<center-8. or around.std()>5.5):
            continue
        loss = center-src[pos][dot]
        if loss.mean()<threshold or loss.max()>23.:
            continue
        out[pos][dot] = np.minimum(17.,.94*np.maximum(0.,np.minimum(goal[pos][dot],center)-src[pos][dot]))
    return out


def _narrow_white(src, median, goal, gap, dist, depth, safe, evidence):
    """Lift a noisy paper strip only where the cross-edge reference reaches."""
    # A dark stroke beside a narrow strip can dominate the spread of
    # neighboring medians. Check the bright side of the stroke separately.
    candidate = (safe & (goal >= 251.) & (gap > 1.5) & (dist < 2.5)
                 & (src >= 239.) & (src < goal) & (median >= 243.))
    if not candidate.any():
        return np.zeros_like(src)
    peak = evidence & (src >= 251.)
    dim = evidence & (src <= 247.) & (src >= 235.)
    # Reject smooth ramps and short curved lines even on bright paper.
    candidate &= _transitions(peak,dim,5) >= 1
    candidate &= ~_recurs(src,candidate)
    light = cv2.blur((evidence & (src >= 243.)).astype('f'), (5,5))
    peaks = cv2.blur(peak.astype('f'), (5,5))
    weight = unit((light-.48)/.24)*unit((peaks-.08)/.16)
    weight *= unit((src-median+5.)/3.)*unit((median-242.)/4.)
    weight *= unit((2.5-dist)/1.75)*unit((depth-.7)/1.1)
    gain = np.minimum(np.maximum(goal-src,0.),np.minimum(8.,1.4*gap))
    return .92*weight*gain*candidate


def corrections(pixels,active,contour,bar,alpha,limit,unchanged=None,*,narrow=False):
    """Return proposed edge, paper and speck gains in the same coordinate system."""
    src = np.ascontiguousarray(pixels,dtype='f')
    valid = contour.valid
    depth = _depth(src.shape,bar)
    inside = valid&(active>0.)&(depth>1.6)
    bright_count = np.count_nonzero(inside&(src>235.))
    compact = thin_strip.compact(bar[3:])
    needed = thin_strip.bright_budget(int(inside.sum())) if compact else 20
    audit.facts(bright=bright_count,bright_min=needed)
    if bright_count<needed:
        audit.reason('fallback','few_white')
        return
    thickness = min(bar[3:])
    anchors = list(_anchors(src,contour,thickness))
    if thickness*.39 < _INNER+_ROWS and len(anchors)<len(contour.sides):
        used = {a[0].index for a in anchors}
        extra = list(_anchors(src,contour,thickness,compact=True,skip=used))
        if extra:
            audit.facts(compact_sides=len(extra))
            anchors.extend(extra)
    audit.facts(anchors=len(anchors))
    if not anchors and compact:
        edge,ends = thin_strip.end_lift(src,active,contour,bar,unchanged)
        if limit is not None:
            edge *= limit
        audit.facts(end_samples=ends)
        if ends and np.any(edge>=.5):
            return edge,np.zeros_like(src),np.zeros_like(src)
    if not anchors:
        audit.reason('fallback','no_white')
        return
    median = cv2.medianBlur(src,5)
    light = valid&(depth>0.)&(src>=228.)&(median>=240.)
    count,labels = cv2.connectedComponents(light.astype('uint8'),connectivity=8)
    refs,seed,edge = _targets(src,contour,anchors,labels)
    if not refs and not np.any(edge):
        return
    # Clipping strong ink before scoring periodicity keeps a neighboring
    # stroke from voting as a repeated screen across a small white patch.
    clipped = np.maximum(src,230.)
    wave = _phase(clipped,[])
    near_ink = cv2.dilate((src<221.).astype('uint8'),None)>0
    writable = valid&(active>0.)&~near_ink&(wave<.36)
    if limit is not None:
        writable &= limit>0.
    edge *= unit((src-224.)/12.)
    edge *= writable
    levels = np.zeros(count,'f')
    gaps = np.zeros(count,'f')
    for key,samples in refs.items():
        if len(samples)<2:
            continue
        paper,drop = np.median(samples,axis=0)
        levels[key] = paper
        gaps[key] = max(0.,drop)
    goal = levels[labels]
    # A label can wrap around a stroke. Bound the distance from the
    # supported edge and check local flatness again at every destination.
    radius = np.clip(.55*min(bar[3:]),5.,15.)
    dist = cv2.distanceTransform((~seed).astype('uint8'),cv2.DIST_L2,5)
    near = (dist<=radius)&(goal>0.)
    marked,repeated = _marks(src,median,writable&(near|(edge>0.)))
    safe = near&writable&~marked
    edge[marked&(median-src>9.)] = 0.
    speck = _specks(src,median,inside,safe,goal,alpha)
    gap = gaps[labels]
    # Compare against the local median, preserving pencil lines and ramps.
    spread = cv2.dilate(median,None)-cv2.erode(median,None)
    flat = unit((8.-spread)/4.)*unit((src-median+7.)/3.)
    # A locally noisy patch may still clip to pure white at its peaks.
    # Use corroborating dim samples in the interior, never a lone outlier.
    high = (src>=238.)&inside
    dim = cv2.blur(((src<251.)&high).astype('f'),(5,5))
    highlights = cv2.blur(((src>=254.)&high).astype('f'),(5,5))
    confidence = unit((gap-1.6)/1.4)
    confidence = np.maximum(confidence,unit((gap-1.4)/.9)*unit((dim-.20)/.23)*unit((highlights-.08)/.15))
    flat *= unit((median-239.)/6.)*confidence
    flat *= unit((radius+1.-dist)/2.)*unit((depth-.25)/1.75)
    white = np.clip(goal-src,0.,np.minimum(10.,1.35*gap))
    white *= .88*flat*safe
    if narrow:
        evidence = valid if unchanged is None else valid & unchanged
        extra = _narrow_white(src,median,goal,gap,dist,depth,safe,evidence)
        np.maximum(white,extra,out=white)
    mottled = _mottle(src,median,depth,goal,gap,dist,radius,writable,repeated,unchanged)
    np.maximum(white,mottled,out=white)
    if limit is not None:
        for change in (edge,white,speck):
            change *= limit
    if np.count_nonzero(edge>=.5)<5:
        edge.fill(0.)
    return edge,white,speck


def refine(before,pixels,active,contour,bar,alpha,limit,report):
    if not .12<alpha<.86 or (min(bar[3:])<6.5 and not thin_strip.compact(bar[3:])):
        audit.reason('fallback','geometry')
        return pixels
    audit.record('fallback')
    unchanged = np.rint(before)==np.rint(pixels)
    gains = corrections(pixels,active,contour,bar,alpha,limit,unchanged,
                        narrow=bool(report.get('narrow_tone')))
    if gains is None:
        return pixels
    if audit.active() is not None:
        # The candidates did run even if all three lose the final write test.
        for key in ('fallback_edge','fallback_tone','fallback_spot'):
            audit.record(key,pixels)
    # Earlier corrections take precedence. Never stack gains in an overlap.
    stack = np.stack(gains)
    from halftone_pipeline import choose_lift
    lift = choose_lift(0.,stack,eligible=unchanged)
    delta = np.minimum(lift,np.maximum(0.,255.-pixels))
    changed = (delta>=.5)&(np.rint(pixels+delta)>np.rint(pixels))
    if not changed.any():
        return pixels
    winner = np.argmax(stack[:,changed],axis=0)
    edge,white,specks = np.bincount(winner,minlength=3)
    report.update(fallback_edge_pixels=int(edge),fallback_white_pixels=int(white),
                  fallback_speck_pixels=int(specks),fallback_pixels=int(changed.sum()))
    out = pixels.copy()
    out[changed] += delta[changed]
    if audit.active() is not None:
        best=np.argmax(stack,axis=0)
        for i,key in enumerate(('fallback_edge','fallback_tone','fallback_spot')):
            audit.record(key,out,changed&(best==i))
    return out
