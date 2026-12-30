"""Contextual review for automatic monochrome selections only.

The model sees local statistics, never book IDs, page numbers or positions.
The manual picker and imported marks do not go through this classifier.
"""
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from barscan import axes, read, profile
import bar_review as review


def reserve(rows, scores):
    keep = np.flatnonzero((scores >= .035) | (rows[:, 6] < 2))
    return rows[keep[np.argsort(-scores[keep])[:128]]].copy()


def islands(gray, level):
    """Look for short grey plateaus at the estimated ink level.

    Dilation suppresses thin dark strokes, including those in lettering.
    Recover the eroded extent, then fit the four sides on the original.
    """
    if not level:
        return np.empty((0, 5), dtype='f')
    top = cv2.dilate(gray, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    near = cv2.inRange(top, int(.46*level), min(196, int(1.12*level+5)))
    mask = cv2.morphologyEx(near, cv2.MORPH_CLOSE, np.ones((3, 3), 'uint8'))
    items = []
    for contour in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(contour)
        if area < 12:
            continue
        (x, y), (w, h), angle = cv2.minAreaRect(contour)
        if h > w:
            w, h, angle = h, w, angle+90
        if h >= 1.2 and w >= 6 and w < 23*(h+3) and area > .58*w*h:
            items.append((x+.5, y+.5, w+3., h+3., (angle+90)%180-90))
    if not items:
        return np.empty((0, 5), dtype='f')
    plane = cv2.GaussianBlur(gray, (3, 3), .72)
    # Bound the temporary remap arrays on densely printed pages.
    raw = np.array(items, 'f')
    short = np.concatenate([review.shortlist(plane, raw[j:j+512], level)
                            for j in range(0,len(raw),512)])
    if len(short) > 80:
        short = short[np.argsort(-short[:, 2]*short[:, 3])[:80]]
    if not len(short):
        return short
    return profile(plane, short, 17, True)


def pool(gray, accepted, pending, ranked, other, book_level):
    """Keep v2's decisions first. Later candidates can only fill gaps."""
    def seven(a):
        return np.asarray(a, 'f').reshape(-1, 7)
    accepted, pending = seven(accepted), seven(pending)
    level = float(book_level or review.context(gray, accepted))
    ranked = np.asarray([z[:6] for z in ranked], 'f').reshape(-1, 6)
    ranked = ranked[(ranked[:, 5] < .48)][:48]
    extra = np.column_stack((ranked[:, :5], .46+.47*ranked[:, 5], np.full(len(ranked), 2)))
    short = islands(gray, level)
    seeds = np.column_stack((short, np.zeros(len(short)), np.full(len(short), 3)))
    base = np.concatenate((accepted, pending))
    raw = np.concatenate((seven(other), extra, seeds)).astype('f')
    if not len(raw):
        return base,level
    raw[:, 4] = (raw[:, 4]+90.)%180.-90.
    x,y,w,h = raw[:, :4].T
    good = (x >= 0) & (x < gray.shape[1]) & (y >= 0) & (y < gray.shape[0])
    good &= (h >= 3.5) & (w >= 8) & (w < 22*h) & (w < .65*max(gray.shape))
    raw = raw[good]
    # Fast vectorized duplicate check using both boxes' local axes.
    if len(raw):
        rows = np.concatenate((base, raw))
        ax = axes(rows)[0][:, :2]
        d = raw[:, None, :2]-rows[None, :, :2]
        shift = np.abs((d[:, :, None, :]*ax[None]).sum(-1))
        near = (shift <= rows[None, :, 2:4]*.41+.7).all(2)
        angle = np.abs((raw[:, None, 4]-rows[None, :, 4]+90)%180-90)
        same = ((shift < rows[None, :, 2:4]*.24+.6).all(2) & (angle < 12))
        overlap = near[:, :len(base)].any(1) | np.tril(same[:, len(base):], -1).any(1)
        raw = raw[~overlap]
    if not len(raw):
        return base,level
    return np.concatenate((base, raw[:72])),level


def descriptors(gray, rows, count, level):
    """Measure strip ends, neighboring strokes and transmission across sides."""
    a = np.ascontiguousarray(rows[:, :5], dtype='f')
    desc = review.describe(gray, rows, level)
    prob = review.evaluate(desc, review.verifier())
    px = review.interior(gray, a)
    low, mid, high, top = np.percentile(px, [5, 50, 95, 99], axis=1)
    high = np.maximum(high, 10)
    target = np.full(len(rows), level) if level else high
    out = [prob, np.minimum(a[:, 2],a[:, 3]), high, mid-low, high-mid, top-high,
           abs(high-target)/target, abs(top-target)/target, (px < 11).mean(1),
           (px > target[:, None]+17).mean(1), (abs(px-target[:, None]) < 8).mean(1)]
    # Compare the two end caps and the long edges separately. A glyph
    # often flares out at a corner or has a second border beyond the tip.
    ax, span, depth = axes(a)
    tangent = np.roll(ax,-1,axis=1)
    center = a[:,None,:2]+.5*ax*depth[:,:,None]
    t = np.linspace(-.43,.43,21,dtype='f')
    xy = center[:,:,None,:]+tangent[:,:,None]*span[:,:,None,None]*t[None,None,:,None]
    steps = np.array([-2.,-1.1,-.5,.5,1.1,2.,3.5,5.5,9.], 'f')
    q = read(gray,xy[:,:,:,None]+ax[:,:,None,None]*steps[None,None,:,None])
    inside,inner,near,far,outer,outside,beyond,tail,next_ = q.transpose(3,0,1,2)
    local = np.minimum(target,high+8)[:,None,None]/248
    jump = outside-inside
    stable = (jump>33) & (abs(inside-local*outside) < 15)
    cross = (outer-inner > 23) & (abs(inner-local*outer)<23)
    core = np.maximum(20.,high)[:,None,None]
    adjacent = (abs(beyond-core)<11) & (abs(tail-core)<15)
    fade = (outer > core+26) & (tail < core+12)
    repeat = (outside > core+20) & (abs(next_-core)<14)
    sharp = (far-near)/np.maximum(32,jump)
    for signal in [stable, cross, adjacent, fade, repeat, (outside<20)|(beyond<20),
                   (inside>core+12), (outside-inside>35)&(sharp>.36)&(sharp<.91),
                   (abs(jump)>26)&(abs(inner-inside)<10)&(abs(outer-outside)<15)]:
        edge = signal.mean(2)
        out.extend([edge.min(1), edge.mean(1),
                    edge[:,::2].mean(1), edge[:,1::2].mean(1)])
    # Extension of a continuous line across a corner versus a clean cutoff.
    beyond_end = np.array([1.5,3.,5.,8.,12.],'f')
    tang = .5*span[:,:,None]+beyond_end
    tip = center[:,:,None,:]+tangent[:,:,None]*tang[:,:,:,None]
    ext = read(gray,tip+ax[:,:,None]*1.5)-read(gray,tip-ax[:,:,None]*1.5)
    out.extend([(ext>36).mean((1,2)), (ext>36).mean(2).max(1)])
    # Compare with neighboring accepted strips. Never count a box itself.
    ref = a[:count]
    if count:
        delta = a[:,None,:2]-ref[None,:,:2]
        dist = np.linalg.norm(delta,axis=2)/np.maximum(16,a[:,2,None])
        dh = abs(high[:,None]-high[None,:count])/high[:,None]
        aligned = abs((a[:,None,4]-ref[None,:,4]+90)%180-90)<9.
        thick = abs(np.log(a[:,None,3]/ref[None,:,3]))<.32
        valid = (dist>.15) & (dist<6.)
        out.extend([np.where(valid,dh,1.).min(1),
                    (valid & (dh<.09)).sum(1), (valid & thick & aligned & (dh<.13)).sum(1)])
    else:
        out.extend([np.ones(len(a)),np.zeros(len(a)),np.zeros(len(a))])
    return np.column_stack([desc,*out]).astype('f')

@lru_cache(maxsize=1)
def model():
    with np.load(Path(__file__).with_name("context.npz"), allow_pickle=False) as z:
        return z["confirm"], z["recover"]


def lattice(rows, count):
    """Repeated, similarly thick strokes in two directions suggest a weave.

    Parallel strips alone never trigger this veto. Limit the neighborhood so
    different panels with different strip angles are not combined.
    """
    result = np.zeros(len(rows), bool)
    if count < 4:
        return result
    ref = rows[:count]
    for start in range(0, len(rows), 96):
        group = rows[start:start+96]
        delta = group[:, None, :2]-ref[None, :, :2]
        dist = np.linalg.norm(delta, axis=2)
        width = group[:, None, 3]
        near = (dist>width*.75) & (dist<np.maximum(group[:,None,2]*2.2, width*11))
        near &= abs(np.log(width/ref[None,:,3])) < .37
        angle = abs((group[:,None,4]-ref[None,:,4]+90)%180-90)
        parallel = (near & (angle < 7)).sum(1)
        crossing = (near & (angle > 78)).sum(1)
        result[start:start+len(group)] = (parallel>=1) & (crossing>=2)
    return result


def repeated_strokes(rows,x):
    """Check the weak proposals too, so missing pieces of a grid are visible.

    Only trust crossed groups with several bars and ink outside the strip.
    One parallel group or an unrelated edge in the panel cannot qualify.
    """
    suspect = (x[:,2]<.014) & (x[:,73]<.39) & (x[:,77]<.48) & (x[:,93]>.05)
    for i in np.flatnonzero(suspect):
        row = rows[i]
        dist = np.linalg.norm(rows[:,:2]-row[:2],axis=1)/row[3]
        neighbors = (dist>.65) & (dist<16.) & (abs(np.log(rows[:,3]/row[3]))<.39)
        angle = abs((rows[:,4]-row[4]+90)%180-90)
        across = np.count_nonzero(neighbors & (angle>77))
        along = np.count_nonzero(neighbors & (angle<10))
        suspect[i] = across>=1 and along>=1 and across+along>=4
    return suspect


def nearby_bands(rows,x,anchors):
    """Require matching tilt, thickness, separation and interior brightness."""
    ref=rows[anchors]
    theta=np.deg2rad(ref[:,4])
    strength=np.maximum(ref[:,5],x[anchors,61])
    out=np.zeros(len(rows))
    for start in range(0,len(rows),96):
        b=rows[start:start+96]
        delta=b[:,None,:2]-ref[None,:,:2]
        dx=abs(delta[:,:,0]*np.cos(theta)+delta[:,:,1]*np.sin(theta))
        dy=abs(delta[:,:,1]*np.cos(theta)-delta[:,:,0]*np.sin(theta))
        span=np.maximum(ref[None,:,2],b[:,None,2])
        h=.5*(b[:,3,None]+ref[None,:,3])
        width=abs(ref[None,:,3]-b[:,3,None])/h
        angle=abs((b[:,4,None]-ref[None,:,4]+90)%180-90)
        high=x[start:start+len(b),63,None]
        level=abs(high-x[None,anchors,63])/np.maximum(high,20)
        valid=(dy>.76*h) & (dy<6*h) & (dx<.77*span)
        neighbors=valid*strength*np.exp(-((angle/10)**2+(width/.36)**2+(level/.22)**2))
        out[start:start+len(b)]=neighbors.max(1)
    return out


def decide(rows, x, count, held, scores, calibrated):
    """Return keep / review / reject. Protect existing confident detections.

    A new candidate must meet a higher bar than a previously accepted one.
    The scores are votes, not calibrated probabilities.
    """
    old = np.arange(len(rows)) < count
    pending = ~old & (np.arange(len(rows)) < count+held)
    interlaced = lattice(rows, count+held)
    rank = rows[:, 5]
    review_vote = x[:, 61]
    high, spread = x[:, 63], x[:, 64]+x[:, 65]
    off_level = x[:, 67]
    edge_support = x[:, 73]
    continuation = x[:, 108]
    # A shaded stroke that is far darker than the book has little usable
    # variation. Retain complex dark bars and large strokes crossing a bar.
    # Columns 0..60 are the original review features. The following
    # indices refer to the contour signals and neighbor measurements above.
    matching_fraction, near_support = x[:,71], x[:,77]
    peers, parallel = x[:,111], x[:,112]
    ink = (high < 57) & (spread < 17) & (matching_fraction < .065)
    off = (off_level>.34) & (matching_fraction<.065)
    # A string of narrow strokes needs corroboration. Neighbor support on a
    # woven pattern is unreliable since either direction can reinforce itself.
    patterned = repeated_strokes(rows,x)
    thin = x[:, 2] < .012
    close = (off_level<.17) & (matching_fraction>.03)
    crossing = (continuation>=.25) & (edge_support<.34)
    weave = interlaced & (thin | (continuation>.38)) & (near_support<.54)
    gate = np.where(ink | off, .60, .16)
    if calibrated:
        # A foreground highlight may lift the upper percentile. Keep the
        # match if a useful interior still agrees with the book.
        protected = (close & ((rank>=.83) | (peers>0) | (review_vote>.76)))
        protected |= (matching_fraction>.25) & (review_vote>.29) & ~thin
        protected |= (edge_support>.52) & (off_level<.18)
        gate = np.where(protected, .009, gate)
        gate = np.where(thin & crossing & (review_vote<.6), .82, gate)
        gate = np.where((~thin) & (peers>0) & close & (rank>.76), .005, gate)
    else:
        dark_bar = (review_vote>.88) & (edge_support>.59) & (rank>.80)
        gate = np.where(dark_bar | ((rank>.94) & (review_vote>.93)), .075, gate)
    poor = (scores < gate) | weave
    weak_stroke = thin & (review_vote<.49) & crossing & (near_support<.51)
    poor |= weak_stroke & (scores<.90)
    poor |= thin & (near_support<.44) & (continuation>.24) & (parallel>=1) & (review_vote<.74)
    # Multi-level books can contain two valid opacity families. Preserve
    # strong, straight bars even when the book's dominant level is brighter.
    if calibrated:
        poor &= ~((rank>.92) & (review_vote>.91) & (edge_support>.61) & ~interlaced)
        poor &= ~((rank>.90) & (peers>0) & close & (review_vote>.33) &
                  (x[:,2]>.009) & ~interlaced & ~ink)
    poor |= patterned
    poor |= ink & off & (rank<.87) & (edge_support<.66)
    # Rescue new candidates only when at least one other independent cue
    # agrees. A low score alone must never trigger a new review prompt.
    consistent = ((edge_support>.26) & (near_support>.37)) | (review_vote>.32)
    restore = (scores >= np.where(pending, .77, .92)) & consistent & ~interlaced & ~ink
    if not calibrated:
        restore &= (scores >= .965) & (review_vote >= .34)
    else:
        restore &= (off_level<.26) | (matching_fraction>.18)
        restore &= ~thin | ((continuation<.30) & (edge_support>.32))
        # A neighboring accepted band can corroborate a weaker rectangle.
        # Only confident survivors can serve as anchors; never chain rescues.
        anchors = old & ~poor & ~interlaced & (scores>.45)
        if anchors.any():
            peer = nearby_bands(rows,x,anchors)
            paired = (peer>.60) & (off_level<.165) & (x[:,2]>.015) & ~interlaced
            restore |= paired & (scores>.19) & (review_vote>.035) & ~ink
    keep = (old & ~poor) | (~old & restore & ~patterned)
    uncertain = (old & poor & ~interlaced & (scores >= np.maximum(.08, gate*.65)) & ~ink) | (pending & (scores>=.065))
    return keep, uncertain & ~keep & ~patterned


def sort_candidates(gray, active, pending, ranked, reserve_rows, book_level, existing, region):
    """The original detector owns geometry. Context cannot edit manual boxes."""
    from auto_select import duplicate
    from ink_bands import likely_stroke, opaque
    from refit import allow_rim
    from ui_locale import tr

    def row(r):
        return r.x,r.y,r.w,r.h,r.angle,r.score or 0.,int(r.origin=='tone_band')

    n, h = len(active), len(pending)
    rows,level = pool(gray, [row(r) for r in active], [row(r) for r,_ in pending],
                      ranked, reserve_rows, book_level)
    if not len(rows):
        return active,pending
    # Ignore opaque glyphs and duplicates before examining the pattern.
    prior = (*existing,*active,*(t for t,_ in pending))
    if len(rows)>n+h:
        use = np.ones(len(rows),bool)
        for j in range(n+h,len(rows)):
            r = region(*map(float,rows[j,:5]))
            use[j] = not (likely_stroke(r) or opaque(gray,r) or
                any(duplicate(r,s) for s in prior
                    if abs(s.x-r.x)+abs(s.y-r.y) < s.w+s.h+r.w+r.h))
        rows = rows[use]
        if not len(rows):
            return active,pending
    x = descriptors(gray, rows, n, level)
    confirm,recover = model()
    scores = np.r_[review.evaluate(x[:n],confirm), review.evaluate(x[n:],recover)]
    keep, uncertain = decide(rows,x,n,h,scores,bool(book_level))
    accepted = [r for i,r in enumerate(active) if keep[i]]
    waiting = []
    for i,r in enumerate(active):
        if uncertain[i]:
            waiting.append((r,tr('形状或透底亮度不确定，请核对后采用')))
    for i,(r,why) in enumerate(pending,n):
        if keep[i]:
            accepted.append(r)
        elif uncertain[i]:
            waiting.append((r,why))
    for j in np.argsort(-scores[n+h:])+n+h:
        if not keep[j]:
            continue
        a,b,w,height,angle = map(float,rows[j,:5])
        r = region(a,b,w,height,angle,score=round(.47+.32*float(scores[j]),5),origin='auto')
        if any(duplicate(r,s) for s in accepted):
            continue
        accepted.append(allow_rim(r))
    return accepted,waiting
