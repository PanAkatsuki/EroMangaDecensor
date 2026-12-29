"""Recheck unweighted islands inside a verified rectangular halftone.

All measurements use the original local coordinate system. The ordinary
phase sampler supplies the proposed delta. Nothing is written until rim
and paper processing have finished.
"""
import math

import cv2
import numpy as np

from adaptive_screen import _blur
from local_screen import unit
from phase_match import _project
from phase_regular import _directions, _pair_errors
from strip_phase import _residual


def _agrees(residual, region, waves, reference):
    """Require two peaks on the island and on both spatial halves."""
    sample = _project(residual,region,waves)
    if sample is None:
        return False
    z,snr = sample
    if (min(snr)<2.7 or min(abs(z))<.6
            or max(abs(np.angle(z/reference,deg=True)))>32.):
        return False
    y,x = np.nonzero(region)
    coords = np.column_stack((x,y))
    axis = np.linalg.eigh(np.cov(coords.T))[1][:,-1]
    for ids in np.array_split(np.argsort(coords@axis),2):
        half = np.zeros_like(region)
        half[y[ids],x[ids]] = True
        z,snr = _project(residual,half,waves,48)
        if (min(snr)<1.8 or min(abs(z))<.4
                or max(abs(np.angle(z/reference,deg=True)))>38.):
            return False
    return True


def _local_support(residual,region,waves,reference,period):
    """A good region must not license all pixels in its bounding rectangle."""
    radius = max(5,round(3.*period))
    width = 2*radius+1
    y,x = np.nonzero(region)
    ys = slice(y.min(),y.max()+1)
    xs = slice(x.min(),x.max()+1)
    mask = region[ys,xs]
    def total(a):
        return cv2.boxFilter(a.astype('f'),-1,(width,width),normalize=False,
                             borderType=cv2.BORDER_CONSTANT)
    n = total(mask)
    signal = residual[ys,xs]*mask
    mean = total(signal)/np.maximum(n,1.)
    weight = unit((n-.15*width*width)/(.25*width*width))
    yy,xx = np.ogrid[ys,xs]
    for (fx,fy),ref in zip(waves,reference):
        angle = 2.*np.pi*(fx*xx+fy*yy)-np.angle(ref)
        cs,sn = np.cos(angle),np.sin(angle)
        # Subtract the local mean before projection on an irregular mask.
        real = total(signal*cs)-mean*total(mask*cs)
        imag = total(signal*sn)-mean*total(mask*sn)
        agreement = real/np.maximum(np.hypot(real,imag),1.e-5)
        weight *= unit((agreement-.45)/.38)*unit((real/np.maximum(n,1.)-.07)/.22)
    return weight[y-ys.start,x-xs.start]


def _scatter(detail,coeff,axes,region):
    result = []
    for axis in axes:
        errors = _pair_errors(detail,coeff,axis,region,40)
        if errors is None:
            return
        result.append(np.median(errors))
    return np.array(result)


def _blend(support,over,excess,src,tone,guard,delta):
    # Keep the previous curve when the grid is weak, the local noise is
    # marginal or the neighborhood itself is close to white paper.
    confidence = unit((over-1.)/2.)*unit((support-.08)/.60)*excess
    confidence *= unit((246.-tone)/12.)
    # A light dot on a darker screen can have a high value even though
    # its neighbors still provide a reliable phase. Protect clipped whites
    # at every confidence level and keep the transition continuous.
    paper = unit((252.-src)/14.)
    paper += confidence*(unit((252.-src)/5.)-paper)
    weight = support*unit((over-.5)/1.5)*excess*guard*paper
    weight *= .60+.30*confidence
    cap = 6.+3.*confidence
    return np.minimum(weight,cap/np.maximum(abs(delta),1.e-5))


def propose(raw,src,depth,fade,outer,fit,pairs,plan,precision,report,pending,trace):
    axes = _directions(pairs)
    if len(axes)<2:
        return
    core = (depth>3.)&(fade>.99)
    # Require a reliable population on this box, not just a page frequency.
    strong = core & plan.use & (plan.context>=.045) & (plan.amp>2.) & (src>24.)
    unused = core & ~plan.use
    if plan.late is not None:
        unused[plan.late[0]] = False
    minimum = max(96,math.ceil(8.*fit.period**2))
    if unused.sum()<minimum or strong.sum()<max(160,minimum):
        return
    _,labels,stats,_ = cv2.connectedComponentsWithStats(unused.astype('uint8'))
    ids = np.flatnonzero(stats[1:,cv2.CC_STAT_AREA]>=minimum)+1
    if not len(ids):
        return
    # Bound repeated tests on large noisy panels.
    ids = ids[np.argsort(-stats[ids,cv2.CC_STAT_AREA])[:8]]
    tone = _blur(src,fit.period)
    center = np.median(tone[strong])
    span = np.clip(2.*np.median(abs(tone[strong]-center)),10.,24.)
    comparable = abs(tone-center)<span
    reference = outer & comparable
    raw = np.ascontiguousarray(raw,dtype='f')
    high = np.clip(raw-cv2.GaussianBlur(raw,(0,0),1.25),-8.,8.)
    projected = _project(high,reference,fit.waves,max(160,minimum))
    if projected is None or min(projected[1])<4. or min(abs(projected[0]))<.65:
        return
    detail = src-tone
    outside = _scatter(detail,plan.coeff,axes,reference)
    if outside is None:
        return
    # Only compute the range-weighted residual within four pixels of a
    # candidate, the exact support of the spatial kernel.
    pool = np.isin(labels,ids) & comparable
    if pool.sum()<minimum:
        return
    near = cv2.dilate(pool.astype('uint8'),np.ones((9,9),'uint8'))>0
    residual = _residual(raw,near & (fade>.95),depth)
    grad = np.hypot(cv2.Sobel(tone,cv2.CV_32F,1,0,scale=.125),
                    cv2.Sobel(tone,cv2.CV_32F,0,1,scale=.125))
    verified = 0
    for label in ids:
        region = pool & (labels==label)
        if region.sum()<minimum or not _agrees(residual,region,fit.waves,projected[0]):
            continue
        measured = _scatter(detail,plan.coeff,axes,region)
        if measured is None:
            continue
        # Line art can raise scatter in one direction. Require excess on both.
        over = min((measured-outside)/np.maximum(max(1.,2.*precision),outside*.25))
        if over<=.5:
            continue
        verified += 1
        pos = np.nonzero(region)
        support = _local_support(residual,region,fit.waves,projected[0],fit.period)
        noise = plan.noise[pos]
        excess = (noise>0.)*unit((plan.sigma[pos]-np.hypot(noise,precision)-.5)/(.3*noise+1.))
        guard = unit((plan.amp[pos]-.6)/1.2)*unit((depth[pos]-3.)/2.)
        guard *= unit((src[pos]-52.)/40.)
        guard *= unit((16.-grad[pos])/10.)*unit((36.-abs(detail[pos]))/18.)
        delta = plan.delta[pos]
        weight = _blend(support,over,excess,src[pos],tone[pos],guard,delta)
        take = weight>.01
        if take.any():
            xy = tuple(coord[take] for coord in pos)
            pending.append((xy,src[xy],weight[take],delta[take]))
    if trace is not None:
        trace.facts.update(gap_candidates=len(ids),gap_verified=verified)
    if verified:
        report.update(phase_gap_regions=verified,phase_gap_candidates=len(ids))


def commit(frame,pixels):
    """Never overwrite a prior paper, rim, contrast or interior correction."""
    import pixel_trace as audit
    out = pixels.copy()
    trace = audit.active()
    for pos,baseline,weight,delta in frame.gap_updates:
        free = abs(pixels[pos]-baseline)<.001
        target = tuple(coord[free] for coord in pos)
        out[target] = np.clip(pixels[target]+weight[free]*delta[free],0.,255.)
        if trace is not None:
            trace.add_phase_weight(target,weight[free])
    frame.report['phase_gap_pixels'] = int(np.count_nonzero(np.rint(out)!=np.rint(pixels)))
    return out
