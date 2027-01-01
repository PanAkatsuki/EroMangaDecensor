"""Check automatic Flat exposure against independent, unmasked edge samples.

The page supplies a weak prior, never a replacement opacity. Score the same
source samples at every candidate so clipping cannot make a bad fit look good.
"""
from dataclasses import dataclass

import numpy as np

import flat_meter
import pixel_trace as audit


@dataclass
class Reading:
    side: int
    paper: float
    values: np.ndarray
    opacity: float
    weight: float
    paired: bool
    excluded: int


def _read(side, z, raw):
    outer = raw[z < -2.25]
    inner = raw[z > 1.75]
    if len(outer) < 9 or len(inner) < 7:
        return
    median = np.median(outer)
    donors = outer[abs(outer-median) < 7.]
    if median < 95. or len(donors) < max(8, .65*len(outer)):
        return
    paper = float(np.median(donors))
    noise = np.median(abs(donors-paper))
    if noise > 3.5:
        return
    # A robust upper cluster avoids letting a few dark pen strokes vote
    # for a stronger mask. Isolated glints above the cluster do not vote.
    level = np.percentile(inner, 70.)
    samples = inner[abs(inner-level) <= max(9., .13*level)]
    if len(samples) < max(6, .44*len(inner)):
        return
    shade = np.median(samples)
    scatter = np.median(abs(samples-shade))
    if scatter > max(6., .07*shade) or not .13*paper < shade < .87*paper:
        return
    mid = (abs(z) < .85)
    if mid.sum() < 5 or np.mean((raw[mid] > shade-15.) & (raw[mid] < paper+15.)) < .55:
        return
    # Verify both lobes in source units. An ordinary step in the drawing
    # cannot independently justify re-exposing the whole box.
    high = (z > -1.55) & (z < -.5) & (raw > paper+max(2., 1.4*noise))
    low = (z > .56) & (z < 1.57) & (raw < shade-3.) & (raw > shade-24.)
    paired = high.sum() >= 2 and low.sum() >= 2
    quality = (len(donors)/len(outer)) * (len(samples)/len(inner))
    quality /= 1. + (scatter/7.)**2 + (noise/4.)**2
    return Reading(int(side), paper, samples, 1.-shade/paper, quality,
                   bool(paired), len(inner)-len(samples))


def _readings(frame):
    outline = flat_meter._contour(frame)
    if outline is None:
        return []
    readings = []
    for side in outline.sides:
        if side.length < 7. or not np.any(side.d > 1.75):
            continue
        # Disjoint strips. Bound the work on long sides and use the real
        # polygon normals instead of re-sampling a rectangular proxy.
        n = max(1, int(np.ceil((side.length-2.5)/8.)))
        stride = max(1, int(np.ceil(n/48.)))
        for k in range(0, n, stride):
            lo, hi = np.searchsorted(side.t, np.array([k, k+1])*side.length/n)
            sel = slice(lo, hi)
            item = _read(side.index, side.d[sel], frame.raw[side.y[sel], side.x[sel]])
            if item:
                readings.append(item)
    return readings


def _consensus(frame):
    own = tuple(np.rint(frame.box.center()).astype(int))
    others = np.array([a for k, a in frame.flat_peers.items() if k != own])
    if len(others) < 2:
        return None, 0
    agree = others[abs(others - np.median(others)) < .021]
    if len(agree) < max(2, .7*len(others)):
        return None, 0
    return float(np.median(agree)), len(agree)


def _search(readings, start, peer):
    # Only sample the fully covered shoulder. Remaining subpixel transition
    # error is handled later by the fitted edge, not by changing the opacity.
    raw = np.concatenate([r.values for r in readings])
    paper = np.repeat([r.paper for r in readings], [len(r.values) for r in readings])
    weights = np.repeat([r.weight/len(r.values) for r in readings], [len(r.values) for r in readings])
    weights /= weights.sum()
    levels = np.array([r.paper for r in readings])
    centers = np.array([r.opacity for r in readings])

    def evaluate(a):
        estimate = raw/(1.-a)
        gap = abs(estimate-paper)
        error = float(weights @ np.minimum(gap, 42.))
        # White paper can saturate legitimately. Penalize excess above the
        # display ceiling, never the mere presence of original highlights.
        excess = np.clip(estimate-258., 0., 30.)
        # Give each independent window one vote as well as scoring the
        # individual samples. A single clean patch may be a different fill.
        typical = np.minimum(abs(centers-a)*levels/(1.-a), 42.).mean()
        score = (2.*error+typical)/3. + .35*float(weights @ excess) + 12.*abs(a-start)
        if peer is not None:
            score += 18.*min(.05, abs(a-peer))
        return score, error, int((estimate >= 254.5).sum())

    start = float(start)
    tried = {start: evaluate(start)}
    def sweep(center, radius, step):
        for k in range(-radius, radius+1):
            value = round(center+k*step, 5)
            if .10 < value < .90 and abs(value-start) <= .08001 and value not in tried:
                tried[value] = evaluate(value)
        return min(tried, key=lambda a: tried[a][0])
    best = sweep(start, 8, .01)
    best = sweep(best, 9, .001)
    # Do not move farther from the first solve to chase sub-quantization
    # differences between candidates when the evidence is nearly tied.
    cutoff = tried[best][0]+.25
    best = min((a for a in tried if tried[a][0] <= cutoff), key=lambda a: abs(a-start))
    return best, tried[start], tried[best], len(tried)


def calibrate(frame, block):
    before = float(block.opacity)
    report = frame.report
    def finish(reason, value=before):
        report.update(flat_feedback_reason=reason, flat_feedback_before=round(before, 6),
                      flat_feedback_after=round(value, 6))
        audit.record('flat_feedback')
        return value

    if frame.box.override is not None:
        return before
    if not .10 < before < .90 or frame.integer_step:
        return finish('weak')
    peer, count = _consensus(frame)
    readings = _readings(frame)
    sides = sorted({r.side for r in readings})
    report.update(flat_feedback_windows=len(readings), flat_feedback_sides=sides,
                  flat_feedback_peers=count, flat_feedback_ink=sum(r.excluded for r in readings))
    if len(readings) < 3 or len(sides) < 2:
        return finish('weak')
    values = np.array([r.opacity for r in readings])
    mid = np.median(values)
    spread = np.median(abs(values-mid))
    report['flat_feedback_spread'] = round(float(spread), 6)
    if spread > .035:
        return finish('conflict')
    inliers = [r for r in readings if abs(r.opacity-mid) < max(.032, 2.6*spread)]
    if len(inliers) < max(3, .64*len(readings)) or len({r.side for r in inliers}) < 2:
        return finish('conflict')
    if abs(mid-before) < .009:
        return finish('clean')
    if peer is not None and abs(peer-mid) > .045:
        peer = None
    best, old, new, tested = _search(inliers, before, peer)
    report.update(flat_feedback_candidates=tested,
                  flat_feedback_error_before=round(old[1], 3),
                  flat_feedback_clip_before=old[2])
    def reject(reason):
        report.update(flat_feedback_error_after=round(old[1], 3),
                      flat_feedback_clip_after=old[2])
        return finish(reason)

    # If entire sides see a different fill, small gains on the majority
    # are not enough to justify re-exposing the minority as well.
    mixed = len({r.side for r in inliers}) < len(sides)
    if abs(best-before) < .009 or old[1]-new[1] < max(3. if mixed else 2., .16*old[1]):
        return reject('clean')
    direction = np.sign(best-before)
    support = [r for r in inliers if direction*(r.opacity-before) > .006]
    if len(support) < .60*len(inliers) or len({r.side for r in support}) < 2:
        return reject('conflict')
    # Require independent confirmation. Optimize a shared opacity only
    # when multiple local strips show a defect on this actual boundary.
    paired = [r for r in support if r.paired]
    clipped = old[2]-new[2] >= max(4, .10*sum(len(r.values) for r in inliers))
    # A white flank can clip naturally. Without confirmation on another
    # side, require real clipping over a darker, measurable background.
    gray_clip = clipped and sum(
        np.count_nonzero(r.values >= 254.5*(1.-before)) >= 2 for r in paired if r.paper < 245.
    ) >= 2
    if not ((len(paired) >= 2 and gray_clip) or
            (len(paired) >= 3 and len({r.side for r in paired}) >= 2)):
        return reject('step')
    if best > before and (new[2] > old[2]+2 or not flat_meter._headroom(
            frame, flat_meter._contour(frame), best)):
        return reject('step')
    report.update(flat_feedback_error_after=round(new[1], 3), flat_feedback_clip_after=new[2])
    return finish('adjusted', best)
