"""Check unedited Flat boundary pixels against both sides of the outline.

All observations come from one immutable snapshot. Coordinates are along
and normal to the nearest finite edge, including for polygon tiles.
"""
from dataclasses import dataclass

import cv2
import numpy as np

import flat_compact


@dataclass
class Reference:
    level: np.ndarray
    depth: np.ndarray
    spread: np.ndarray
    slope: np.ndarray
    confident: np.ndarray
    samples: np.ndarray


@dataclass
class Estimate:
    level: np.ndarray
    slope: np.ndarray
    noise: np.ndarray
    valid: np.ndarray
    # Signed direction from the reliable reference to the weak side.
    # +1 uses the exterior, -1 uses the interior, 0 requires both sides.
    tier: np.ndarray
    gap: np.ndarray
    observed: np.ndarray


def _median(data, mask):
    ordered = np.sort(np.where(mask, data, np.inf), axis=1)
    n = mask.sum(1)
    i = np.arange(len(n))
    return np.where(n > 0, .5*(ordered[i, n//2]+ordered[i, np.maximum(0, n-1)//2]), 0.)


def _neighbors(t, targets, anchors, radius):
    """Gather a bounded strip about each normal. Never cross a vertex."""
    u = t[targets]
    v = t[anchors]
    lo = np.searchsorted(v, u-radius)
    count = np.searchsorted(v, u+radius, side='right')-lo
    offset = np.arange(max(1, count.max()))
    ids = anchors[np.minimum(len(anchors)-1, lo[:, None]+offset)]
    return ids, offset < count[:, None]


def _reference(t, d, tone, centers, anchors):
    if not len(anchors):
        empty = np.zeros(len(centers))
        return Reference(empty, empty, empty, empty, empty.astype(bool), empty.astype(int))
    ids, valid = _neighbors(t, centers, anchors, 4.25)
    # A very thin band can overlap the interior sample strip.
    valid &= ids != centers[:, None]
    dt = t[ids]-t[centers, None]
    # Prefer a short run through the pixel. A wider search can supply
    # missing samples, but cannot outvote a different tone at its center.
    close = valid & (abs(dt) <= 2.15)
    local = np.where((close.sum(1) >= 6)[:, None], close, valid)
    values = tone[ids]
    median = _median(values, local)
    deviation = abs(values-median[:, None])
    mad = _median(deviation, local)
    keep = local & (deviation <= np.clip(2.8*mad[:, None]+1., 3., 14.))
    weight = keep / (1.+.34*dt**2)
    weight /= np.maximum(1.e-8, weight.sum(1, keepdims=True))
    z = d[ids]
    level = (weight*values).sum(1)
    depth = (weight*z).sum(1)
    # Split a smooth ramp from two offset constant levels. The slope is
    # estimated on each shoulder, without any candidate boundary pixels.
    dz = z-depth[:, None]
    slope = (weight*dz*(values-level[:, None])).sum(1)/(.14+(weight*dz**2).sum(1))
    spread = _median(abs(values-level[:, None]-dz*slope[:, None]), keep)
    good = (keep.sum(1) >= 4) & (keep.sum(1) >= .62*local.sum(1))
    good &= (abs((weight*dt).sum(1)) < 1.) & ((keep & (abs(dt)<1.3)).sum(1) >= 2)
    good &= (mad < 8.) & (spread < 6.) & (level > 53.)
    return Reference(level, depth, spread, slope, good, keep.sum(1))


def _predict(t, d, tone, centers, outside, inside):
    left = _reference(t, d, tone, centers, outside)
    right = _reference(t, d, tone, centers, inside)
    gap = right.level-left.level
    distance = np.maximum(1., right.depth-left.depth)
    # Predict a continuation of the measured tones. Large jumps with
    # two flat shoulders are genuine boundaries and must stay sharp.
    ramp = .5*(left.slope+right.slope)*distance
    noise = np.maximum(left.spread, right.spread)
    valid = left.confident & right.confident
    valid &= abs(gap) < np.minimum(32., 8.+1.7*noise+np.maximum(0., np.sign(gap)*ramp))
    valid &= (abs(gap) < 12.+noise) | (abs(gap-ramp) < 7.+noise)
    w = np.clip((d[centers]-left.depth)/distance, 0., 1.)
    # Only one reliable flank: project its local slope a short distance.
    # If two good flanks disagree, keep the veto from the two-sided fit.
    outer_only = left.confident & ~right.confident
    inner_only = right.confident & ~left.confident
    tier = outer_only.astype(np.int8) - inner_only.astype(np.int8)
    single = tier != 0
    lead = np.where(outer_only, left.level, right.level)
    near = np.where(outer_only, left.depth, right.depth)
    trend = np.where(outer_only, left.slope, right.slope)
    dev = np.where(outer_only, left.spread, right.spread)
    slope = np.clip(trend, -2.5, 2.5) * .6
    projection = np.clip(lead + (d[centers]-near)*slope, 0., 255.)
    # A noisy or sparse secondary estimate can restrict the correction,
    # but cannot replace the primary reference.
    secondary = np.where(outer_only, right.level, left.level)
    observed = np.where(outer_only, right.samples, left.samples) >= 2
    agreement = np.where(observed, secondary-projection, 0.)
    shift = .22*np.clip(agreement, -20., 20.)
    eligible = single & (abs(trend) < 6.5)
    return Estimate(np.where(single, projection+shift, left.level+w*gap),
                    np.where(single, slope, gap/distance), np.where(single, dev, noise),
                    valid | eligible, tier, agreement, observed)


def _limited_support(estimate, donors, dt, z, depth, response, error, sign,
                     valid, edge_ink, ridge, double):
    """Find a local return to the reference instead of extending a fill across a step."""
    tier, noise = estimate.tier, estimate.noise
    agreement, observed = estimate.gap, estimate.observed
    # At least two independent nearby pixels towards the uncertain side
    # must corroborate the extrapolation, or the weak estimate must agree.
    across = (z-depth[:, None])*tier[:, None] > .58
    test = valid & donors & across & (abs(dt) <= 2.1)
    matches = test & (abs(response) < (6. + 1.35*noise[:, None]))
    returns = (matches.sum(1) >= 2) & (matches & (abs(dt) <= 1.35)).any(1)
    close = observed & (abs(agreement) <= 7. + noise)
    # A target within the two measured levels is consistent with a real
    # transition. Only correct an excursion beyond both estimates.
    margin = np.maximum(0., -sign*agreement)
    excursion = error - margin + .22*np.minimum(20., margin)
    floor = 3. + 1.05*noise
    reliable = (returns | close) & (~observed | (abs(agreement) < 38.))
    # A paired bright/dark halo can occupy the full width of the band,
    # leaving no clean return on that normal. Require unprotected samples
    # on the opposite lobe, beyond both possible fill tones.
    opposite = valid & donors & (z*depth[:, None] < 0.) & (abs(z) < 1.6) & (abs(dt) < 2.6)
    counter = np.maximum(0., sign*agreement)
    evidence = opposite & (-response > (counter+floor)[:, None]) & (-response < 66.)
    echo = double & (abs(depth) < 1.48) & (evidence.sum(1) >= 2)
    echo &= (evidence & (abs(dt) < 1.3)).any(1) & observed & (abs(agreement) < 31.)
    reliable |= echo
    # Preserve shallow pen lines. An isolated pulse can be repaired when
    # local samples return to the background on both sides of the pulse.
    bright = sign < 0
    allow = ~ridge | (bright & (returns | close) & (excursion > floor+3.))
    allow |= echo & (excursion > floor+2.) & (bright | ~edge_ink)
    cap = np.where(bright, 58., np.where(echo, 42., 22.))
    cap = np.where(edge_ink & ~(echo & bright), np.minimum(cap, 12.+noise), cap)
    accept = reliable & allow & (excursion > floor) & (error < cap)
    # A soft pen flank may itself look like an isolated dark speck.
    # If a stronger core crosses the boundary beside it, preserve both.
    shadow = valid & (abs(dt) < 1.85) & (response > np.maximum(12., error[:, None]+3.))
    crossing = (shadow & (z < -.65)).any(1) & (shadow & (z > .65)).any(1)
    accept &= bright | (~edge_ink & ~crossing)
    weight = np.clip(.67-.042*noise, .38, .67)
    weight *= np.where(returns & close, 1., .83)
    weight *= np.where(edge_ink, .55, 1.)
    weight *= np.where(echo & ~bright, .64, 1.)
    change = np.minimum(12., weight*np.maximum(0., excursion-.75*floor))
    return accept, change, weight


def _adapt(side, patch, current, candidates, protected, fringe):
    pos = side.y, side.x
    t, d = side.t, side.d
    clean = ~protected[pos]
    if patch.contour.border_fixed is not None:
        clean &= ~patch.contour.border_fixed[pos]
    outer = np.flatnonzero(clean & (d < -2.05))
    inner = np.flatnonzero(clean & (d > 2.28))
    if d.max() < 3.4:
        inner = np.flatnonzero(clean & (d > 1.58) & (patch.coverage[pos] > .992))
    if max(len(outer), len(inner)) < 4:
        return 'short', None
    tone = np.clip(np.asarray(current[pos], float), 0., 255.)
    # Reference statistics stay local even when a long side spans tiles.
    estimate = _predict(t, d, tone, candidates, outer, inner)
    predicted, slope, noise = estimate.level, estimate.slope, estimate.noise
    tier = estimate.tier
    if not estimate.valid.any():
        return 'contrast', None
    delta = predicted-tone[candidates]
    error = abs(delta)
    depth = d[candidates]
    # A flat surface needs less tolerance than textured or noisy paper.
    tolerance = 2.15+1.06*noise+.15*abs(depth)
    suspect = estimate.valid & (error > tolerance)
    if not suspect.any():
        return 'clean', None

    # A stroke crossing this side often continues onto the shoulders.
    # A sustained, one-signed ridge parallel to it can also be a drawing
    # detail. Check its neighbors without requiring a run for isolated dust.
    band = np.flatnonzero(abs(d) < 3.25)
    ids, valid = _neighbors(t, candidates, band, 4.)
    dt = t[ids]-t[candidates, None]
    near = valid & (abs(dt) > .55) & (abs(d[ids]-depth[:, None]) < .6)
    sign = np.sign(delta)
    model = predicted[:, None]+slope[:, None]*(d[ids]-depth[:, None])
    response = (model-tone[ids])*sign[:, None]
    same = near & (response > np.maximum(2., .48*error[:, None]))
    follows = (same.sum(1) >= 3) & (same.sum(1) > .51*near.sum(1))
    opposite = valid & (abs(d[ids]) < 1.8) & (d[ids]*depth[:, None] < 0.) & (abs(dt) < 2.8)
    before = (model-patch.base[pos][ids])*sign[:, None]
    # Require a repeated opposite-sign lobe across the outline. A single
    # noisy sample is insufficient evidence to override a thin pen line.
    floor = np.maximum((3.+noise)[:, None], .23*error[:, None])
    inverse = opposite & (response < -floor) & (before < -floor)
    paired = (inverse.sum(1) >= 2) & (inverse & (abs(dt) < 1.35)).any(1)

    # Avoid erasing lines or inventing tone on a real brightness step.
    edge_ink = fringe[pos][candidates]
    limit = np.minimum(27., .14*predicted)
    limit = np.where(edge_ink, np.minimum(limit, 9.+noise), limit)
    # Thin anti-aliased pen lines may drift between two raster rows.
    # Check for a chain of strong, same-sign peaks on either side of
    # the candidate. Protect the core and its softer shoulders together.
    ridge = valid & (abs(d[ids]-depth[:, None]) < 1.6) & (abs(dt) > .5)
    ridge &= np.maximum(response, before) > (4.5+noise[:, None])
    continuous = ((ridge & (dt < 0)).any(1) & (ridge & (dt > 0)).any(1)
                  & (ridge.sum(1) >= 4))
    # Preserve a drifting pencil stroke even when restoration left a
    # bright neighbor on its flank. Only a clear, sustained double edge
    # on the initial inverse and on the current image can disambiguate it.
    lobe = inverse & (np.minimum(-response, -before) > (7.+noise[:, None]))
    double = paired & (lobe.sum(1) >= 3) & (lobe & (abs(dt) < .9)).any(1)
    strong = (continuous & ~double) | (follows & ~paired & (error > 7.+noise))
    accept = suspect & ~strong & (error < limit) & (tone[candidates] > 49.)
    confidence = np.clip(1.-.09*noise, .42, 1.)
    confidence *= np.where(edge_ink, .48, 1.)
    confidence *= np.where(continuous, .43, np.where(follows & ~paired, .6, 1.))
    amount = np.minimum(16., confidence*np.maximum(0., error-.62*tolerance))
    single = tier != 0
    if np.any(single & suspect):
        supported, limited, weight = _limited_support(
            estimate, clean[ids], dt, d[ids], depth, response, error, sign,
            valid, edge_ink, continuous | follows, double)
        accept = np.where(single, suspect & supported & (tone[candidates] > 49.), accept)
        amount = np.where(single, limited, amount)
        confidence = np.where(single, weight, confidence)
    if not accept.any():
        return 'ambiguous', None
    change = sign*amount
    new = np.clip(tone[candidates]+change, 0., 255.)
    take = accept & (np.rint(new) != np.rint(tone[candidates]))
    if not take.any():
        return 'clean', None
    tiers = tier[take]
    reason = ('inside', 'adapted', 'outside')[tiers[0]+1] if np.all(tiers == tiers[0]) else 'tiered'
    return reason, (candidates[take], new[take], float(confidence[take].mean()), tiers)


def refine(patch, current, writable, protected, stats):
    """Only write unclaimed, unprotected pixels in the narrow edge band."""
    result = current
    checked = reviewed = up = down = 0
    detail = {}
    used = []
    counts = np.zeros(3, dtype=int)
    fringe = None
    for side in patch.contour.sides:
        k = int(side.index)
        pos = side.y, side.x
        live = patch.owned[pos] & (side.d > -1.12) & (side.d < 1.95)
        if patch.contour.border_fixed is not None:
            live &= ~patch.contour.border_fixed[pos]
        changed = np.rint(patch.base[pos]) != np.rint(current[pos])
        reviewed += int((live & changed).sum())
        candidates = np.flatnonzero(live & ~changed & writable[pos] & ~protected[pos])
        count = len(candidates)
        checked += count
        if not count:
            reason = 'protected' if (live & protected[pos]).any() else 'handled'
            detail[k] = (reason, 0, None)
            continue
        if fringe is None:
            fringe = cv2.dilate(protected.astype('uint8'), np.ones((3, 3), 'uint8')) > 0
        reason, moves = _adapt(side, patch, current, candidates, protected, fringe)
        if moves is None:
            detail[k] = (reason, 0, None)
            continue
        ids, values, confidence, tiers = moves
        counts += np.bincount(tiers+1, minlength=3)
        target = side.y[ids], side.x[ids]
        if result is current:
            result = current.copy()
        result[target] = values
        if hasattr(stats, 'tier_data'):
            stats.tier_data.append((target, tiers))
        up += int((values > current[target]).sum())
        down += int((values < current[target]).sum())
        used.append(k)
        detail[k] = (reason, len(ids), confidence)
    stats.update(flat_continuity_checked=checked, flat_continuity_reviewed=reviewed,
                 flat_continuity_inner=int(counts[0]), flat_continuity_dual=int(counts[1]),
                 flat_continuity_outer=int(counts[2]),
                 flat_continuity_up=up, flat_continuity_down=down,
                 flat_continuity_pixels=up+down, flat_continuity_sides=used)
    flat_compact.report_sides(patch.contour, detail, field='flat_continuity_sides')
    return result
