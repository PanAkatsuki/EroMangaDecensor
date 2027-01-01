"""Correct a paired Flat halo when only the exterior is a reliable reference."""
import cv2
import numpy as np

import flat_compact
import flat_compact_halo
import flat_paper_edge
import flat_tracks
from flat_optics import fit_transition, _transition
from engine55 import SIGMA


def _exterior(t, d, raw, free):
    """Estimate a slowly varying background along the edge, never across ink."""
    outer = d < -2.25
    donors = outer & free
    if donors.sum() < max(12, .58*outer.sum()):
        return
    level = np.median(raw[donors])
    if level < 80.:
        return
    keep = donors & (abs(raw-level) <= 7.)
    if keep.sum() < max(11, .75*donors.sum()) or np.ptp(t[keep]) < 6.:
        return
    x = t[keep] - t[keep].mean()
    slope = (x @ (raw[keep]-level))/(x@x + 5.)
    detrended = raw[keep] - slope*t[keep]
    center = np.median(detrended)
    noise = max(.7, 1.48*np.median(abs(detrended-center)))
    if noise > 3.6 or abs(slope) > .65:
        return
    ref = np.clip(center + slope*t, 0., 255.)
    stable = keep & (abs(raw-ref) < max(3., 2.5*noise))
    if stable.sum() < .62*outer.sum():
        return
    # On a shallow ramp, projecting a constant would paint a false step.
    # Extrapolate only a well-resolved normal trend over a few pixels.
    depth = d[stable] - d[stable].mean()
    slope_d = depth @ (raw-ref)[stable] / (depth @ depth + 1.)
    if abs(slope_d) > 2.1:
        return
    if abs(slope_d) > max(.48, 2.4*noise/np.sqrt(depth@depth + 1.)):
        ref = np.clip(ref + slope_d*(d-d[stable].mean()), 0., 255.)
    return ref, noise, stable


def _bias_limit(d, stable, noise, paired, high, low):
    """Permit extra scatter only with independently repeated opposite lobes."""
    support = stable.sum()/max(1, (d < -2.25).sum())
    repeat = min(1., paired/8.)
    strength = np.clip((min(high, low)-max(2.2, noise))/5., 0., 1.)
    quality = np.clip((support-.62)/.30, 0., 1.) * np.clip((3.6-noise)/2.6, 0., 1.)
    return 8. + 8.*quality*repeat*strength


def _fringe(t, d, raw, delta, old, free, ref, noise, stable,
            shift, width, high, low, error, residual):
    """Check the two flanks independently on a compact, sharply sampled edge."""
    support = stable.sum() / max(1, (d < -2.25).sum())
    if support < .8 or min(high, low) < max(3., 2.4*noise):
        return
    # Clipping and a narrow transition can depress the positive lobe.
    # Require actual overshoot above the paper, even for a strong trough.
    quality = np.clip((support-.75)*5., 0., 1.) * np.clip(1.5-.5*noise, 0., 1.)
    if high > 2.*low or low > (2.+1.5*quality)*high:
        return
    phase = (d-shift)/width
    crest = (free & (d < -.08) & (d > -1.6) & (error > 3.) &
             (residual > 2.) & (raw > ref + noise))
    # Locate the inner trough relative to the fitted transition rather
    # than assuming the same distance for differently sampled edges.
    dip = (free & (phase > .85) & (phase < 3.65) & (d > .18) & (d < 1.6) &
           (error < -4.) & (residual < -1.6) & (delta > -.33*ref))
    for group in (crest, dip):
        if group.sum() < 4 or np.ptp(t[group]) < 3.:
            return
    gap = abs(t[:, None] - t)
    adjacent = (gap <= 3.8)
    paired = ((adjacent[:, crest].sum(1) >= 2) & (adjacent[:, dip].sum(1) >= 2)
              & (adjacent[:, stable].sum(1) >= 6))
    votes = paired & dip
    if votes.sum() < 3 or np.ptp(t[votes]) < 2.:
        return
    # Estimate a separate budget for every position, excluding the point
    # being tested. One dark pen pixel cannot raise its own correction cap.
    peer = (gap > .8) & (gap < 7.5) & (abs(d[:, None]-d) < max(.58, 1.8*width))
    peers = peer[:, votes]
    count = peers.sum(1)
    typical = (peers @ -delta[votes]) / np.maximum(1, count)
    cap = np.minimum(.33*ref, typical * (1.45 + .35*quality) + 3.)
    # The inner tail may extend beyond the fitted trough on a steep edge.
    # It needs two independent neighbors at comparable depth as well.
    tail = (phase >= 3.65) & (d < 1.5) & (error < -4.) & (residual < -3.)
    dark = (dip | tail) & (count >= 2) & (-delta <= cap)
    light = (d > -1.6) & (d < .3) & (error > 2.) & (delta < 35.) & (residual > -5.)
    take = free & paired & (dark | light) & (old*delta > 0.) & (abs(old) <= abs(delta)+2.)
    if (take & dark).sum() < 2:
        return
    # Stop short of the inferred paper and preserve contrast not shared
    # by neighboring positions. Never add a second full correction.
    confidence = .75 + .17*quality
    limit = np.where(dark, np.minimum(60., typical*1.25 + 4.), 28.)
    amount = np.minimum(limit, confidence * np.maximum(0., abs(old)-noise))
    ids = np.flatnonzero(take & (amount >= .5))
    if len(ids):
        return ids, -np.sign(old[ids])*amount[ids], np.full(len(ids), confidence), True, False


def _window(t, d, raw, base, now, free, alpha, *, compact=False):
    ref_info = _exterior(t, d, raw, free)
    if ref_info is None:
        return 'contrast', None
    ref, noise, stable = ref_info
    # The far inner strip has veto power, but supplies no color. A clean,
    # incompatible second fill is a real step even if part of it is ink.
    inside = free & (d > 2.45)
    bias = raw - (1.-alpha)*ref
    uncertain = False
    if inside.sum() >= 5:
        offset = np.median(bias[inside])
        spread = np.median(abs(bias[inside]-offset))
        if abs(offset) > 16. or (spread < 1.4 and abs(offset) > 3.):
            return 'contrast', None
        uncertain = abs(offset) > max(3., .9*spread)
        # A narrow second plateau may survive between the rim and a noisy
        # interior. Agreement with the far strip is evidence for a real step.
        shoulder = bias[free & (d > 1.55) & (d < 2.45)]
        if uncertain and len(shoulder) >= 4:
            level = np.median(shoulder)
            if (abs(level-offset) < max(2., spread) and abs(level) > 2.5
                    and np.median(abs(shoulder-level)) < 1.6):
                return 'contrast', None

    # Demand both polarities in the *original* transfer error and the
    # initial inverse. A single dark stroke or uneven opacity is insufficient.
    err = raw - ref*_transition(d, 0., SIGMA, alpha)
    band = free & (d > -1.6) & (d < 2.52) & (abs(base-ref) < 53.)
    delta = base-ref
    floor = max(2., 1.4*noise)
    front = band & (d < -.08) & (err > floor) & (delta > 3.5)
    back = band & (d > .22) & (d < 1.85) & (err < -floor) & (delta < -4.)
    for group in (front, back):
        if group.sum() < 4 or np.ptp(t[group]) < 4.:
            return 'ambiguous', None
    # Keep only a paired run. The two signs have to face each other
    # locally, not just exist at opposite ends of a window.
    def support(group, radius):
        pos = t[group]
        return np.searchsorted(pos, t+radius) - np.searchsorted(pos, t-radius)
    paired = (support(front, 3.6) >= 2) & (support(back, 3.6) >= 2)
    near = band & paired & (support(stable, 2.5) >= 4)
    fit = near & (abs(d) < 1.7)
    if fit.sum() < 13 or min((near & front).sum(), (near & back).sum()) < 3:
        return 'ambiguous', None
    shift, width = fit_transition(d[fit], ref[fit], raw[fit], alpha, noise)
    if abs(shift) > .68 or width > 1.02:
        return 'ambiguous', None
    transmission = _transition(d, shift, width, alpha)
    residual = raw-ref*transmission
    # A fitted transition alone cannot represent overshoot past both
    # plateaus. Verify the ripple at other points of similar normal depth.
    ids = np.flatnonzero(near)
    z, u = d[ids], t[ids]
    along = abs(u[:, None]-u)
    depth = abs(z[:, None]-z)
    peers = (along > .85) & (along < 12.) & (depth < .49)
    weights = peers * np.exp(-.5*(depth/.25)**2)
    values = residual[ids]
    mass = weights.sum(1)
    echo = (weights @ np.clip(values, -16., 16.))/np.maximum(mass, .01)
    mismatch = abs(values-echo)
    high = np.median(values[front[ids]])
    low = -np.median(values[back[ids]])

    # The core fit excludes high-contrast points, including clipped edges.
    # Only after fitting may a repeated pair supply a wider correction budget.
    fringe = None
    if compact and noise <= 1.8 and width < SIGMA and abs(shift) < .45:
        fringe = _fringe(t, d, raw, delta, now-ref, free, ref, noise, stable,
                         shift, width, high, low, err, residual)
    fallback = ('outside', fringe) if fringe is not None else None

    relaxed = False
    # A real change of stock shifts the inner plateau, whereas a ripple
    # returns below it. Demand that reversal for uncertain shoulders.
    if inside.sum() >= 5 and abs(offset) > 8.:
        pairs = min((near & front).sum(), (near & back).sum())
        if abs(offset) > _bias_limit(d, stable, noise, pairs, high, low):
            return fallback or ('contrast', None)
        relaxed = True
    if uncertain or relaxed:
        dip = near & (d > .86) & (d < 1.54)
        excess = min(abs(offset), 8.) + .25*max(0., abs(offset)-8.)
        if (min(high, low) < max(2.2, noise, .78*excess) or
                max(high, low) > 2.*min(high, low) or
                dip.sum() < 3 or np.median(bias[dip]) > -.65*excess):
            return fallback or ('contrast', None)
    plausible = (mass >= 1.25) & (mismatch < np.maximum(6.+noise, .75*abs(echo)+2.))
    consistent = (mass >= 1.25) & (abs(values) <= 3.+noise)
    valid = plausible | consistent
    for group in (front, back):
        votes = group[ids]
        if (valid & votes).sum() < max(3, .56*votes.sum()):
            return fallback or ('ambiguous', None)

    # Leave the uncertainty of the background in place. Only reduce a
    # remaining deviation of the original sign, without crossing the guide.
    old = now[ids] - ref[ids]
    change = delta[ids]
    overshot = (old*change < 0.) & (abs(old) > 5.) & (min(high, low) > 2.2)
    safe = valid & ((old*change > 0.) | overshot) & (abs(old) <= abs(change)+2.)
    safe &= (abs(change) < 40.) & (abs(values) < 20.)
    safe &= (z < 1.85) | ((echo*old > 0.) & (abs(echo) > 1.8))
    confidence = np.clip(1.-.037*noise-.018*np.minimum(mismatch, abs(values)), .65, .96)
    # Preserve excess contrast that the paired response cannot explain.
    # A pencil stroke deepens just the trough. A glint raises just the peak.
    mate = np.where(old < 0., high, low)
    extra = np.sign(old)*values - np.maximum(1.45*mate, 4.)
    local = np.sign(old)*(values-echo) - (3.+noise)
    reserve = np.maximum(0., np.maximum(extra, local))/transmission[ids]
    amount = np.minimum(30., confidence*np.maximum(0., abs(old)-.55*noise-reserve))
    move = -np.sign(old)*amount
    if not (safe & (amount >= .5)).any():
        return fallback or ('clean', None)
    if fringe is None:
        return 'outside', (ids[safe], move[safe], confidence[safe], False, relaxed)

    # Both candidates refer to the same pre-pass values. Keep the closer
    # result rather than adding the two estimates or dropping prior work.
    shift_map, weight = np.zeros((2, len(t)))
    shift_map[ids[safe]], weight[ids[safe]] = move[safe], confidence[safe]
    index, candidate, priority, _, _ = fringe
    before = now[index] - ref[index]
    better = abs(before+candidate) < abs(before+shift_map[index])
    shift_map[index[better]] = candidate[better]
    weight[index[better]] = priority[better]
    use = np.flatnonzero(weight)
    return 'outside', (use, shift_map[use], weight[use], bool(better.any()), relaxed)


def _tips(patch, current, result, side, free, take, protected, near_ink, paper_ids=None):
    """Extend a measured pair to unsampled vertices, never use them as donors."""
    y, x = side.y, side.x
    raw = patch.raw[y, x]
    base = patch.base[y, x]
    count = 0
    for index, distance in ((side.index, side.t), (side.index+1, side.length-side.t)):
        near = free & (distance < 6.5)
        outer = near & (side.d < -2.25)
        if outer.sum() < 10 or not (take & near).any():
            continue
        ref = np.median(raw[outer])
        if np.mean(abs(raw[outer]-ref) <= 3.) < .8:
            continue
        bright = near & (side.d < -.06) & (side.d > -1.6) & (raw > ref+1.)
        dark = near & (side.d > .18) & (side.d < 1.55) & (base < ref-10.)
        dark &= (base > .67*ref) & (abs(result[y, x]-ref) < 12.)
        on_paper = paper_ids is not None and ref >= 249.
        if on_paper:
            # Three nearby confirmed corrections replace the clipped crest.
            confirmed = np.zeros_like(free)
            confirmed[paper_ids] = take[paper_ids]
            dark = confirmed & near & (side.d > .18) & (base < ref-10.)
            dark &= (result[y, x] > ref-26.)
        if dark.sum() < 3 or np.min(distance[dark]) > 3. or (not on_paper and bright.sum() < 3):
            continue
        strength = np.median(ref-base[dark])
        vx, vy = patch.contour.vertices[index % patch.contour.count]
        # The shared geometry intentionally drops the first 1.25 px of
        # each strip. Do not claim any regular sample of an adjoining edge.
        lower = -.5 if on_paper else .2
        yy, xx = np.nonzero(patch.owned & ~protected & ~near_ink &
                            (patch.dist > lower) & (patch.dist <= 1.25))
        close = (xx+.5-vx)**2 + (yy+.5-vy)**2 <= 2.*1.25**2
        yy, xx = yy[close], xx[close]
        if not len(xx):
            continue
        skip = np.zeros(len(xx), bool)
        for line in patch.contour.sides:
            skip |= np.any((yy[:, None] == line.y) & (xx[:, None] == line.x), axis=1)
        pos = yy, xx
        deficit = ref-patch.base[pos]
        remaining = ref-current[pos]
        allowed = ~skip & (remaining > 5.) & (remaining <= deficit+2.)
        allowed &= (deficit < np.minimum(.33*ref, 1.6*strength+6.))
        if patch.contour.border_fixed is not None:
            allowed &= ~patch.contour.border_fixed[pos]
        allowed &= patch.contour.valid[pos] & (result[pos] == current[pos])
        move = np.minimum(.86*(remaining-1.), min(58., 1.25*strength))
        result[yy[allowed], xx[allowed]] += move[allowed]
        count += int(allowed.sum())
    return count


def refine(patch, current, protected, stats, *, crossing=None):
    """Combine overlapping estimates once, using the pre-pass snapshot."""
    checked = accepted = raised = lowered = relaxed = 0
    result = current
    detail, sides = {}, []
    near_ink = None
    compact = flat_compact._compact(patch.contour)
    tracks = {} if compact else flat_tracks.proposals(patch, protected)
    adaptive = endpoints = aligned = paper = 0
    for side in patch.contour.sides:
        pos = side.y, side.x
        t, d = side.t, side.d
        key = int(side.index)
        free = ~protected[pos] & patch.contour.valid[pos]
        if patch.contour.border_fixed is not None:
            free &= ~patch.contour.border_fixed[pos]
        region = patch.owned[pos] & (d > -1.6) & (d < 2.52)
        writable = region & free
        if not writable.any():
            detail[key] = ('protected' if region.any() else 'handled', 0, None)
            continue
        if np.ptp(t) < 6. or (free & (d < -2.25)).sum() < 12:
            continue
        raw, base, now = patch.raw[pos], patch.base[pos], current[pos]
        total, mass, votes = np.zeros((3, len(t)))
        reason = 'short'
        paired = False
        # Anchor windows to the vertex. The final, shorter interval at
        # either end still has to supply its own foreground evidence.
        for i in range(max(0, int((t[0]-10.)//8.)), int((t[-1]+10.)//8.)+1):
            mid = i*8.
            lo, hi = np.searchsorted(t, [mid-10., mid+10.])
            part = slice(lo, hi)
            if hi-lo < 30 or not writable[part].any():
                continue
            checked += 1
            state, proposal = _window(t[part]-mid, d[part], raw[part], base[part],
                                      now[part], free[part], patch.opacity, compact=compact)
            if proposal is None:
                if reason == 'short' or state != 'contrast':
                    reason = state
                continue
            ids, move, confidence, narrow, extra = proposal
            ids += lo
            if not writable[ids].any():
                continue
            accepted += 1
            relaxed += int(extra)
            paired |= narrow
            adaptive += int(narrow)
            w = (1.-.08*abs(t[ids]-mid))*confidence
            total[ids] += w*move
            votes[ids] += w*confidence
            mass[ids] += w
        track_ids = None
        if key in tracks:
            # Use the opposite edge for confirmation only. The actual
            # correction uses same-row samples and the remaining error.
            ids, guide, scale = tracks[key]
            previous = total[ids]/np.maximum(mass[ids], .01)
            limit = np.minimum(46., 1.35*scale*guide)
            # Account for all earlier passes in the same budget. A small
            # residual is more likely normal paper variation than a seam.
            remaining = guide-now[ids]
            aim = np.minimum(limit - np.maximum(0., now[ids]-base[ids]), .86*(remaining-1.))
            aim[remaining < np.maximum(5., .25*scale*guide)] = 0.
            use = (aim > np.maximum(1., previous)) & (previous >= 0.)
            track_ids = ids[use]
            total[track_ids] = aim[use]
            mass[track_ids] = 1.
            votes[track_ids] = .86
        paper_ids = None
        clipped = None if key in tracks else flat_paper_edge.proposal(side, patch, free, now)
        if near_ink is None and (clipped is not None or mass.any()):
            near_ink = cv2.erode(np.asarray(patch.base, dtype='f'), np.ones((3, 3), 'uint8')) < 110.
        if clipped is not None:
            ids, aim = clipped
            previous = total[ids]/np.maximum(mass[ids], .01)
            use = (aim > np.maximum(1., previous)) & (previous >= 0.)
            use &= ~near_ink[pos][ids]
            paper_ids = ids[use]
            total[paper_ids] = aim[use]
            mass[paper_ids] = 1.
            votes[paper_ids] = .88
        if mass.any():
            # Don't brighten the anti-aliased tail of an adjacent dark line.
            writable &= ~(near_ink[pos] & (total > 0.) & (d > .65))
        new = now+total/np.maximum(mass, .01)
        take = writable & (mass > 0.) & (np.rint(new) != np.rint(now))
        if not take.any():
            detail[key] = (reason, 0, None)
            continue
        if result is current:
            result = current.copy()
        result[side.y[take], side.x[take]] = new[take]
        tips = 0
        if paper_ids is not None and take[paper_ids].any():
            tips = _tips(patch, current, result, side, free, take, protected, near_ink, paper_ids)
        elif compact and paired:
            tips = _tips(patch, current, result, side, free, take, protected, near_ink)
        endpoints += tips
        if track_ids is not None:
            aligned += int(take[track_ids].sum())
        if paper_ids is not None:
            paper += int(take[paper_ids].sum())
        raised += int((new[take] > now[take]).sum()) + tips
        lowered += int((new[take] < now[take]).sum())
        sides.append(key)
        detail[key] = ('outside', int(take.sum()) + tips, float(np.mean(votes[take]/mass[take])))
    halo = flat_compact_halo.residuals(patch, current, result, protected) if compact else (
        flat_tracks.residuals(patch, current, result, protected, crossing))
    if halo is not None:
        y, x, new, owner = halo
        if result is current:
            result = current.copy()
        fresh = result[y, x] == current[y, x]
        result[y, x] = new
        raised += int((fresh & (new > current[y, x])).sum())
        lowered += int((fresh & (new < current[y, x])).sum())
        for key in np.unique(owner).tolist():
            if key not in sides:
                sides.append(key)
            n = detail.get(key, ('', 0, None))[1]
            detail[key] = ('outside', n+int((fresh & (owner == key)).sum()), None)
        sides.sort()
    stats.update(flat_guided_checked=checked, flat_guided_accepted=accepted,
                 flat_guided_halo=0 if halo is None or not compact else len(halo[0]),
                 flat_guided_cross=0 if halo is None or compact else len(halo[0]),
                 flat_guided_relaxed=relaxed, flat_guided_adaptive=adaptive,
                 flat_guided_tips=endpoints, flat_guided_aligned=aligned,
                 flat_guided_paper=paper,
                 flat_guided_up=raised, flat_guided_down=lowered,
                 flat_guided_pixels=raised+lowered, flat_guided_sides=sides)
    flat_compact.report_sides(patch.contour, detail, field='flat_guided_sides')
    return result
