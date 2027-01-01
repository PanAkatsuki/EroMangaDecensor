"""Remaining dark edges in Flat. Keep the original compact estimator for short contours.

Read independent shoulders at each position, then test whether a dark
trough follows the marked outline. The contour is a coordinate system,
never by itself an instruction to erase pixels.
"""
import flat_contour
import flat_single
import pixel_trace as audit
import cv2
import numpy as np


def eligible(contour, alpha):
    return .1 < alpha < .9 and bool(contour.sides)


def _compact(contour):
    points = np.asarray(contour.vertices)
    span = np.ptp(points, axis=0)
    # A rotated bounding box alone can misclassify a long narrow bar.
    if span.max() > 52. or span.min() < 4.:
        return False
    lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    return lengths.sum() <= 134. and lengths.max() <= 42.


def _coordinates(x, y, vertices):
    """Assign every pixel, including the tips, to its nearest finite edge."""
    p = np.asarray(vertices, dtype=float)
    distance = np.full(x.size, np.inf)
    side = np.zeros(x.size, int)
    arc = np.zeros(x.size)
    length = 0.
    for k, ((a, b), (dx, dy)) in enumerate(zip(p, np.roll(p, -1, axis=0) - p)):
        size = np.hypot(dx, dy)
        if size <= 1.e-6:
            continue
        u, v = x + .5 - a, y + .5 - b
        t = np.clip((u*dx + v*dy)/size, 0., size)
        squared = (u - t*dx/size)**2 + (v - t*dy/size)**2
        win = squared < distance
        side[win] = k
        arc[win] = length + t[win]
        distance[win] = squared[win]
        length += size
    return side, arc, length


def _runs(side, arc, length, d, trough, raised):
    """Require a sustained response along the tangent.

    A clipped white shoulder may lack an outer peak. Multiple independent
    sides can then verify the artifact. A single parallel stroke cannot.
    """
    gap = abs(arc[:, None] - arc)
    gap = np.minimum(gap, length - gap)
    near = (gap <= 4.4) & (gap > .55)
    same_side = side[:, None] == side
    same_depth = abs(d[:, None] - d) < .98
    peers = near & same_depth & trough[None, :]
    consistent = trough & (peers.sum(1) >= 2)
    paired = consistent & ((same_side & (gap <= 4.) & raised).sum(1) >= 2)
    runs = np.zeros(len(d), bool)
    paired_runs = np.zeros(len(d), bool)
    count = 0
    for k in np.unique(side[consistent]):
        this = side == k
        votes = this & consistent
        if votes.sum() < 3 or np.ptp(arc[votes]) < 2.:
            continue
        runs |= this
        count += 1
        if (this & paired).sum() >= 2:
            paired_runs |= this
    # A short stroke can intersect two opposite edges. For a one-signed
    # trough require a long run or corroboration around at least one turn.
    if count == 2 and not paired_runs.any():
        a, b = np.unique(side[runs])
        if min(abs(a-b), side.max()+1-abs(a-b)) > 1 and consistent.sum() < .34*length:
            runs[:] = False
    if not count:
        return runs, peers
    if count == 1:
        runs &= paired_runs
    # At an endpoint accept short continuations of an established run.
    bridge = (near & same_depth & (consistent & runs)).sum(1) >= 2
    local = (peers & same_side).sum(1)
    return ((runs & (local >= 1)) | bridge), peers


def _corroborated(patch, current, writable, protected, stats):
    contour = patch.contour
    valid = contour.valid.copy()
    if contour.border_fixed is not None:
        valid &= ~contour.border_fixed
    dist = patch.dist
    compact = _compact(contour)
    if not compact:
        stats.update(flat_compact_windows=0, flat_compact_hits=0)
    outer = -.68 if compact else -1.6
    y, x = np.nonzero(valid & (dist > outer) & (dist < 2.36))
    stats.update(flat_compact_checked=0, flat_compact_accepted=0,
                 flat_compact_pixels=0, flat_compact_guarded=0)
    if len(x) < 12 or not writable[y, x].any():
        return current
    side, arc, length = _coordinates(x, y, contour.vertices)
    stats['flat_compact_checked_sides'] = np.unique(side).tolist()
    stats['flat_compact_checked'] = len(stats['flat_compact_checked_sides'])
    stats['flat_compact_guarded'] = int((patch.owned[y, x] & protected[y, x]).sum())
    base = np.asarray(patch.base, dtype=float)
    clean = valid & ~protected & (base > 82.)
    outside = flat_contour.shoulder(x, y, clean & (dist < -2.1) & (dist > -5.8), base)
    inside = flat_contour.shoulder(x, y, clean & (dist > 2.32) & (dist < 5.8), base)
    if not compact:
        # A narrow strip may never reach the usual 2.32 px shoulder.
        # Only recover support from a near-opaque part of the coverage.
        # Neither the rim itself nor a distant edge can supply a tone.
        has_core = cv2.dilate((dist > 2.32).astype('uint8'), np.ones((11, 11), 'uint8'))
        narrow = (inside == 0.) & (outside > 100.) & (has_core[y, x] == 0)
        if narrow.any():
            center = clean & (dist > 1.52) & (dist <= 2.32) & (patch.coverage > .992)
            mid = flat_contour.shoulder(x[narrow], y[narrow], center, base)
            matches = (mid > 100.) & (abs(mid - outside[narrow]) <= 13.)
            inside[narrow] = np.where(matches, .5*(mid + outside[narrow]), 0.)
    # On white stock a nearby drawing can occupy the entire far
    # shoulder. Require local bright samples just outside the transition
    # as well as an independently established white interior.
    missing = (outside == 0.) & (inside > 249.)
    if missing.any():
        near = flat_contour.shoulder(x[missing], y[missing], clean & (dist < -.93) & (dist > -2.2), base)
        outside[missing] = np.where(near > 247., near, 0.)
    reliable = (np.minimum(inside, outside) > 100.) & (abs(inside - outside) <= 9.)
    if not reliable.any():
        return current
    pos = y, x
    d = dist[pos]
    ref = outside + (inside - outside)*np.clip((d + 3.4)/7., 0., 1.)
    amount = ref - base[pos]
    # Inspect the original raster. Clipping during inversion can hide
    # strong evidence of a bright flank on white paper.
    residual = patch.raw[pos] - ref*(1. - patch.opacity*patch.coverage[pos])
    free = reliable & ~protected[pos]
    trough = free & (d > -.34) & (amount > 4.) & (amount < .28*ref) & (residual < -1.65)
    if trough.sum() < 3:
        return current
    runs = []
    if compact:
        # A few random dark flecks repeat by chance in a noisy patch.
        # Check the signed response on the entire depth band, including
        # all bright or neutral samples that did not vote for a trough.
        coherent = False
        for lo, hi in ((.28, 1.28), (.97, 2.05)):
            band = free & (d >= lo) & (d < hi) & (abs(amount) < .28*ref)
            if band.sum() < 7:
                continue
            excess = -residual[band]
            level = np.median(excess)
            mad = np.median(abs(excess - level))
            if level > max(1.8, 1.2*mad) and np.mean(excess > 1.) >= .59:
                coherent = True
                break
        if not coherent:
            return current
        # One oblique pen mark can cross two sides close to a corner.
        # Reject evidence confined to a single thin line, even when it
        # happens to span both sides. Weight its center above its fringe.
        coords = np.stack((x[trough], y[trough]), axis=1)
        weight = np.square(amount[trough])
        coords = coords - np.average(coords, axis=0, weights=weight)
        spread = np.linalg.eigvalsh((coords.T*weight) @ coords / weight.sum())
        if spread[0] < 1.2**2:
            return current
        raised = free & (d < .62) & (residual > 2.25)
        allowed, peers = _runs(side, arc, length, d, trough, raised)
        neighbors = np.broadcast_to(np.arange(len(d)), peers.shape)
        gap = abs(arc[:, None] - arc)
    else:
        allowed, neighbors, gap, peers, runs = flat_contour.local(
            contour.vertices, side, arc, length, d, free, amount, ref, residual, trough, stats)
    use = allowed & writable[pos] & trough
    if not use.any():
        return current
    ids = np.flatnonzero(use)
    # A strong outlier beside a confirmed seam can still be pen ink.
    typical = np.nanpercentile(np.where(peers[ids], amount[neighbors[ids]], np.nan), 72, axis=1)
    correction = np.minimum(amount[ids] - .65, 1.62*typical + 4.)
    keep = (amount[ids] <= 2.2*typical + 7.) & (correction > 0.)
    # Near a protected line use the bias of independent samples at
    # the same depth. Never fill the antialiasing fringe with paper.
    core = protected | (base < 95.)
    adjacent = cv2.dilate(core.astype('uint8'), np.ones((5, 5), 'uint8'))[pos][ids] > 0
    test = ids[adjacent]
    if test.size:
        nb = neighbors[test]
        similar = ((gap[test] > 1.25) & (gap[test] < 8.) & (side[test, None] == side[nb]) &
                   (abs(d[test, None] - d[nb]) < .42) & free[nb] & (amount[nb] < .26*ref[nb]))
        supported = similar.sum(1) >= 2
        limit = np.zeros(len(test))
        if supported.any():
            bias = np.nanmedian(np.where(similar[supported], amount[nb[supported]], np.nan), axis=1)
            limit[supported] = np.maximum(0., bias) * base[pos][test[supported]] / np.maximum(1., ref[test[supported]]-bias)
        # At distance two the stroke may be near but unrelated. Allow
        # small deviations if they agree with the measured ripple.
        fringe = cv2.dilate(core.astype('uint8'), np.ones((3, 3), 'uint8'))[pos][test] > 0
        limit[~fringe] *= 1.48
        correction[adjacent] = np.minimum(correction[adjacent], limit)
        keep &= correction >= 1.
    if not keep.any():
        return current
    ids = ids[keep]
    points = y[ids], x[ids]
    # Apply the inferred total correction to the original estimate.
    # Adding the whole amount to the reviewed image would double it.
    candidate = np.minimum(255., base[points] + correction[keep])
    take = (np.rint(candidate) > np.rint(current[points])) & (current[points] >= base[points] - .5)
    if not take.any():
        return current
    accepted = ids[take]
    if runs:
        changed = np.zeros(len(d), bool)
        changed[accepted] = True
        stats['flat_compact_hits'] = sum(int(changed[r.samples].any()) for r in runs)
    out = current.copy()
    out[y[accepted], x[accepted]] = candidate[take]
    stats['flat_compact_accepted_sides'] = np.unique(side[accepted]).tolist()
    stats.update(flat_compact_accepted=len(stats['flat_compact_accepted_sides']),
                 flat_compact_pixels=int(take.sum()))
    return out


def refine(patch, current, writable, protected, stats):
    """Share one budget between corroborated rims and single-side fits."""
    prior = _corroborated(patch, current, writable, protected, stats)
    result, detail, tested, hits = flat_single.evaluate(patch, current, writable, protected, prior, stats=stats)
    checked = set(stats.get('flat_compact_checked_sides', ())) | set(detail)
    accepted = set(stats.get('flat_compact_accepted_sides', ()))
    kind = 'compact' if _compact(patch.contour) else 'supported'
    if audit.active() is not None and accepted:
        y, x = np.nonzero(np.rint(prior) != np.rint(current))
        edge = _coordinates(x, y, patch.contour.vertices)[0]
        for k in accepted:
            _, count, _ = detail.get(k, ('', 0, None))
            reason = 'mixed' if count else kind
            detail[k] = (reason, count + int((edge == k).sum()), None)
    report_sides(patch.contour, detail)
    accepted.update(k for k, (_, n, _) in detail.items() if n)
    stats.update(flat_compact_checked_sides=sorted(checked),
                 flat_compact_accepted_sides=sorted(accepted),
                 flat_compact_checked=len(checked), flat_compact_accepted=len(accepted))
    stats['flat_compact_windows'] = stats.get('flat_compact_windows', 0) + tested
    stats['flat_compact_hits'] = stats.get('flat_compact_hits', 0) + hits
    if result is not prior:
        stats['flat_compact_pixels'] = int(np.count_nonzero(np.rint(result) != np.rint(current)))
    return result


def report_sides(contour, detail, default='short', *, field='flat_contour_sides'):
    """Map local vertices to page coordinates for the inspector only."""
    trace = audit.active()
    if trace is None or trace.crop is None:
        return
    source, target = trace.crop
    offset = [roi.start + dst.start - src.start
              for roi, src, dst in zip(trace.region, source, target)]
    vertices = np.asarray(contour.vertices) + offset[::-1]
    rows = []
    for k, a in enumerate(vertices):
        reason, count, confidence = detail.get(k, (default, 0, None))
        rows.append(dict(side=k, a=a.tolist(), b=vertices[(k+1) % len(vertices)].tolist(),
                         pixels=count, confidence=confidence, reason=reason))
    merge_sides(trace.facts, rows, field)


def merge_sides(report, rows, field):
    """An edge can span tiles. Keep the strongest evidence and sum disjoint writes."""
    if field not in report:
        report[field] = rows
        return
    for item, part in zip(report[field], rows):
        n, m = item['pixels'], part['pixels']
        if m:
            if not n:
                item.update(part)
            elif item['confidence'] is not None and part['confidence'] is not None:
                item['confidence'] = (n*item['confidence']+m*part['confidence'])/(n+m)
            elif item['reason'] != part['reason']:
                item.update(reason='mixed', confidence=None)
            if n and field == 'flat_continuity_sides' and item['reason'] != part['reason']:
                item['reason'] = 'tiered'
            item['pixels'] = n+m
        elif not n and item['reason'] == 'short':
            item.update(part)
