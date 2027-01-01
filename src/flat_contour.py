"""Local support for Flat outlines longer than a single estimation patch."""
from dataclasses import dataclass

import numpy as np


def shoulder(x, y, mask, base):
    """Same neighborhood estimator as compact frames, with bounded storage."""
    values = np.pad(np.where(mask, base, np.inf), 8, constant_values=np.inf)
    level = np.zeros(len(x))
    v, u = np.mgrid[-7:8, -7:8]
    for radius in (5., 7.5):
        active = u*u + v*v <= radius*radius
        dy, dx = v[active] + 8, u[active] + 8
        missing = np.flatnonzero(level == 0.)
        for start in range(0, len(missing), 512):
            ids = missing[start:start + 512]
            samples = values[y[ids, None] + dy, x[ids, None] + dx]
            samples.sort(axis=1)
            count = np.isfinite(samples).sum(1)
            center = samples[np.arange(len(ids)), (.60*count).astype(int)]
            center[count == 0] = 0.
            close = abs(samples - center[:, None]) <= 6.
            votes = close.sum(1)
            ok = (votes >= 4) & (votes >= .52*count)
            avg = np.where(close, samples, 0.).sum(1) / np.maximum(1, votes)
            level[ids[ok]] = avg[ok]
    return level


def neighborhood(arc, length):
    """Indices within eight pixels along either direction, including turns."""
    order = np.argsort(arc)
    a = arc[order]
    if length <= 16.:
        idx = np.broadcast_to(order, (len(a), len(a)))
        diff = abs(arc[:, None] - arc[idx])
        return idx, np.minimum(diff, length - diff)
    wrapped = np.concatenate((a-length, a, a+length))
    left = np.searchsorted(wrapped, arc-8.)
    width = np.searchsorted(wrapped, arc+8., side='right') - left
    offsets = np.arange(width.max())
    indices = left[:, None] + offsets
    gap = abs(wrapped[indices] - arc[:, None])
    gap[offsets >= width[:, None]] = np.inf
    return order[indices % len(a)], gap


@dataclass
class Run:
    edge: int
    start: float
    end: float
    center: np.ndarray
    axis: np.ndarray
    peak: float
    amplitude: float
    paired: bool
    samples: np.ndarray


def _support(ids, d, arc, free, amount, ref, residual, consistent):
    # Include non-voters. A cluster of random dark pixels is not a dip
    # unless the entire local band shows the same signed error.
    clean = free[ids] & (abs(amount[ids]) < .28*ref[ids])
    best = None
    for lo, hi in ((.28, 1.28), (.97, 2.05)):
        band = ids[clean & (d[ids] >= lo) & (d[ids] < hi)]
        if len(band) < 6:
            continue
        error = -residual[band]
        level = np.median(error)
        if level <= max(2., 1.45*np.median(abs(error - level))) or np.mean(error > 1.) < .67:
            continue
        votes = band[consistent[band]]
        if len(votes) < 4 or np.ptp(arc[votes]) < 4.:
            continue
        if best is None or level > best[0]:
            best = level, votes
    if best is None:
        return
    level, votes = best
    start, end = arc[votes].min(), arc[votes].max()
    # Check the raw bright flank on an independent set of points.
    front = ids[free[ids] & (d[ids] < .26) & (arc[ids] >= start-1.) & (arc[ids] <= end+1.)]
    bright = front[residual[front] > 2.1]
    paired = (len(bright) >= max(3, .2*len(front)) and
              np.ptp(arc[bright]) >= max(2.5, .42*(end-start)) and
              np.median(residual[front]) > .85)
    # Without a convincing bright flank, deep narrow bands can be actual
    # gray strokes. Opposing strokes alone do not prove a transfer error.
    contrast = np.median(amount[votes] / ref[votes])
    if not paired and level < max(2.65, .012*np.median(ref[votes])):
        return
    # The earlier inverse can already have shifted a narrow stroke.
    # Check its unmodified transmission too, before accepting a lift.
    if contrast > .105 or level > .052*np.median(ref[votes]):
        if not paired or np.median(residual[front]) < max(3., .38*level):
            return
        if np.mean(residual[front] > 2.) < .55:
            return
    return start, end, np.median(d[votes]), level, paired


def _confirmed(runs):
    """A one-sided drop needs a matching facing edge or a real turn.

    Match projected intervals rather than side indices. This also handles a
    long polygon edge split by several extra vertices on its opposite side.
    """
    centers = np.stack([r.center for r in runs])
    axes = np.stack([r.axis for r in runs])
    half = np.array([.5*(r.end-r.start) for r in runs])
    edges = np.array([r.edge for r in runs])
    amplitudes = np.array([r.amplitude for r in runs])
    peaks = np.array([r.peak for r in runs])
    for j, run in enumerate(runs):
        if run.paired:
            yield run
            continue
        delta = centers - run.center
        dot = axes @ run.axis
        cross = delta[:, 1]*run.axis[0] - delta[:, 0]*run.axis[1]
        # The opposite trough must be at a similar depth, directly across
        # the fill. A distant mark on another part of the outline is inert.
        overlap = half[j] + half*abs(dot) - abs(delta @ run.axis)
        facing = (dot < -.86) & (cross > 3.) & (overlap >= 3.)
        turn = (abs(dot) < .86) & (np.linalg.norm(delta, axis=1) <= half[j]+half+4.)
        linked = (edges != run.edge) & (abs(peaks - run.peak) < .83)
        linked &= (amplitudes >= .32*run.amplitude) & (amplitudes <= 3.1*run.amplitude)
        if np.any(linked & (turn | facing)):
            yield run


def local(vertices, side, arc, length, d, free, amount, ref, residual, trough, stats):
    """Return supported samples, their peers and the runs that can own them."""
    idx, gap = neighborhood(arc, length)
    same = side[idx] == side[:, None]
    near = (gap > .55) & (gap <= 4.4) & (abs(d[:, None] - d[idx]) < .98)
    peers = near & trough[idx]
    consistent = trough & (peers.sum(1) >= 2)
    points = np.asarray(vertices, dtype=float)
    vectors = np.roll(points, -1, axis=0) - points
    sizes = np.linalg.norm(vectors, axis=1)
    origin = np.cumsum(sizes) - sizes
    runs = []
    allowed = np.zeros(len(d), bool)
    checked = 0
    order = np.argsort(arc)
    for edge in np.unique(side):
        group = order[side[order] == edge]
        span = arc[group]
        if len(group) < 12 or np.ptp(span) < 4. or sizes[edge] < 1.e-6:
            continue
        axis = vectors[edge] / sizes[edge]
        # Overlap windows and anchor them to the contour rather than the
        # tile extent. The same segment gets the same test in either tile.
        start = max(0, int((span[0]-origin[edge]-10.)//5.))
        stop = min(int(np.ceil(sizes[edge]/5.)), int((span[-1]-origin[edge]+10.)//5.))
        for k in range(start, stop+1):
            mid = origin[edge] + min(sizes[edge], k*5.)
            lo, hi = np.searchsorted(span, [mid-10., mid+10.])
            ids = group[lo:hi]
            checked += 1
            if consistent[ids].sum() < 4:
                continue
            # Use a shorter fit where a crossing or a change of tone cuts
            # through the window. Never borrow another segment's brightness.
            usable = free[ids]
            shortened = (usable.mean() < .75 or np.ptp(ref[ids[usable]]) > 10.)
            if shortened:
                ids = ids[abs(arc[ids] - mid) <= 6.5]
            evidence = _support(ids, d, arc, free, amount, ref, residual, consistent)
            if evidence is None:
                continue
            a, b, peak, value, paired = evidence
            center = points[edge] + axis*(.5*(a+b)-origin[edge])
            target = ids[(arc[ids] >= a-1.6) & (arc[ids] <= b+1.6)]
            runs.append(Run(edge, a, b, center, axis, peak, value, paired, target))
    stats['flat_compact_windows'] = checked
    accepted = list(_confirmed(runs)) if runs else []
    for run in accepted:
        allowed[run.samples] = True
    # Join only continuous, same-depth samples immediately around a corner.
    bridge = (peers & allowed[idx] & ~same).sum(1) >= 2
    allowed = (allowed & ((peers & same).sum(1) >= 1)) | bridge
    return allowed, idx, gap, peers, accepted
