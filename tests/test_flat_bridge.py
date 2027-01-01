"""Bidirectional Flat continuity checks with known ground truth."""
from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from clean_beta import Region
import engine55
import flat_continuity
from flat_restore import _Patch
import inner_tone
import pixel_trace
import repair
from rim_geometry import Contour


def fixture(height=22., angle=0.):
    box = Region(53., 54., 76., height, angle, override=.52)
    shape = (112, 112)
    edges, _, cov = engine55.geometry(shape, box.rect())
    d = np.minimum.reduce(edges)
    u = edges[3]-box.w/2.
    outline = Contour(shape, np.s_[:, :], box.rect(), None)
    return box, edges[0], u, cov, d, outline


def solve(base, current, outline, cov, d, *, locked=None, allowed=None):
    requested = cov > 0.
    ctx = _Patch(base*(1.-.52*cov), base, cov, d, .52, outline, requested)
    if locked is None:
        locked = np.zeros_like(requested)
    stats = {}
    out = flat_continuity.refine(ctx, current, requested if allowed is None else allowed, locked, stats)
    assert not np.any((out != current) & (~requested | locked))
    assert np.count_nonzero(out != current) == stats['flat_continuity_pixels']
    return out, stats


def isolated():
    for h, angle in ((22., 0.), (6., 0.), (5.9, -36.), (19., 59.)):
        _, z, t, cov, d, outline = fixture(h, angle)
        truth = 182. + .21*t - .45*z
        source = truth.copy()
        for center, delta in ((-17., -14.), (0., +17.), (16., -9.)):
            source.flat[np.argmin((z-.74)**2+(t-center)**2)] += delta
        out, stats = solve(source, source, outline, cov, d)
        assert stats['flat_continuity_up'] == 2 and stats['flat_continuity_down'] == 1, stats
        assert abs(out-truth).max() < 3., (angle, abs(out-truth).max())
        assert np.count_nonzero(source != truth) == 3   # immutable reference
        assert stats['flat_continuity_sides'] == [0]


def controls():
    _, z, t, cov, d, outline = fixture(22., 28.)
    for truth in (np.full_like(t, 182.), 176.+.13*t-.65*z,
                  np.where(z < .1, 209., 137.),
                  198.-103.*(abs(t-.26*z)<1.1)):
        result, stats = solve(truth, truth, outline, cov, d)
        assert np.array_equal(result, truth), stats
    # A long, faint pen stroke can drift between raster rows.
    pen = 180.-16.*np.exp(-.5*((z-.8-.026*t)/.52)**2)
    out, _ = solve(pen, pen, outline, cov, d)
    middle = (abs(t)<18.) & (pen<175.)
    assert abs(out-pen)[middle].max() < 1.


def guard_writes():
    _, z, t, cov, d, outline = fixture()
    source = np.full_like(t, 182.)
    points = [np.unravel_index(np.argmin((z-.7)**2+(t-x)**2), t.shape)
              for x in (-22., -11., 0., 11., 22.)]
    for point in points:
        source[point] -= 12.
    previous = source.copy()
    previous[points[0]] += 3.
    outline.border_fixed = np.zeros_like(t, bool)
    outline.border_fixed[points[1]] = True
    allowed = cov > 0.
    allowed[points[2]] = False
    locked = np.zeros_like(allowed)
    locked[points[3]] = True
    out, stats = solve(source, previous, outline, cov, d, locked=locked, allowed=allowed)
    assert stats['flat_continuity_reviewed'] == 1
    assert all(out[p] == previous[p] for p in points[:4])
    assert out[points[4]] > 179.


def integrated():
    box, z, t, cov, _, _ = fixture()
    points = ((-1, -1), (.8, -1), (1, -.4), (1, 1), (-1, 1))
    poly = tuple(box.point(i, j) for i, j in points)
    for vertices in (None, poly, poly[::-1]):
        region = box
        if vertices:
            region = replace(box, inner_vertices=vertices)
            _, cov, _ = inner_tone.geometry(vertices, np.s_[0:112, 0:112])
        raw = 182.*(1.-box.override*cov)
        for x, offset in ((-16., -6.), (14., 6.)):
            raw.flat[np.argmin((z-.74)**2+(t-x)**2)] += offset
        im = Image.fromarray(np.rint(raw).astype('uint8'))
        with patch.object(flat_continuity, 'refine', lambda ctx, cur, *a: cur):
            previous, _ = repair.restore(im, [region], algorithm='flat')
        result, (report,) = repair.restore(im, [region], algorithm='flat')
        audit = pixel_trace.inspect(im, [region], 0, algorithm='flat')
        name = 'flat_continuity'
        assert audit.report == report and np.array_equal(audit.image, np.asarray(result.convert('RGB'))[audit.region])
        rows = audit.facts[name+'_sides']
        assert len(rows) == (5 if vertices else 4)
        n = audit.count(name)
        assert n == sum(r['pixels'] for r in rows) == report[name+'_pixels'] > 0
        assert report[name+'_up'] and report[name+'_down']
        assert set(audit.layers[name].indices) <= set(audit.layers['rim'].indices)
        assert np.count_nonzero(np.asarray(previous.convert('L')) != np.asarray(result.convert('L'))) == n
        for other in ('flat_profile','flat_seam','flat_gradient','flat_compact','flat_resolve'):
            if audit.count(other):
                assert not np.intersect1d(audit.layers[other].indices, audit.layers[name].indices).size


if __name__ == '__main__':
    cv2.setNumThreads(1)
    isolated()
    controls()
    guard_writes()
    integrated()
    print('Two-sided continuity, surfaces, immutable guards, polygon winding and inspector passed')
