"""Single-edge regression tests for Flat geometry, inspection, and guards."""
from dataclasses import replace
from unittest.mock import patch

import flat_continuity

import cv2
import numpy as np
from PIL import Image

import benchmark_single
from clean_beta import Region
import engine55
import flat_compact
import inner_tone
import pixel_trace
import repair


def single(width=80., height=30., angle=34.5, both=False):
    box = Region(79.21, 80.68, width, height, angle, override=.565)
    edges, _, cov = engine55.geometry((160, 160), box.rect())
    d = np.minimum.reduce(edges)
    u = edges[3] - .5*width
    mask = (abs(u) < .5*width-1.) & ((edges[0] < 4.) | ((edges[2] < 4.) & both))
    raw = 180.*(1.-box.override*cov-.029*mask*np.exp(-.5*((d-.77)/.48)**2))
    band = (abs(edges[0]-.77) < .5) & (abs(u) < .5*width-3.)
    return box, Image.fromarray(np.rint(raw).astype('uint8')), band


# Isolate this stage from the final pass, which can also repair the disabled baseline.
@patch.object(flat_continuity, "refine", lambda patch, current, *args: current)
def independence():
    for size in ((80., 30.), (18., 15.), (10., 10.), (100., 5.)):
        box, im, top = single(*size)
        with patch.object(flat_compact, 'refine', flat_compact._corroborated):
            old, _ = repair.restore(im, [box], algorithm='flat')
        new, (r,) = repair.restore(im, [box], algorithm='flat')
        e0, e1 = [abs(np.asarray(x.convert('L'), float)[top]-180.).mean() for x in (old, new)]
        assert e1 < e0, (size, e0, e1)
        assert r['flat_compact_accepted_sides'] == [0]
        t = pixel_trace.inspect(im, [box], 0, algorithm='flat')
        rows = t.facts['flat_contour_sides']
        assert len(rows) == 4 and rows[0]['reason'] == 'independent'
        assert 0. < rows[0]['confidence'] <= 1.
        assert rows[0]['pixels'] == t.count('flat_compact') == r['flat_compact_pixels']
        assert np.allclose(rows[0]['a'], box.point(-1, -1))
        assert np.allclose(rows[0]['b'], box.point(1, -1))
        assert np.array_equal(t.image, np.asarray(new.convert('RGB'))[t.region])
        assert t.report == r and 'flat_contour_sides' not in r
        if size == (80., 30.):
            assert e1 < .35*e0
            other, two, _ = single(both=True)
            result, _ = repair.restore(two, [other], algorithm='flat')
            e2 = abs(np.asarray(result.convert('L'), float)[top]-180.).mean()
            assert abs(e2-e1) < .5
            print('Top MAE', e0, e1, e2)


# Isolate this stage from the final pass, which can also repair the disabled baseline.
@patch.object(flat_continuity, "refine", lambda patch, current, *args: current)
def tones():
    for shape in ('rect', 'thin', 'poly'):
        data = benchmark_single.make(shape, 26.4, .635, False)
        for kind in ('flat', 'dark', 'gradient', 'cross-ink'):
            prev = flat_compact._corroborated
            with patch.object(flat_compact, 'refine', prev):
                before = benchmark_single.run(data, kind, .635, True)
            after = benchmark_single.run(data, kind, .635, True)
            assert after[0] < before[0] and after[5] > 0, (shape, kind, before, after)
            if kind == 'cross-ink':
                assert after[2] <= before[2]+.05
        for kind in benchmark_single.SCENES:
            control = benchmark_single.run(data, kind, .635, False)
            assert control[5] == 0, (shape, kind, control)


def tiled():
    shape = (125, 605)
    box = Region(300.5, 62.5, 525., 28., 0., override=.57)
    pts = tuple(box.point(i, j) for i, j in
                ((-1, -1), (-.52, -1), (-.48, -.65), (-.42, -1), (1, -1), (1, 1), (-1, 1)))
    d, cov, _ = inner_tone.geometry(pts, np.s_[0:shape[0], 0:shape[1]])
    y, x = np.indices(shape)
    mask = (abs(x-410.) < 33.) & (y < 59)
    raw = 205.*(1.-box.override*cov-.03*mask*np.exp(-.5*((d-.8)/.5)**2))
    im = Image.fromarray(np.rint(raw).astype('uint8'))
    for poly in (pts, pts[::-1]):
        reg = replace(box, inner_vertices=poly)
        t = pixel_trace.inspect(im, [reg], 0, algorithm='flat')
        rows = t.facts['flat_contour_sides']
        assert len(rows) == 7 and sum(r['pixels'] for r in rows) == t.count('flat_compact') > 0
        used = [r for r in rows if r['pixels']]
        assert len(used) == 1 and np.allclose(used[0]['a'], pts[3]) and np.allclose(used[0]['b'], pts[4])
        pre, post = t.pair('flat_compact')
        for part in (x < 410, x >= 410):
            assert np.any((pre != post)[(mask & part)[t.region]])


if __name__ == '__main__':
    cv2.setNumThreads(1)
    independence()
    tones()
    tiled()
    print('Independent sides, protected tones, tiled inspection and coordinates passed')
