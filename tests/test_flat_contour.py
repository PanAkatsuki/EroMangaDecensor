"""Local contour corrections must not depend on the rest of a long strip."""
from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from clean_beta import Region
import engine55
import flat_compact
import inner_tone
import pixel_trace
import repair


def example(width, height, angle, kind='partial'):
    box = Region(106.4, 83.7, width, height, angle, override=.578)
    sides, _, cov = engine55.geometry((169, 218), box.rect())
    d = np.minimum.reduce(sides)
    u = sides[3] - width/2
    affected = np.clip((14.-abs(u))/3., 0., 1.)
    truth = np.full_like(d, 245.)
    transfer = 1. - box.override*cov
    if kind == 'partial':
        transfer -= .036*affected*np.exp(-.5*((d-.78)/.49)**2)
    elif kind == 'parallel':
        truth -= 24.*affected*np.exp(-.5*((sides[0]-.78)/.49)**2)
    elif kind == 'stroke':
        truth -= 33.*((d > .55) & (d < 1.55))
    elif kind == 'noise':
        truth[:] = 215.
    raw = truth*transfer
    if kind == 'noise':
        raw += np.random.default_rng(int(width+height+angle)).normal(0., 2.5, d.shape)
    return box, Image.fromarray(np.rint(raw.clip(0, 255)).astype('uint8')), d, u, truth


def compare(image, box):
    with patch.object(flat_compact, 'eligible', return_value=False):
        before = repair.restore(image, [box], algorithm='flat')[0]
    after, (report,) = repair.restore(image, [box], algorithm='flat')
    a, b = (np.asarray(pic.convert('L'), float) for pic in (before, after))
    return a, b, report


def local_only():
    for width, height in ((44., 16.), (100., 4.), (100., 5.), (154., 16.)):
        for angle in (0., 21., 45., 69.):
            box, image, d, u, truth = example(width, height, angle)
            a, b, r = compare(image, box)
            center = (abs(d-.78) < .45) & (abs(u) < 9.)
            assert 0 < r['flat_compact_hits'] < r['flat_compact_windows']
            assert abs(b-truth)[center].mean() < .4*abs(a-truth)[center].mean()
            assert np.array_equal(a[abs(u) > 17.], b[abs(u) > 17.])
            assert np.array_equal(a[d > 2.36], b[d > 2.36])


def negatives():
    for kind in ('noise', 'parallel', 'stroke'):
        for angle in (0., 21., 45., 69.):
            for h in (5., 16.):
                box, image, *_ = example(100., h, angle, kind)
                a, b, r = compare(image, box)
                assert r['flat_compact_pixels'] == 0, (kind, h, angle, r['flat_compact_pixels'])
                assert np.array_equal(a, b)


def polygon():
    # A long polygon spans two rendering tiles. Leave one turn in the
    # contour and place a short dark interval across their shared border.
    shape = (125, 605)
    box = Region(300.5, 62.5, 525., 28., 0., override=.57)
    pts = tuple(box.point(i, j) for i, j in
                ((-1,-1),(-.52,-1),(-.48,-.65),(-.42,-1),(1,-1),(1,1),(-1,1)))
    box = replace(box, inner_vertices=pts)
    d, cov, _ = inner_tone.geometry(pts, np.s_[0:shape[0], 0:shape[1]])
    _, x = np.indices(shape)
    local = np.clip((36.-abs(x-410.))/4., 0., 1.)
    raw = 232.*(1.-box.override*cov-.036*local*np.exp(-.5*((d-.77)/.51)**2))
    im = Image.fromarray(np.rint(raw).astype('uint8'))
    a, b, r = compare(im, box)
    assert 0 < r['flat_compact_accepted'] <= r['flat_compact_checked'] == len(pts)
    assert np.array_equal(a[local == 0.], b[local == 0.])
    for part in (x < 410., x >= 410.):
        band = part & (abs(x-410.) < 20.) & (abs(d-.8) < .5)
        assert abs(b[band]-232.).mean() < .55*abs(a[band]-232.).mean()
    t = pixel_trace.inspect(im, [box], 0, algorithm='flat')
    assert np.array_equal(t.image[:, :, 0], b[t.region])
    assert t.count('flat_compact') == r['flat_compact_pixels']



def concave_turn():
    # Check that even the edges inside a notch get independent corrections.
    shape = (125, 210)
    box = Region(105., 62.5, 120., 48., 0., override=.57)
    pts = tuple(box.point(i, j) for i, j in
                ((-1, -1), (-.52, -1), (-.2, -.3), (.12, -1), (1, -1), (1, 1), (-1, 1)))
    d, cov, _ = inner_tone.geometry(pts, np.s_[0:shape[0], 0:shape[1]])
    raw = 232.*(1.-box.override*cov-.036*np.exp(-.5*((d-.77)/.51)**2))
    im = Image.fromarray(np.rint(raw).astype('uint8'))
    y, x = np.indices(shape)
    notch = (abs(d-.8) < .6) & (y < 58) & (y > 41) & (abs(x-93) < 20)
    first = None
    for poly in (pts, pts[::-1], pts[3:] + pts[:3]):
        a, b, r = compare(im, replace(box, inner_vertices=poly))
        assert r['flat_compact_accepted'] == r['flat_compact_checked'] == len(poly)
        assert abs(b[notch]-232.).mean() < .4*abs(a[notch]-232.).mean()
        if first is None:
            first = b
        else:
            assert np.array_equal(first, b)


if __name__ == '__main__':
    cv2.setNumThreads(1)
    local_only()
    negatives()
    polygon()
    concave_turn()
    print('Long rims, narrow cores, negative controls and polygon replay passed')
