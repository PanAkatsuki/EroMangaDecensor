"""Independent compact-rim checks on known synthetic paper, ink and noise."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from PIL import Image

from clean_beta import Region
import engine55
import flat_compact
import pixel_trace
import repair


def sample(width, height, angle, kind, tone=255., seed=0):
    box = Region(48.61, 50.15, width, height, angle, override=.58)
    sides, _, coverage = engine55.geometry((100, 99), box.rect())
    depth = np.minimum.reduce(sides)
    u, v = sides[3] - width/2., sides[0] - height/2.
    truth = np.full_like(depth, tone)
    if kind in ('ink', 'cross'):
        truth -= (tone-27.)*np.clip(1.3-abs(u+.44*v-1.55), 0., 1.)
        truth -= 38.*np.clip(1.1-abs(u+.44*v+2.55), 0., 1.)
    elif kind == 'parallel':
        truth -= 32.*np.exp(-.5*((sides[0]-.7)/.51)**2)
    elif kind == 'diagonal':
        line = u+(.45+.25*(seed % 4))*v-.41*width*(seed//4)
        truth -= (38. if seed % 2 == 0 else 25.)*np.exp(-.5*(line/.77)**2)
    transfer = 1.-box.override*coverage
    if kind in ('cross', 'rim'):
        transfer -= .027*np.exp(-.5*((depth-.7)/.51)**2)
    raw = truth*transfer
    if kind == 'noise':
        raw += np.random.default_rng(seed).normal(0., 1.6, raw.shape)*coverage
    image = Image.fromarray(np.rint(raw.clip(0, 255)).astype('uint8'))
    return box, image, depth, truth, coverage


def known_rim():
    errors = []
    for w, h in ((18., 15.), (12., 10.)):
        for angle in (0., 31., 69.2):
            for tone in (182., 255.):
                for kind in ('rim', 'cross'):
                    box, image, d, truth, coverage = sample(w, h, angle, kind, tone)
                    with patch.object(flat_compact, 'eligible', return_value=False):
                        old, _ = repair.restore(image, [box], algorithm='flat')
                    out, (report,) = repair.restore(image, [box], algorithm='flat')
                    old, out = [np.asarray(x.convert('L'), float) for x in (old, out)]
                    band = (abs(d) < 1.7) & (truth == tone)
                    errors.append([abs(x - truth)[band].mean() for x in (old, out)])
                    change = old != out
                    assert not change[(coverage == 0.) | (d > 2.36) | (truth < 70.)].any()
                    if kind == 'rim':
                        assert report['flat_compact_checked'] == 4
                        assert report['flat_compact_accepted'] >= 3
                        assert report['flat_compact_pixels'] > 0
    before, after = np.mean(errors, axis=0)
    assert after < .55*before, (before, after)
    print('Synthetic compact rim MAE', round(before, 3), round(after, 3))


def negative_controls():
    for angle in (0., 29., 69.):
        for kind in ('clean', 'parallel', 'ink', 'diagonal', 'noise'):
            for seed in (range(12) if kind in ('diagonal', 'noise') else (0,)):
                box, image, *_ = sample(12., 10., angle, kind, 238. if kind == 'noise' else 255., seed)
                _, (report,) = repair.restore(image, [box], algorithm='flat')
                assert report['flat_compact_pixels'] == 0, (kind, angle, seed)
    for box in (replace(box, w=95.), replace(box, override=0.)):
        _, (report,) = repair.restore(image, [box], algorithm='flat')
        assert not report.get('flat_compact_pixels')


def replay():
    box, image, _, _, _ = sample(18., 15., 69.2, 'rim')
    points = [box.point(i, j) for i, j in ((-1,-1), (1,-1), (1,1), (-1,1))]
    for b in (box, replace(box, inner_vertices=tuple(points[:1]+[box.point(0., -.97)]+points[1:]))):
        trace = pixel_trace.inspect(image, [b], 0, algorithm='flat')
        out, (r,) = repair.restore(image, [b], algorithm='flat')
        assert np.array_equal(trace.image, np.asarray(out.convert('RGB'))[trace.region])
        assert trace.count('flat_compact') == r['flat_compact_pixels'] > 0
        assert trace.order['flat_compact'] > trace.order['flat_review']
        before, after = trace.pair('flat_compact')
        assert np.any(before != after)


if __name__ == '__main__':
    known_rim()
    negative_controls()
    replay()
    print('Compact outlines, protected strokes and replay passed')
