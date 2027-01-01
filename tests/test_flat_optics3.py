"""Flat edge inversion on known tones, offset geometry and crossing pen strokes."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from PIL import Image

import algorithms
from clean_beta import Region
import engine55
import flat_optics
import flat_restore
import repair
from rim_geometry import Contour


def fixture(angle, offset, noise=0.):
    y, x = np.indices((148, 184), dtype=float)
    bar = Region(92.3, 72.8, 111., 36., angle, override=.55)
    sides, _, coverage = engine55.geometry(x.shape, bar.rect())
    distance = np.minimum.reduce(sides)
    ink = abs(x - .23 * y - 78.) < .79
    truth = 155. + .19 * x + .1 * y - 40. * ink
    raw = truth * (1. - bar.override * coverage)
    raw += noise * np.random.default_rng(53).normal(size=x.shape) * coverage
    im = Image.fromarray(np.rint(raw.clip(0, 255)).astype('uint8'))
    r = np.deg2rad(angle)
    marked = replace(bar, x=bar.x - np.sin(r) * offset, y=bar.y + np.cos(r) * offset)
    return im, marked, truth, abs(distance) < 1.75, ink


def known_edge():
    for offset, noise in ((.5, 0.), (-.42, 0.), (.3, 2.)):
        errors = []
        for angle in (0., 16., 37., 68.):
            image, bar, truth, edge, ink = fixture(angle, offset, noise)
            with patch.object(flat_optics, 'analyze', return_value=[]):
                old, _ = repair.restore(image, [bar], algorithm=algorithms.FLAT)
            result, (report,) = repair.restore(image, [bar], algorithm=algorithms.FLAT)
            assert report['opacity_used'] == bar.override
            assert 0 < report['flat_optics_accepted'] <= report['flat_optics_checked']

            a, b = [abs(np.asarray(v.convert('L'), float) - truth) for v in (old, result)]
            # At 68 degrees this stroke intersects the short sides. The
            # translation is tangential there. A correct fit leaves it alone.
            if angle == 68.:
                assert report['flat_resolve_ink'] == 0
                assert np.array_equal(a[edge & ink], b[edge & ink])
            else:
                assert 0 < report['flat_resolve_ink'] <= report['flat_resolve_pixels']
                assert b[edge & ink].mean() < a[edge & ink].mean()
            errors.append([e[mask].mean() for mask in (edge & ink, edge & ~ink) for e in (a, b)])
        old_ink, new_ink, old_bg, new_bg = np.mean(errors, axis=0)
        assert new_ink < old_ink * .6, errors
        assert new_bg < old_bg + .02, errors


def clean_and_clipped():
    image, bar, truth, edge, ink = fixture(16., 0.)
    result, (report,) = repair.restore(image, [bar], algorithm=algorithms.FLAT)
    assert report['flat_resolve_ink'] == 0
    assert abs(np.asarray(result.convert('L'), float) - truth)[edge & ink].mean() < 1.
    image, bar, *_ = fixture(22., .48)
    raw = np.asarray(image, float)
    sides, _, coverage = engine55.geometry(raw.shape, bar.rect())
    distance = np.minimum.reduce(sides)
    contour = Contour(raw.shape, np.s_[:, :], bar.rect(), None)
    base = raw / (1. - bar.override * coverage)
    writable = np.indices(raw.shape)[1] < bar.x
    contour.border_fixed = (np.indices(raw.shape)[0] % 13) == 0
    report = {}
    result = flat_restore.refine(raw, base, coverage, distance, bar.override, report,
                                 writable, contour=contour)
    assert report['flat_resolve_pixels'] > 0
    assert np.isfinite(result).all()
    protected = ~writable | contour.border_fixed | (coverage == 0.)
    assert np.array_equal(result[protected], base[protected])
    assert flat_restore.refine(raw, base, coverage, distance, 0., {}, writable, contour=contour) is base


if __name__ == '__main__':
    known_edge()
    clean_and_clipped()
    print('Flat edge inversion checks passed')
