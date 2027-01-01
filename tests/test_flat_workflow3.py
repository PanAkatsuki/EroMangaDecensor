"""Synthetic checks for Flat ownership, tile-local evidence and thin crossing ink."""
from unittest.mock import patch

import numpy as np

from clean_beta import Region
import engine55
import flat_detail
import flat_fill
import flat_gradient
import flat_restore
import flat_review
import flat_short
from rim_geometry import Contour


def fixture(angle):
    y, x = np.indices((164, 202))
    box = Region(100.3, 81.7, 125., 35., angle, override=.54)
    sides, _, coverage = engine55.geometry(x.shape, box.rect())
    d = np.minimum.reduce(sides)
    u, v = sides[3] - box.w * .5, sides[0] - box.h * .5
    contour = Contour(x.shape, np.s_[:, :], box.rect(), None)
    return x, y, u, v, d, coverage, contour


def crossing_ink():
    for angle, slope in ((0., .25), (14., .55), (35., 1.5), (45., 2.), (68., .25), (90., 1.)):
        x, y, u, v, d, cov, contour = fixture(angle)
        ink = abs(u + slope * v) < .62 * np.hypot(1., slope)
        truth = 185. + .13 * x - .06 * y - 25. * ink
        echo = (.037 * np.exp(-.5 * ((d + .84) / .46) ** 2)
                - .055 * np.exp(-.5 * ((d - 1.) / .46) ** 2))
        raw = np.rint(truth * (1. - .54 * cov + echo))
        base = raw / (1. - .54 * cov)
        report = {}
        out = flat_restore.refine(raw, base, cov, d, .54, report, cov > 0., contour=contour)
        band = (abs(d) < 1.9) & (cov > 0.) & (abs(u) < 55.)
        assert np.array_equal(out[ink & band], base[ink & band]), angle
        # A recurring halo alone is not a crossing. Do not protect a
        # swath of neighboring pixels along the seam.
        clean = band & ~ink
        guard = flat_detail.crossings(base, d, contour, 0.)
        assert not guard[clean].any(), angle
        assert abs(out - truth)[clean].mean() < 1.
        assert report['flat_strokes_hard'] + report['flat_strokes_soft'] == report['flat_lines_pixels']


def clipped_gradient():
    x, y, u, v, d, cov, contour = fixture(16.)
    truth = 186. + .08 * u + .13 * v
    raw = np.rint(truth * (1. - .555 * cov))
    base = raw / (1. - .54 * cov)
    whole = flat_gradient.refine(raw, base, cov, d, .54, contour, cov > 0., {})
    write = (cov > 0.) & (v > 0.)
    clipped = flat_gradient.refine(raw, base, cov, d, .54, contour, write, {})
    assert np.count_nonzero(whole[write] != base[write]) > 500
    assert np.array_equal(clipped[write], whole[write])
    assert np.array_equal(clipped[~write], base[~write])


def paper_and_borders():
    x, y, _, _, d, cov, contour = fixture(0.)
    # White on the left, separate pale gray stock on the right. A black
    # divider prevents using white from the other connected area.
    base = np.where(x < 96, 255., 251.)
    base[(x < 96) & (d > 0.)] = 252.
    base[(x >= 96) & (x < 100)] = 18.
    contour.valid[:, :54] = False
    contour.border_fixed = (x == 82) & (y > 70)
    raw = base * (1. - .54 * cov)
    write = cov > 0.
    report = {}
    saved = [a.copy() for a in (raw, base, write, contour.valid, contour.border_fixed)]
    result = flat_restore.refine(raw, base, cov, d, .54, report, write, contour=contour)
    changed = result != base
    assert report['flat_paper_pixels'] > 100
    assert not changed[(x >= 96) | ~write | ~contour.valid | contour.border_fixed].any()
    for old, new in zip(saved, (raw, base, write, contour.valid, contour.border_fixed)):
        assert np.array_equal(old, new)


def independent_tiles():
    x, y, _, _, d, cov, contour = fixture(14.)
    base = np.full(x.shape, 190.)
    raw = base * (1. - .54 * cov)
    report = dict(flat_seam_sides=[1, 3], flat_review_sides=[2], flat_seam_pixels=19)
    with patch.object(flat_review, '_bridge', wraps=flat_review._bridge) as bridge:
        out = flat_restore.refine(raw, base, cov, d, .54, report, cov > 0., contour=contour)
        assert not bridge.called
    assert np.array_equal(out, base)
    assert report['flat_seam_sides'] == [1, 3] and report['flat_review_sides'] == [2]
    assert report['flat_seam_pixels'] == 19


def short_review():
    # This edge barely clears the regular review threshold but has too
    # few independent inner anchors for the original normal strip.
    y, x = np.indices((58, 66))
    box = Region(31.3, 29.2, 14.5, 9.9, -72.5, override=.57)
    sides, _, coverage = engine55.geometry(x.shape, box.rect())
    d = np.minimum.reduce(sides)
    contour = Contour(x.shape, np.s_[:, :], box.rect(), None)
    write = coverage > 0.
    short = flat_short.collect(contour, d, np.zeros_like(write), write)
    assert 1 in short
    truth = 201. + .09 * x - .06 * y
    ripple = (.016 * np.exp(-.5 * ((d + .82) / .42) ** 2)
              - .022 * np.exp(-.5 * ((d - .98) / .45) ** 2))
    transmission = 1. - box.override * coverage
    raw = np.rint(truth * (transmission + ripple))
    base = raw / transmission
    report = {}
    out = flat_review.refine(raw, base, base, box.override, contour, write, report, short=short)
    mask = (abs(sides[1] - d) < .01) & (abs(d) < 1.5)
    assert 1 in report['flat_review_sides']
    assert abs(out - truth)[mask].mean() < .4 * abs(base - truth)[mask].mean()


def masked_noise():
    # Filtering near a protected line should be independent of its ink level.
    shape = (41, 51)
    valid = np.ones(shape, bool)
    valid[:, 25] = False
    depth = np.full(shape, 5., 'f')
    base = np.random.default_rng(17).normal(181., 4., shape).astype('f')
    results = []
    for tone in (22., 145.):
        src = base.copy()
        src[~valid] = tone
        smooth, final, white = flat_fill.propose(src, src, depth, valid, valid, 4., 1.)
        assert final is smooth and white is None
        assert np.std(smooth[valid]) < .5 * np.std(src[valid])
        assert np.array_equal(smooth[~valid], src[~valid])
        results.append(smooth[valid])
    assert np.array_equal(*results)


if __name__ == '__main__':
    crossing_ink()
    clipped_gradient()
    paper_and_borders()
    independent_tiles()
    short_review()
    masked_noise()
    print('Flat crossing ink, gradients, paper, tiles, short review and masked noise passed')
