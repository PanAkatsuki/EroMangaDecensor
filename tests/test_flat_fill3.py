"""Numerical regressions for weak gradients, local grain and adjacent stocks."""
from unittest.mock import patch

import numpy as np

from clean_beta import Region
import engine55
import flat_fill
import flat_gradient
import flat_restore
from rim_geometry import Contour


def fixture(angle=0., height=66.):
    y, x = np.indices((175, 240))
    box = Region(120.3, 86.9, 178., height, angle, override=.54)
    sides, _, cov = engine55.geometry(x.shape, box.rect())
    d = np.minimum.reduce(sides)
    u, v = sides[3] - box.w * .5, sides[0] - box.h * .5
    contour = Contour(x.shape, np.s_[:, :], box.rect(), None)
    return x, y, u, v, d, cov, contour


def local_grain():
    _, _, u, v, d, cov, _ = fixture()
    truth = 183. + .1 * u - .12 * v
    for grain in (0., 2.7):
        # The left field is either clean or already matches its exterior.
        # Only a minority of the interior has amplified noise.
        sigma = np.where(u > 24., np.where(d > 0., 5., 0.), grain)
        src = truth + sigma * np.random.default_rng(401).normal(size=d.shape)
        raw = src * (1. - .54 * cov)
        report = {}
        out = flat_restore.refine(raw, src, cov, d, .54, report, cov > 0.)
        assert report['flat_noise_local_pixels'] > 1500
        assert np.array_equal(out[cov == 0.], src[cov == 0.])
        left = (d > 6.) & (u < -10.)
        right = (d > 6.) & (u > 40.)
        kept = np.std((out - truth)[left])
        initial, final = [np.std((a - truth)[right]) for a in (src, out)]
        if not grain:
            assert report['flat_noise'] == 0. and np.array_equal(out[left], src[left])
        else:
            assert .92 * grain < kept < 1.05 * grain
        assert final < .35 * initial
        print('Local grain', np.round([grain, kept, initial, final], 3))


def clean_tone_steps():
    x, y, _, _, d, cov, _ = fixture()
    for slope in (.34, 1., -1.6):
        src = np.where(x + slope * (y - 87.) < 120., 220., 148.)
        report = {}
        out = flat_restore.refine(src * (1. - .54 * cov), src, cov, d, .54, report, cov > 0.)
        assert report['flat_smooth_pixels'] == 0
        assert np.array_equal(out, src)


def fine_marks():
    x, y, u, v, d, cov, _ = fixture()
    truth = 183. + .1 * u - .12 * v
    valid = np.ones(d.shape, bool)
    for contrast in (-8., 8.):
        for slope in (0, 1):
            line = x - 120 == slope * (y - 87)
            src = truth + np.where(line, contrast, np.random.default_rng(403).normal(0., 2., d.shape))
            smooth, _, _ = flat_fill.propose(src, src, d, valid, cov > 0., 2., 1.)
            stroke = (d > 10.) & line
            clear = (d > 10.) & ~line
            assert np.array_equal(smooth[stroke], src[stroke])
            assert np.std((smooth - truth)[clear]) < 1.1


def neighboring_stocks():
    x, _, u, _, d, cov, _ = fixture()
    for gray in (251., 252., 253., 254.):
        # No ink separator. Both sides belong to one bright component.
        src = np.where(u < 0., np.where(d > 0., 252., 255.), gray)
        # One isolated speck cannot leave a streak through the white field.
        speck = (x == 87) & (d < -2.) & (d > -3.)
        src[speck] = 245.
        report = {}
        out = flat_restore.refine(src * (1. - .54 * cov), src, cov, d, .54, report, cov > 0.)
        assert np.array_equal(src[u >= 0.], out[u >= 0.])
        assert np.array_equal(src[cov == 0.], out[cov == 0.])
        assert np.min(out[(x == 87) & (d > 6.)]) >= 254.
        assert report['flat_paper_pixels'] > 4000
        if gray >= 252.:
            assert report['flat_paper_guard_pixels'] > 4000


def weak_gradient():
    for angle in (0., 17., 32., 45.):
        _, _, u, v, d, cov, contour = fixture(angle, 41.)
        base = 183. + .16 * u - .17 * v - .009 * v * v
        for kind in ('dark', 'bright', 'step', 'shadow'):
            truth = base.copy()
            error = {'dark': .005, 'bright': -.005}.get(kind, 0.)
            if kind == 'step':
                truth -= 1.95 * (d > 0.)
            if kind == 'shadow':
                truth -= 1.95 * np.clip(.5 + d / 8., 0., 1.)
            raw = np.rint(truth * (1. - (.54 + error) * cov))
            inverse = raw / (1. - .54 * cov)
            args = (raw, inverse, cov, d, .54, contour, cov > 0.)
            report = {}
            out = flat_gradient.refine(*args, report)
            if not error:
                assert np.array_equal(inverse, out)
                continue
            with patch.object(flat_gradient, '_wide_check', return_value=False):
                narrow = flat_gradient.refine(*args, {})
            interior = (d > 4.) & (abs(u) < 78.)
            before, after = [abs(a - truth)[interior].mean() for a in (narrow, out)]
            if angle == 0. and kind == 'bright':
                # This sampling phase does not distinguish both edge models.
                # Keep the existing narrow solution without a second shift.
                assert report['flat_gradient_wide_samples'] == 0
                assert np.array_equal(out, narrow) and after < 1.
            else:
                assert report['flat_gradient_wide_samples'] > 0
                assert after < .8 * before, (kind, angle, before, after)
            assert report['flat_gradient_pixels'] == np.count_nonzero(out != inverse)
            # A half-selection changes only where the full run would change.
            write = (cov > 0.) & (v > 0.)
            part = flat_gradient.refine(*args[:-1], write, {})
            assert np.array_equal(part[write], out[write])
            assert np.array_equal(part[~write], inverse[~write])
            print('Weak bias', angle, kind, np.round([before, after], 3))


if __name__ == '__main__':
    clean_tone_steps()
    local_grain()
    fine_marks()
    neighboring_stocks()
    weak_gradient()
    print('Weak gradients, local grain, fine marks and neighboring stocks passed')
