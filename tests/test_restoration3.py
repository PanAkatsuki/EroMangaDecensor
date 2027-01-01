"""Numerical regression controls for the v3 page and halftone paths."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

import algorithms
import engine55
import halftone_steps
import pixel_trace
import repair
import surfaces
import texture_commit
from phase_screen import _shift
from restoration import lattice, sampling
from restoration.perimeter import arbitrate
from restoration.strategy import ScreenState
from test_adaptive_border import fixture as rim
from test_adaptive_screen import fixture


def shared():
    assert engine55.local_patch is repair.local_patch is sampling.local_patch
    assert surfaces.check_flow('eromangadecensor-v2.0') == surfaces.CURRENT_FLOW
    a = np.ones((2, 3))
    for shift in ((0, 3), (4, 0), (-4, 0), (0, -3)):
        assert not _shift(a, *shift).any()
    grid = object()
    key = SimpleNamespace(grid=None, verified_grid=grid)
    state = ScreenState(sections=(True, False))
    assert not state.whole and state.grid_for_edge(key) is None
    state.sections = ()
    assert state.source(key) == 'verified' and state.grid_for_edge(key) is grid
    state.fits = (grid, object())
    assert not state.whole and state.source(key) == 'mixed'


def abstain():
    _, _, _, contour, _, truth, _, grid, _, _ = rim(13., 3.44)
    side = contour.sides[0]
    selected = (side.d > .4) & (side.d < 1.7) & (side.t > 19) & (side.t < 48)
    pos = side.y[selected], side.x[selected]
    a, b = truth.copy(), truth.copy()
    a[pos] -= 13.
    b[pos] += 17.
    counts = {}
    keep = arbitrate(contour, grid, truth, a, b, [], counts)
    assert counts['rim_preserved'] == len(pos[0]) > 0, counts
    assert np.array_equal(keep, truth)


def order():
    ref = np.full((1, 4), 120.)
    pos = np.nonzero(ref)
    before = ref.copy()
    before[0, 3] += 2.
    a = (pos, ref[pos], np.ones(4), np.array([6., 2., 0., 5.]))
    b = (pos, ref[pos], np.ones(4), np.array([-4., 4., 3., 1.]))
    for proposals in ((a, b), (b, a)):
        frame = SimpleNamespace(report={}, interior_updates=[], gap_updates=proposals)
        out = texture_commit.commit(frame, ref, before)
        assert out.tolist() == [[120.,122.,123.,122.]]
        assert frame.report['phase_conflict_pixels'] == 1
        assert frame.report['phase_protected_pixels'] == 2


def screen():
    errors = []
    for period in (2.46, 2.95, 3.44, 4.):
        for noise in (0., 2.5):
            im, box, truth, dist, ink = fixture(period, 1, .70, noise=noise, stroke=True, angle=19)
            opts = dict(algorithm=algorithms.GRID)
            with patch.object(lattice, 'predict', side_effect=lambda *a: a[-2]):
                old = np.asarray(repair.restore(im, [box], **opts)[0].convert('L'))
            output, (report,) = repair.restore(im, [box], **opts)
            new = np.asarray(output.convert('L'))
            assert report['grid_source'] == 'box'
            assert np.array_equal(new[ink], old[ink])
            assert np.array_equal(new[dist < 4.], old[dist < 4.])
            core = dist > 5.
            mae = [np.mean(abs(a[core]-truth[core])) for a in (old, new)]
            if noise:
                errors.append(mae)
                assert report['phase_predict_pixels'] > 0
                trace = pixel_trace.inspect(im,[box],0,**opts)
                assert np.array_equal(trace.image, np.asarray(output)[trace.region])
                assert trace.report['phase_predict_pixels'] == report['phase_predict_pixels']
                assert all(halftone_steps.details(trace,'phase'))
            else:
                assert mae[1] <= mae[0] + .005
            off = replace(box, override=0.)
            assert np.array_equal(im, repair.restore(im, [off], **opts)[0])
    means = np.mean(errors, axis=0)
    assert means[1] < means[0], means
    print('Held-out lattice interior MAE', means.round(4))


if __name__ == '__main__':
    cv2.setNumThreads(1)
    shared()
    abstain()
    order()
    screen()
    print('Shared sampling, edge arbitration, conflict ownership and replay OK')
