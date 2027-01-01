"""Opposite-edge checks on a strip crossing several tones and dark rules."""
import numpy as np
from clean_beta import Region
import engine55
import flat_guided
from flat_restore import _Patch
from rim_geometry import Contour


def sample(angle, kind):
    box = Region(71., 70., 84., 13., angle, override=.59)
    shape = 143, 144
    edges, _, coverage = engine55.geometry(shape, box.rect())
    d = np.minimum.reduce(edges)
    u = edges[3]
    truth = np.where((u % 10.) < 5., 229., 183.)
    ink = (u % 5.) < 1.
    truth[ink] = 35.
    target = (edges[0] < 2.) | (edges[2] < 2.)
    if kind == 'single':
        target &= edges[0] < 2.
    if kind == 'step':
        truth -= 49.*(edges[0] >= 0.)*(edges[2] >= 0.)
    defect = np.zeros(shape)
    if kind != 'clean':
        defect[target & (abs(d-1.) < .1)] = -31.
    if kind in ('ring', 'single'):
        defect[target & (abs(d+1.) < .1)] = 11.
    transfer = 1. - box.override*coverage
    raw = (truth+defect)*transfer
    contour = Contour(shape, np.s_[:, :], box.rect(), None)
    return _Patch(raw, truth+defect, coverage, d, box.override, contour, coverage > 0.), truth, ink


def run():
    for angle in (5., 50., 88.):
        p, _, ink = sample(angle, 'ring')
        stats = {}
        flat_guided.refine(p, p.base, ink, stats)
        assert not stats['flat_guided_aligned']
    for angle in (0., -90., 90.):
        for kind in ('clean', 'step', 'single', 'pencil', 'ring'):
            p, truth, ink = sample(angle, kind)
            skip = np.indices(ink.shape).sum(0) % 17
            p.owned[skip == 0] = False
            p.contour.border_fixed = skip == 1
            protected = ink | (skip == 2)
            prior = p.base.copy()
            # Previously corrected samples must not get a second lift.
            prior[skip == 3] = truth[skip == 3]
            stats = {}
            out = flat_guided.refine(p, prior, protected, stats)
            changed = out != prior
            if kind == 'ring':
                assert stats['flat_guided_aligned'] > 12, (angle, stats)
                assert set(stats['flat_guided_sides']) == {0, 2}
                assert not changed[protected | (skip <= 3)].any()
                assert (abs(out-truth)[changed] < abs(prior-truth)[changed]).all()
                assert (out[changed] <= truth[changed]).all()
                assert stats['flat_guided_pixels'] == changed.sum()
            else:
                assert stats['flat_guided_aligned'] == 0, (angle, kind)


if __name__ == '__main__':
    run()
    print('Flat opposing edge and line safeguards passed')
