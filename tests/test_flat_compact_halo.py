"""Known-tone checks for small rotated Flat marks, including real detail."""
import numpy as np

from clean_beta import Region
import engine55
import flat_guided
from flat_restore import _Patch
from rim_geometry import Contour


def sample(size, angle, scene):
    box = Region(29.27, 28.98, size, size, angle, override=.598)
    shape = (58, 58)
    edges, _, coverage = engine55.geometry(shape, box.rect())
    d = np.minimum.reduce(edges)
    z, u = edges[0], edges[3] - .5*size
    outline = Contour(shape, np.s_[:, :], box.rect(), None)
    truth = 233. + .028*u
    crossing = (abs(u + 2. - .15*z) < .9) & (z < 4.)
    truth[crossing] = 32.
    if scene == 'step':
        truth -= 32.*np.clip(z+.4, 0., 1.)
    if scene == 'pencil':
        truth -= 37.*np.exp(-.5*((z-.7)/.5)**2)*(u > 0.)
    if scene == 'glint':
        truth += 21.*np.exp(-.5*((z+.37)/.52)**2)*(u > 0.)
    transfer = 1. - box.override*coverage
    raw = truth*transfer
    if scene == 'corner':
        crest = 27.*np.exp(-.5*((z+.02)/.61)**2)*(z == d)
        adjacent = (12.*np.exp(-.5*((d+1.14)/.47)**2)
                    - 32.*np.exp(-.5*((d-.36)/.48)**2))*(edges[3] == d)
        raw += (crest+adjacent)*~crossing
    if scene in ('pencil', 'glint'):
        raw += 32.*np.exp(-.5*((z+.04)/.6)**2)*(z == d)*(u < 0.)*~crossing
    raw = np.clip(np.rint(raw), 0., 255.)
    base = np.minimum(raw/transfer, 255.)
    patch = _Patch(raw, base, coverage, d, box.override, outline, coverage > 0.)
    return patch, truth, crossing, u


def check(size, angle, scene):
    patch, truth, ink, u = sample(size, angle, scene)
    y, x = np.indices(ink.shape)
    patch.owned[(x+2*y) % 23 == 0] = False
    patch.contour.border_fixed = (2*x+y) % 19 == 0
    prior = patch.base.copy()
    locked = (x+3*y) % 17 == 0
    prior[locked] = truth[locked]
    original = prior.copy()
    stats = {}
    out = flat_guided.refine(patch, prior, ink, stats)
    changed = np.rint(out) != np.rint(prior)
    assert np.array_equal(original, prior)
    assert not changed[~patch.owned | ink | locked | patch.contour.border_fixed].any()
    assert stats['flat_guided_pixels'] == changed.sum()
    if scene in ('clean', 'step'):
        assert not changed.any(), (size, angle, scene)
        return
    if scene != 'corner':
        assert not changed[u > 0.].any(), (size, angle, scene)
        return
    assert stats['flat_guided_halo'] > 0, (size, angle, stats)
    before, after = (abs(q-truth)[changed] for q in (prior, out))
    assert after.mean() < .55*before.mean(), (angle, before.mean(), after.mean())
    assert not (after > before+2.).any()


if __name__ == '__main__':
    for size in (11., 13., 19.):
        for angle in (-13.09, 0., 24.5, 45., 87.):
            for scene in ('clean', 'step', 'pencil', 'glint', 'corner'):
                check(size, angle, scene)
    print('Flat compact corner and adjacent detail checks passed')
