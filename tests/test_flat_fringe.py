"""Numerical regression for paired fringes on small, rotated Flat patches."""
import numpy as np

from clean_beta import Region
import engine55
import flat_guided
from flat_restore import _Patch
from rim_geometry import Contour


def sample(angle, kind='paired'):
    box = Region(37.5, 34.8, 25., 17., angle, override=.57)
    shape = (72, 74)
    sides, _, coverage = engine55.geometry(shape, box.rect())
    d = np.minimum.reduce(sides)
    outline = Contour(shape, np.s_[:, :], box.rect(), None)
    truth = np.full(shape, 224.)
    if kind == 'step':
        truth[d > 0.] = 180.
    if kind == 'texture':
        truth += 23.*np.sin(1.8*np.indices(shape)[0])*(d < -2.)
    transfer = 1.-box.override*coverage
    raw = truth * transfer
    # A single narrow dark stroke has no bright counterpart on the paper.
    if kind not in ('plain', 'pencil'):
        raw += 14.*np.exp(-.5*((d+1.)/.40)**2)
    if kind != 'plain':
        raw -= 21.*np.exp(-.5*((d-.88)/.41)**2)
    raw = np.clip(raw.round(), 0., 255.)
    base = np.minimum(255., raw/transfer)
    return _Patch(raw, base, coverage, d, box.override, outline, coverage > 0.), truth


def paired_fringes():
    for angle in (12., 40., 68.):
        p, truth = sample(angle)
        original = p.base.copy()
        stats = {}
        out = flat_guided.refine(p, p.base, np.zeros_like(p.owned), stats)
        assert np.array_equal(p.base, original)
        strong = p.owned & (truth - original > 40.)
        assert strong.sum() >= 10
        assert abs(out-truth)[strong].mean() < .30*abs(original-truth)[strong].mean()
        # Corners intentionally omitted from the regular edge strips.
        tips = p.owned & (p.dist > .2) & (p.dist <= 1.25)
        for side in p.contour.sides:
            tips[side.y, side.x] = False
        assert (out[tips] - original[tips] > 8.).sum() >= 2
        changed = out != original
        assert not changed[~p.owned].any()
        assert np.all(abs(out-truth)[changed] < abs(original-truth)[changed])
        assert stats['flat_guided_pixels'] == changed.sum()
        assert stats['flat_guided_up'] == (out > original).sum()
        assert stats['flat_guided_down'] == (out < original).sum()

        # Exclude different known targets from the next pass, including tips.
        protected = np.zeros_like(p.owned)
        p.contour.border_fixed = np.zeros_like(p.owned)
        for region in (tips, ~tips):
            ids = np.flatnonzero(region & changed)
            assert len(ids) >= 3
            protected.flat[ids[0]] = True
            p.contour.border_fixed.flat[ids[1]] = True
            p.owned.flat[ids[2]] = False
        prior = original.copy()
        prior[strong] = truth[strong]
        replay = flat_guided.refine(p, prior, protected, stats)
        locked = protected | p.contour.border_fixed | ~p.owned | strong
        assert np.array_equal(replay[locked], prior[locked])
        assert stats['flat_guided_pixels'] == np.count_nonzero(replay != prior) > 0


def guards():
    for kind in ('plain', 'step', 'texture', 'pencil'):
        for angle in (12., 40., 68.):
            p, _ = sample(angle, kind)
            result = flat_guided.refine(p, p.base, np.zeros_like(p.owned), {})
            assert np.array_equal(result, p.base), (angle, kind)


if __name__ == '__main__':
    paired_fringes()
    guards()
    print('Compact Flat fringes, corner recovery and safeguards passed')
