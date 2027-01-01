"""Repeated bright and dark fringes on a narrow strip crossing ruled fills."""
import numpy as np
from clean_beta import Region
import engine55
import flat_guided
from flat_restore import _Patch
from rim_geometry import Contour


def strip(angle, defect, width=13., opacity=.59):
    shape = 148, 148
    box = Region(74., 74., 110., width, angle, override=opacity)
    edges, _, coverage = engine55.geometry(shape, box.rect())
    depth = np.minimum.reduce(edges)
    # The lines are independent of the frame. Both shoulder samples must
    # come from the same raster row even when the frame is slightly tilted.
    u = np.indices(shape)[0 if abs(angle) > 45. else 1]
    truth = np.where(u % 12 < 6, 220., 172.)
    ink = (u % 3 == 0)
    truth[ink] = 37.
    a, b = edges[0], edges[2]
    area = (np.minimum(a, b) == depth) & ~ink
    if defect == 'one':
        area &= a < b
    if defect == 'step':
        truth -= 44.*(depth >= 0.)*~ink
    base = truth.copy()
    if defect not in ('clean', 'step', 'glare'):
        base[area & (abs(depth-1.) < .46)] *= .85
    if defect in ('paired', 'one'):
        base[area & (abs(depth) < .46)] += 16.
        base[area & (abs(depth+1.) < .46)] += 10.
    if defect == 'glare':
        base[area & (abs(depth) < .46)] += 20.
    raw = base*(1.-opacity*coverage)
    contour = Contour(shape, np.s_[:, :], box.rect(), None)
    return _Patch(raw, base, coverage, depth, opacity, contour, coverage > 0.), truth, ink


def check(angle, defect, width=13., opacity=.59):
    patch, truth, ink = strip(angle, defect, width, opacity)
    gate = np.indices(ink.shape).sum(0) % 37
    patch.owned[gate == 0] = False
    patch.contour.border_fixed = gate == 1
    protected = ink | (gate == 2)
    prior = patch.base.copy()
    prior[gate == 3] = truth[gate == 3]
    stats = {}
    out = flat_guided.refine(patch, prior, protected, stats)
    changes = np.rint(out) != np.rint(prior)
    assert stats['flat_guided_pixels'] == changes.sum()
    assert not changes[protected | ~patch.owned | (gate <= 3)].any()
    if defect == 'paired':
        assert stats['flat_guided_cross'] > 30, (angle, stats)
        assert stats['flat_guided_sides'] == [0, 2]
        error = abs(out-truth)
        before = abs(prior-truth)
        assert np.all(error[changes] < before[changes])
        eligible = patch.owned & ~protected & (gate > 3)
        assert error[eligible].sum() < .62*before[eligible].sum(), (angle, error.sum(), before.sum())
    else:
        assert stats['flat_guided_cross'] == 0, (defect, stats)


def confirmed_strokes():
    patch, truth, ink = strip(0., 'paired')
    x = np.indices(ink.shape)[1]
    guards = (abs(patch.dist-1.) < .1) & (x % 8 == 1) & ~ink
    protected = ink | guards
    hard = ink | (guards & (x < 74))
    prior = patch.base.copy()
    prior[(x >= 85) & (x < 98)] = truth[(x >= 85) & (x < 98)]
    out = flat_guided.refine(patch, prior, protected, {}, crossing=hard)
    assert np.array_equal(prior[hard], out[hard])
    assert np.array_equal(prior[:, 85:98], out[:, 85:98])
    moves = (out != prior) & guards
    assert moves.any() and np.all(abs(out-truth)[moves] < abs(prior-truth)[moves])
    # Turning the same positions into a confirmed line must lock them.
    locked = flat_guided.refine(patch, prior, protected, {}, crossing=protected)
    assert np.array_equal(locked[protected], prior[protected])


if __name__ == '__main__':
    confirmed_strokes()
    for angle in (0., 90., -90., 2., -87., 7.):
        for kind in ('paired', 'clean', 'one', 'pencil', 'glare', 'step'):
            check(angle, kind)
    for w in (9., 17., 25.):
        for alpha in (.42, .68):
            check(0., 'paired', w, alpha)
    print('Narrow scanline correction and crossing ink guards passed')
