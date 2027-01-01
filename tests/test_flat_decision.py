"""Synthetic oracles for independent Flat estimates and arbitration."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

import engine55
from flat_analysis import Patch, Scene
from flat_decision import Candidates, TRUST
import flat_transfer
from flat_verdict import NAMES
from region_model import Region
import pixel_trace
import repair


def arbitration():
    assert set(TRUST) == set(NAMES[1:]) and len(TRUST) <= 16
    shape = (23, 25)
    y, _ = np.indices(shape)
    raw = np.full(shape, 192.)
    base = raw.copy()
    base[11] = 173.
    owned = np.ones(shape, bool)
    owned[11, 5] = False
    guard = np.zeros(shape, bool)
    guard[11, 8] = True
    p = Patch(raw, base, np.ones(shape), y-11., .58, SimpleNamespace(sides=[]), owned)
    scene = Scene(p, guard, guard, ~guard, owned & ~guard, 1., 1., {})
    strong = base.copy()
    weak = base.copy()
    strong[11, 3:19] = 192.
    weak[11, 3:19] = 178.
    strong[11, 7] = np.nan
    strong[11, 6] = weak[11, 6] = 158.
    decisions = []
    options = [('flat_seam', weak), ('flat_compact', strong)]
    for order in (options, options[::-1]):
        pool = Candidates(scene)
        for name, values in order:
            pool.add(name, values)
        decisions.append(pool.choose())
    a, b = decisions
    for attr in ('image', 'winner', 'offers', 'reason'):
        assert np.array_equal(getattr(a, attr), getattr(b, attr))
    assert a.image[11, 4] == 192. and a.reason[11, 4] == 2
    assert a.image[11, 7] == 178.
    assert tuple(a.reason[11, [5, 6, 8]]) == (5, 4, 3)
    assert np.all(a.image[11, [5, 6, 8]] == 173.)
    assert np.all(base[11] == 173.) and np.all(raw == 192.)


def run(ruled, angle, defect):
    bar = Region(87., 82., 108., 25. if not ruled else 15., angle, override=.56)
    shape = (164, 174)
    sides, _, cov = engine55.geometry(shape, bar.rect())
    d = np.minimum.reduce(sides)
    v = np.minimum(sides[0], sides[2])
    u = sides[3] - bar.w / 2
    truth = np.where(u < 0, 231., 174.) if ruled else 207. + .12*u
    if ruled:
        truth = np.where((u+.08*sides[0]) % 4. < 1.5, 31., truth)
    elif defect:
        truth += 17.*np.exp(-.5*((v+.82)/.48)**2) - 25.*np.exp(-.5*((v-.96)/.43)**2)
    response = 1. - bar.override*cov
    if ruled and defect:
        response += .04*np.exp(-.5*((d+.8)/.51)**2) - .054*np.exp(-.5*((d-1.)/.48)**2)
    im = Image.fromarray(np.rint(truth*response).clip(0, 255).astype('uint8'))
    with patch.object(flat_transfer, 'propose', return_value=None):
        prior, _ = repair.restore(im, [bar], algorithm='flat')
    result, (report,) = repair.restore(im, [bar], algorithm='flat')
    trace = pixel_trace.inspect(im, [bar], 0, algorithm='flat')
    assert np.array_equal(np.asarray(result.convert('RGB'))[trace.region], trace.image)
    assert trace.report == report
    assert report['flat_candidates_pixels'] == report['flat_chosen_pixels'] + report['flat_rejected_pixels']
    assert report['flat_chosen_pixels'] == sum(trace.count(name) for name in NAMES[1:])
    a, b = [np.asarray(z.convert('L'), float) for z in (prior, result)]
    if not defect:
        assert not report.get('flat_nominal_pixels') and not report.get('flat_transfer_pixels')
        assert np.array_equal(a, b)
        return
    step = 'flat_transfer' if ruled else 'flat_nominal'
    assert trace.count(step) == report[step+'_pixels'] > 0
    band = abs(d) < 1.7
    assert abs(b-truth)[band].mean() < abs(a-truth)[band].mean()
    if ruled:
        assert np.array_equal(a[truth < 40.], b[truth < 40.])
    else:
        assert abs(b-truth)[band].mean() < 1.15


if __name__ == '__main__':
    arbitration()
    for kind in (False, True):
        for marked in (False, True):
            run(kind, 0., marked)
            run(kind, -17., marked)
    print('Flat arbitration, transverse calibration, line guards and inspector replay passed')
