"""Light-paper rim tests using tilted marks with known clean tones."""
import numpy as np
import flat_guided
from flat_restore import _Patch
from test_flat_bridge import fixture


def check(angle, scene):
    box, z, t, cov, d, contour = fixture(13.25, angle)
    transfer = 1. - box.override*cov
    paper = 253. - .025*t
    truth = paper.copy()
    ink = abs(t+.32*z) <= 1.3
    truth[ink] = 21.
    run = (abs(t) < 30.) & ~ink
    trough = 42.*np.exp(-.5*((z-.59)/.63)**2)
    crest = 14.*np.exp(-.5*((z+.85)/.33)**2)
    if scene == 'stroke':
        truth -= trough*run
    if scene == 'step':
        truth -= 45.*np.clip(z+.4, 0., 1.)*run
    raw = truth*transfer
    if scene in ('fringe', 'step', 'isolated'):
        if scene == 'isolated':
            run &= abs(t-12.) < 1.4
        raw += (crest - trough*transfer)*run
    if scene == 'separate':
        raw += crest*(t < -16.) - trough*transfer*(t > 16.)
    raw = np.clip(np.rint(raw), 0., 255.)
    base = np.minimum(raw/transfer, 255.)
    owned = (cov > 0.) & (t >= -23.)
    contour.border_fixed = abs(t-17.) <= 1.
    p = _Patch(raw, base, cov, d, box.override, contour, owned)
    prior = base.copy()
    done = abs(t+12.) < 2.
    prior[done] = truth[done]
    protected = ink | (abs(t-7.) < .7)
    stats = {}
    out = flat_guided.refine(p, prior, protected, stats)
    changed = out != prior
    assert not changed[~owned | contour.border_fixed | protected | done].any()
    assert stats['flat_guided_pixels'] == changed.sum()
    if scene != 'fringe':
        assert not changed.any(), (scene, angle, stats)
        return
    assert stats['flat_guided_paper'] > 12, (angle, stats)
    assert stats['flat_guided_sides'] == [0]
    assert (abs(out-truth)[changed] < abs(prior-truth)[changed]).all()
    usable = run & owned & ~contour.border_fixed & ~protected & (abs(z-.59) < .95)
    before, after = [np.mean(abs(q-truth)[usable]) for q in (prior, out)]
    assert after < .7*before, (angle, before, after)


def neighboring(angle):
    box, z, t, cov, d, contour = fixture(13.25, angle)
    tr = 1. - box.override*cov
    pencil = (t >= 0.) & (z > .3) & (z < 1.1)
    truth = np.where(pencil, 209., 254.)
    crest = 16.*np.exp(-.5*((z+.85)/.33)**2)
    trough = 43.*np.exp(-.5*((z-.59)/.63)**2)
    raw = np.clip(tr*truth+(crest-tr*trough)*(t < 0.)*(t > -32.), 0., 255.)
    base = np.minimum(raw/tr, 255.)
    p = _Patch(raw, base, cov, d, box.override, contour, cov > 0.)
    stats = {}
    out = flat_guided.refine(p, base, np.zeros_like(pencil), stats)
    assert stats['flat_guided_paper'] > 15
    assert np.array_equal(out[pencil], base[pencil]), angle


if __name__ == '__main__':
    for angle in (-88.47, 1.6, 22., 30., -47., 61., 89., -90., -28.5):
        neighboring(angle)
    for angle in (-88.4, 1.6, 31., -47.):
        for scene in ('clean', 'stroke', 'step', 'isolated', 'separate', 'fringe'):
            check(angle, scene)
    print('Flat light-paper rim and ink safeguards passed')
