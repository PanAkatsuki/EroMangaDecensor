"""Exterior-guided edge correction on numeric fixtures with known ground truth."""
import cv2
import numpy as np
from PIL import Image

from test_flat_bridge import fixture
import flat_guided
from flat_restore import _Patch
import pixel_trace
import repair


def sample(angle, scene):
    box, z, t, cov, d, contour = fixture(19., angle)
    truth = 201. + .12*t
    # Reliable outer paper; only the inner sample strip contains grain.
    inner = (z > 2.52) & (z < 6.)
    truth += np.random.default_rng(23).normal(0., 13., t.shape)*inner
    pen = abs(t-3.-.28*z) <= 1.
    truth[pen] = 26.
    if scene == 'step':
        truth -= 32.*np.clip(z+.32, 0., 1.)
    elif scene == 'pencil':
        truth -= 21.*np.exp(-.5*((z-.81)/.51)**2)
    if scene == 'unstable':
        truth += 23.*np.sin(t*1.6)*(z < -2.)
    ripple = (.044*np.exp(-.5*((z+.86)/.42)**2)
              -.055*np.exp(-.5*((z-1.1)/.47)**2))
    transfer = 1.-box.override*cov
    if scene in ('ring', 'step', 'unstable'):
        transfer = transfer + ripple*(abs(t)<28.)
    raw = np.round(np.clip(truth*transfer, 0., 255.))
    base = np.minimum(255., raw/(1.-box.override*cov))
    patch = _Patch(raw, base, cov, d, box.override, contour, cov > 0.)
    return patch, box, truth, pen, z, t


def guarded():
    for angle in (0., 19., -52., 71.):
        for scene in ('clean', 'pencil', 'step', 'unstable', 'ring'):
            p, _, truth, pen, z, t = sample(angle, scene)
            p.contour.border_fixed = abs(t-15.) < 1.5
            p.owned[t < -19.] = False
            prior = p.base.copy()
            # Earlier partial edits must not prevent a residual check.
            active = (abs(z)<1.9) & (abs(t)<22.) & ~pen
            prior[active] += .2*(truth-prior)[active]
            untouched = prior.copy()
            stats = {}
            out = flat_guided.refine(p, prior, pen, stats)
            assert np.array_equal(prior, untouched)
            changed = out != prior
            assert not changed[pen | ~p.owned | p.contour.border_fixed].any()
            assert stats['flat_guided_pixels'] == changed.sum()
            if scene != 'ring':
                assert not changed.any(), (scene, angle, stats)
                continue
            assert stats['flat_guided_sides'] == [0]
            assert 0 < stats['flat_guided_accepted'] <= stats['flat_guided_checked']
            assert min(stats['flat_guided_up'], stats['flat_guided_down']) >= 5
            region = active & p.owned & ~p.contour.border_fixed
            a, b = [np.mean(abs(z-truth)[region]) for z in (prior, out)]
            assert b < .60*a, (angle, a, b)


def integrated():
    p, box, _, _, _, _ = sample(-52., 'ring')
    im = Image.fromarray(p.raw.astype('uint8'))
    result, (report,) = repair.restore(im, [box], algorithm='flat')
    trace = pixel_trace.inspect(im, (box,), 0, algorithm='flat')
    assert np.array_equal(trace.image, np.asarray(result.convert('RGB'))[trace.region])
    assert trace.report == report
    assert trace.history.index('flat_guided') > trace.history.index('flat_continuity')
    assert trace.count('flat_guided') == report['flat_guided_pixels'] > 0
    assert sum(row['pixels'] for row in trace.facts['flat_guided_sides']) == trace.count('flat_guided')
    assert report['flat_guided_up'] + report['flat_guided_down'] == trace.count('flat_guided')


if __name__ == '__main__':
    cv2.setNumThreads(1)
    guarded()
    integrated()
    print('Flat guided ripple, stroke and fill guards, prior edits and diagnostics passed')
