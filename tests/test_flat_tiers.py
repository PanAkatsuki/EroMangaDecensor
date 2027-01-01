"""One-sided Flat sampling, guard behavior and trace accounting."""
from dataclasses import replace
import numpy as np
import cv2

from test_flat_bridge import fixture, solve
from PIL import Image
import flat_compact
import pixel_trace
import repair


def isolation():
    for angle in (0., -48.8, 82.):
        _, z, t, cov, d, outline = fixture(15., angle)
        truth = 183. + .14*t + .31*z
        signal = truth.copy()
        for x, error in ((-14., 14.), (13., -16.)):
            signal.flat[np.argmin((z-.38)**2+(t-x)**2)] += error
        inside = (z > 2.28) & (abs(t) < 25.)
        outside = (z < -2.05) & (abs(t) < 25.)
        for locked, tier in ((outside, 'inner'), (inside, 'outer'), (inside & outside, 'dual')):
            result, stats = solve(signal, signal, outline, cov, d, locked=locked)
            assert stats['flat_continuity_'+tier] == stats['flat_continuity_pixels'] == 2, stats
            assert stats['flat_continuity_up'] == stats['flat_continuity_down'] == 1
            assert np.abs(result-truth).max() < np.abs(signal-truth).max()
            assert np.max(abs(result-signal)) <= (16. if tier == 'dual' else 12.)
        result, stats = solve(signal, signal, outline, cov, d, locked=inside | outside)
        assert not stats['flat_continuity_pixels'] and np.array_equal(result, signal)
        # Don't erase a true step, even if one shoulder has very few donors.
        step = np.where(z < 0., 211., 159.)
        for locked in (inside, outside, inside & outside):
            result, _ = solve(step, step, outline, cov, d, locked=locked)
            assert np.array_equal(result, step)


def sample():
    box, z, t, cov, _, _ = fixture(16., -43.)
    field = 193. + .13*t
    noise = np.random.default_rng(1181).normal(0., 19., z.shape)
    field += np.where((z>2.2) & (z<5.9) & (abs(t)<26.), noise, 0.)
    field += np.where((z< -2.2) & (z> -5.9) & (abs(t)<26.), np.roll(noise, 8, axis=0), 0.) * (t>1.)
    error = (abs(z-.62)<.65) & (abs(t)<23.) & ((t+22.)%6.6<2.3)
    raw = field*(1.-box.override*cov) + np.where(error, np.where(t<0., -5., 5.), 0.)
    return box, Image.fromarray(np.rint(raw).clip(0, 255).astype('uint8'))


def integrated():
    region, image = sample()
    result, (report,) = repair.restore(image, [region], algorithm='flat')
    trace = pixel_trace.inspect(image, [region], 0, algorithm='flat')
    assert np.array_equal(trace.image, np.asarray(result.convert('RGB'))[trace.region])
    assert trace.report == report
    counts = [report['flat_continuity_'+s] for s in ('dual', 'outer', 'inner')]
    assert sum(counts) == trace.count('flat_continuity') and counts[1] > 0
    assert sum(counts) == sum(r['pixels'] for r in trace.facts['flat_continuity_sides'])
    assert report['flat_fit_checked'] >= report['flat_fit_relaxed'] >= report['flat_fit_accepted']
    key = 'flat_continuity_sides'
    grouped = {}
    for reason, n in (('inside', 1), ('outside', 4), ('short', 0)):
        flat_compact.merge_sides(grouped, [dict(pixels=n, confidence=.5, reason=reason)], key)
    assert grouped[key][0]['pixels'] == 5 and grouped[key][0]['reason'] == 'tiered'
    for alpha in (.1, .9):
        _, (report,) = repair.restore(image, [replace(region, override=alpha)], algorithm='flat')
        assert not report.get('flat_continuity_pixels')


if __name__ == '__main__':
    cv2.setNumThreads(1)
    isolation()
    integrated()
    print('One-sided sampling in both directions, no-reference veto, tone steps and inspector passed')
