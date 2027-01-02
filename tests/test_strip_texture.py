"""Measured grids in narrow rectangles with an independently corrected rim."""
import cv2
import numpy as np
from PIL import Image

import algorithms
import clean_beta
import engine55
import pixel_trace
import repair


def sample(angle, kind='grid'):
    y, x = np.indices((128, 128))
    box = clean_beta.Region(64., 64., 7.29, 58.64, angle, override=.48)
    sides, _, cover = engine55.geometry(x.shape, box.rect())
    depth = np.minimum.reduce(sides)
    wave = 35. * np.cos(x * 2*np.pi/2.91 + .2) * np.cos(y * 2*np.pi/2.91 - .4)
    inside = depth > 0.
    if kind == 'flat':
        wave[inside] = 0.
    elif kind == 'line':
        wave[inside] = -140. * (abs(y[inside] - 64) < 2.)
    elif kind == 'reverse':
        wave[inside] *= -1.
    truth = 195. + wave
    # The dark band triggers the existing phase edge correction. Only the
    # remaining interior noise should be addressed by the texture pass.
    loss = .08 * np.exp(-.5 * ((depth - 1.18) / .64)**2)
    noise = np.random.default_rng(42).normal(size=x.shape) * (.8 + 3.5 * cover)
    raw = truth * (1. - box.override * cover) * (1. - loss) + noise
    image = Image.fromarray(np.rint(raw).clip(0, 255).astype('uint8')).convert('RGB')
    return image, box, depth, truth


def check(angle, kind):
    image, box, depth, truth = sample(angle, kind)
    trace = pixel_trace.inspect(image, [box], 0, algorithm=algorithms.GRID)
    report = trace.report
    count = report.get('phase_pixels', 0)
    if kind != 'grid':
        assert count == trace.count('phase_commit') == 0, (angle, kind, count)
        return

    assert report['strip_candidate'] and abs(report['period_detected_px'] - 2.91) < .01
    assert report['strip_recheck'] == 'core'
    assert report['opacity_used'] == box.override
    assert trace.count('phase_rim') == report['phase_edge_pixels'] > 0
    assert count == trace.count('phase_commit') > 0, (angle, count)
    # The inversion also affects partially covered pixels. Compare the
    # delayed change against the image after all earlier edge corrections.
    baseline, after = trace.pair('phase_commit')
    before_rim, after_rim = trace.pair('rim')
    rim = np.any(before_rim != after_rim, axis=2)
    changed = np.any(after != baseline, axis=2)
    core = depth[trace.region] > 1.5
    assert changed.sum() == count, (angle, changed.sum(), count)
    assert not changed[~core | rim | ~trace.owned].any(), angle
    target = truth[trace.region][core]
    errors = [abs(pic[:, :, 0][core] - target).mean() for pic in (baseline, after)]
    assert errors[1] < errors[0], (angle, errors)
    print('Strip angle', angle, 'texture pixels', count, 'core MAE', np.round(errors, 3))


def weak_strip(angle, width, period, opacity, attenuation, noise, seed, vertical):
    y, x = np.indices((104, 104))
    w, h = (width, 42.) if vertical else (42., width)
    box = clean_beta.Region(52., 52., w, h, angle, override=opacity)
    sides, _, mask = engine55.geometry(x.shape, box.rect())
    d = np.minimum.reduce(sides)
    u = sides[0 if vertical else 3] - 21.
    t = 2*np.pi/period
    pattern = 35.*np.cos(t*x + .2)*np.cos(t*y - .4)
    shade = 170. + 5.*np.sin(.25*u)
    grain = np.random.default_rng(seed).normal(size=x.shape)*(.8 + noise*mask)
    for kind in ('faint', 'blank', 'reverse', 'single', 'half'):
        wave = pattern.copy()
        wave[d > 0.] *= attenuation
        if kind == 'blank':
            wave[d > 0.] = 0.
        elif kind == 'reverse':
            wave[d > 0.] *= -1.
        elif kind == 'single':
            wave[d > 0.] = 18.*np.cos(t*(x+y)[d > 0.])
        elif kind == 'half':
            wave[(d > 0.) & (u < 0.)] = 0.
        truth = shade + wave
        raw = truth * (1. - opacity*mask) + grain
        im = Image.fromarray(np.rint(raw).clip(0,255).astype('uint8')).convert('RGB')
        a = pixel_trace.inspect(im, [box], 0, algorithm=algorithms.GRID)
        if kind != 'faint':
            assert not a.report.get('strip_recheck'), (kind, angle)
            continue
        assert a.report['strip_recheck'] == 'guided'
        n = a.report['strip_recheck_pixels']
        assert a.count('phase_commit') == a.count('texture') == n > 0
        assert not a.count('phase')
        before, after = a.pair('phase_commit')
        changed = np.any(before != after, axis=2)
        core = d[a.region] > 1.5
        assert not changed[~core].any()
        assert np.max(np.abs(before.astype(int)-after)) <= 6
        for name in ('rim', 'paper'):
            if a.count(name):
                assert not np.intersect1d(a.layers[name].indices, a.layers['phase_commit'].indices).size
        target = truth[a.region][core]
        err = [np.mean(abs(pic[:, :, 0][core] - target)) for pic in (before, after)]
        assert err[1] < err[0], err
        out, (report,) = repair.restore(im, [box], algorithm=algorithms.GRID)
        assert report['strip_recheck_pixels'] == n
        assert np.array_equal(a.image, np.asarray(out)[a.region])
        print('Guided strip', angle, 'pixels', n, 'core MAE', np.round(err, 3))


def checks():
    cv2.setNumThreads(1)
    for angle in (-3., 5.):
        for kind in ('flat', 'line', 'reverse', 'grid'):
            check(angle, kind)
    weak_strip(8.52, 6.42, 2.83, .68, .30, 4., 23, True)
    weak_strip(155.22, 6.38, 3.38, .72, .75, 6., 14, False)


if __name__ == '__main__':
    checks()
