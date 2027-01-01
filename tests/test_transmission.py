"""Paired ringing measured from raw strips, with or without a full grid."""
from contextlib import nullcontext
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import adaptive_screen
import clean_beta as api
import edge_transmission
import engine55
import frame_edit
import halftone_steps
import inner_tone
import pixel_trace
import repair
from rim_geometry import Contour
from test_phase_local import OPTS


def fixture(poly=True, kind='paired', textured=False, angle=18.6):
    y, x = np.indices((132, 176))
    r = api.Region(88., 66., 72., 24., angle, override=.68)
    if poly:
        q = tuple(tuple(r.point(a, b)) for a, b in
                  ((-1., -1.), (1., -1.), (.81, -.13), (.94, .94), (-1., 1.)))
        r = frame_edit.inner_shape(r, q)
        d, _, _ = inner_tone.geometry(q, np.s_[0:132, 0:176])
    else:
        sides, _, _ = engine55.geometry(x.shape, r.rect())
        d = np.minimum.reduce(sides)
    wave = np.cos((x+y)*2.*np.pi/3.37) + .7*np.cos((x-y)*2.*np.pi/3.37)
    truth = 180. + .06*x + (22.*wave if textured else np.random.default_rng(12).normal(0., 2., x.shape))
    if kind == 'shadow':
        truth -= 38.*np.exp(-.5*((d-.65)/.83)**2)
    if kind == 'step':
        truth -= 23.*(d > 0.)
    if kind == 'stroke':
        truth[abs(x+.2*y-100.) < 1.7] = 24.
    high = .065*np.exp(-.5*((d+1.12)/.37)**2)
    low = .074*np.exp(-.5*((d-1.12)/.38)**2)
    gain = 1.-r.override*engine55.cdf(d/engine55.SIGMA)
    if kind in ('paired', 'stroke', 'local'):
        gain += (high-low) * ((x < 62) if kind == 'local' else 1.)
    elif kind == 'dark':
        gain -= low
    elif kind == 'bright':
        gain += high
    raw = np.rint(truth*gain).clip(0, 255).astype('uint8')
    return Image.fromarray(raw).convert('RGB'), r, d, truth


def check(poly, kind, textured=False, angle=18.6):
    page, r, d, truth = fixture(poly, kind, textured, angle)
    with nullcontext() if textured else patch.object(adaptive_screen, 'detect', return_value=None):
        q = pixel_trace.inspect(page, [r], 0, **OPTS)
        result, (meta,) = repair.restore(page, [r], **OPTS)
    assert np.array_equal(np.asarray(result)[q.region], q.image)
    n = q.count('transmission')
    assert n == meta.get('transmission_pixels', 0) == meta['transmission_up']+meta['transmission_down']
    assert meta['opacity_used'] == r.override
    if kind not in ('paired', 'stroke', 'local'):
        assert n == 0, (poly, kind, n)
        return
    assert n > 0 and meta['transmission_up'] and meta['transmission_down']
    if kind != 'local':
        long_sides = {1, 4} if poly else {0, 2}
        assert long_sides.issubset(meta['transmission_sides']), meta['transmission_sides']
        if not textured and not poly:
            # Short edges in this clean fixture have two independent strips.
            assert meta['transmission_sides'] == [0, 1, 2, 3]
    if not textured:
        assert not meta['period_px']
    assert halftone_steps.details(q, 'transmission')[-1]
    pre, post = q.pair('transmission')
    delta = np.any(pre != post, axis=2)
    if kind == 'local':
        # Only part of the contour rings. Evidence must not spill into
        # the clean continuation of a confirmed edge.
        assert np.all(np.where(delta)[1] + q.region[1].start < 62)
    near = d[q.region]
    assert not np.any(delta & ((near <= -1.65) | (near >= 2.1)))
    assert not np.any(delta & (truth[q.region] < 40.))
    def error(a):
        return np.mean(abs(a[:,:,0][delta]-truth[q.region][delta]))
    print(poly, kind, textured, n, round(error(pre), 2), round(error(post), 2))
    assert error(post) < .65*error(pre)


def ownership():
    page, r, d, _ = fixture(False)
    raw = np.asarray(page)[:,:,0].astype(float)
    cov = engine55.cdf(d/engine55.SIGMA)
    base = np.minimum(255., raw/(1.-r.override*cov))
    contour = Contour(raw.shape, np.s_[:,:], r.rect(), None)
    write = np.indices(raw.shape)[1] < r.x
    cov[:, :70] = 0.
    fixed = edge_transmission.refine(raw, base, cov, contour, r.override, {}, write, None)
    assert np.any(fixed != base)
    assert not np.any((fixed != base) & (~write | (cov == 0.)))


if __name__ == '__main__':
    cv2.setNumThreads(1)
    ownership()
    for angle in (0., 90.):
        check(False, 'paired', True, angle)
        check(False, 'step', True, angle)
    for poly in (False, True):
        for kind in ('clean', 'shadow', 'dark', 'bright', 'local', 'step', 'paired', 'stroke'):
            check(poly, kind)
        check(poly, 'step', True)
        check(poly, 'paired', True)
