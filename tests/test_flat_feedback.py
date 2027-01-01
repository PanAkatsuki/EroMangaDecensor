"""Synthetic Flat meter checks, including mixed paper and stroke safeguards."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import flat_feedback
import flat_guided
import flat_meter
import pixel_trace
import repair
from test_flat_bridge import fixture


def source(angle, ripple=True):
    box, _, t, cov, d, _ = fixture(19., angle)
    truth = 227.+.05*t
    truth[abs(t-4.) < 1.2] = 21.
    raw = truth*(1.-.56*cov)
    if ripple:
        raw += 15.*np.exp(-.5*((d+1.03)/.36)**2)-11.*np.exp(-.5*((d-1.05)/.32)**2)
    image = Image.fromarray(np.clip(raw.round(), 0, 255).astype('uint8'))
    return image, replace(box, override=None), truth, d

def exposure():
    for angle in (0., 19., -52., 71.):
        im, box, truth, depth = source(angle)
        with patch.object(flat_meter, 'check', return_value=.62):
            trace = pixel_trace.inspect(im, (box,), 0, algorithm='flat')
            out, (report,) = repair.restore(im, [box], algorithm='flat')
        assert trace.report == report
        assert np.array_equal(trace.image, np.asarray(out.convert('RGB'))[trace.region])
        assert trace.history.index('flat_feedback') < trace.history.index('inverse')
        assert report['flat_feedback_reason'] == 'adjusted'
        assert report['flat_feedback_before'] > .61
        assert report['flat_feedback_clip_before'] > report['flat_feedback_clip_after'] == 0
        alpha = report['opacity_used']
        assert abs(alpha-.56) < .003
        assert abs(np.asarray(out.convert('L'), float)-truth)[depth > 3.].mean() < 2.
        replay, _ = repair.restore(im, [replace(box, override=alpha)], algorithm='flat')
        assert np.array_equal(replay, out)
        with patch.object(flat_feedback, 'calibrate', side_effect=AssertionError):
            _, (manual,) = repair.restore(im, [replace(box, override=.62)], algorithm='flat')
            assert manual['opacity_used'] == .62


def safeguards():
    im, box, _, _ = source(33., ripple=False)
    with patch.object(flat_meter, 'check', return_value=.62):
        _, (report,) = repair.restore(im, [box], algorithm='flat')
    assert report['flat_feedback_reason'] == 'step'
    assert report['flat_feedback_after'] == report['flat_feedback_before']

    # Near-white paper can clip naturally and peers do not prove an error.
    rows = [flat_feedback.Reading(side, level, np.full(12, .42*level), .58, .8, side == 0, 0)
            for side, level in [(0, 249.), (0, 251.), (0, 238.), (1, 254.)]]
    frame = SimpleNamespace(box=box, integer_step=0, report={}, flat_peers={0: .58, 1: .58})
    block = SimpleNamespace(opacity=.62)
    with patch.object(flat_feedback, '_readings', return_value=rows):
        assert flat_feedback.calibrate(frame, block) == block.opacity
        assert frame.report['flat_feedback_reason'] == 'step'
    with patch.object(flat_feedback, '_readings', return_value=rows[:3]):
        assert flat_feedback.calibrate(frame, block) == block.opacity
        assert frame.report['flat_feedback_reason'] == 'weak'


def shoulder(offset, noise, step=False):
    box, z, _, cov, _, contour = fixture(19., 43.)
    reference = np.full_like(z, 210.)
    raw = reference*(1.-box.override*cov)
    raw += 18.*np.exp(-.5*((z+.86)/.42)**2)-14.*np.exp(-.5*((z-1.1)/.47)**2)
    raw += offset*(z > (1.55 if step else 2.45))
    raw += (z > 2.45)*np.random.default_rng(13).normal(0., noise, z.shape)
    base = raw/(1.-box.override*cov)
    side = contour.sides[0]
    ids = side.y, side.x
    return flat_guided._window(side.t, side.d, raw[ids], base[ids], base[ids],
                               np.ones_like(side.d, bool), box.override)

def adaptive_limit():
    _, response = shoulder(9., 3.)
    assert response is not None and response[-1]
    assert shoulder(9., 0.)[1] is None
    assert shoulder(9., 3., True)[1] is None
    assert shoulder(19., 3.)[1] is None


if __name__ == '__main__':
    cv2.setNumThreads(1)
    exposure()
    safeguards()
    adaptive_limit()
    print('Flat feedback, manual replay, mixed surfaces and guided bias limits passed')
