"""Independent exposure checks on known gray levels. No external images."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

import engine55
import flat_meter
import repair
from region_model import Region


def fixture(height=28., angle=0., estimate=None, alpha=.59):
    box = Region(88., 81., 100., height, angle, estimate=estimate)
    shape = (161, 180)
    sides, _, mask = engine55.geometry(shape, box.rect())
    u, v = sides[3]-box.w/2., sides[0]-box.h/2.
    truth = np.where(u < 5., 161., 242.)+.12*v
    truth[(abs(u+.3*v+29.) < 1.25) | (abs(u+.7*v-19.) < 1.)] = 32.
    raw = truth*(1.-alpha*mask)+np.random.default_rng(45).normal(0., 1.5, shape)
    im = Image.fromarray(np.rint(raw).clip(0, 255).astype('uint8'))
    return im, box, truth, np.minimum.reduce(sides)


def render(image, box):
    out, (report,) = repair.restore(image, [box], algorithm='flat')
    return np.asarray(out.convert('L'), float), report


def accuracy():
    errors = []
    # The original 3 x 3 sample aperture can reach the opposite edge even
    # with 100+ samples. The wider cases have stale detector estimates.
    for h, angle, estimate in ((3.5, 0., None), (4., 45., None), (4.5, 30., None),
                               (5., 30., None), (6., 45., None), (28., 43., .46),
                               (28., 0., .46), (22., 30., .72)):
        image, box, truth, depth = fixture(h, angle, estimate)
        with patch.object(flat_meter, 'check', lambda frame, seed: seed):
            before, _ = render(image, box)
        after, report = render(image, box)
        assert report['flat_meter_reason'] == 'local', (h, angle, report)
        assert report['flat_meter_peers'] == 0
        assert report['flat_meter_segments'] >= report['flat_meter_inliers'] >= 5
        assert report['flat_meter_sides'] >= 2 and report['flat_meter_spread'] < .01
        assert abs(report['flat_meter_local']-.59) < .006
        assert abs(report['opacity_used']-.59) < .006
        outside = depth < -2.
        assert np.array_equal(after[outside], np.asarray(image)[outside])
        error = [abs(x-truth)[depth > 1.2].mean() for x in (before, after)]
        assert error[1] < .65*error[0], (h, angle, error)
        errors.append(error)
    print('Flat exposure, synthetic gray MAE before and after', np.mean(errors, 0).round(3))


def probe(raw, box, samples=0, peers=()):
    data, local, region, keep = engine55.local_patch(raw, box.rect())
    frame = SimpleNamespace(raw=data, bar=local, box=box, report={}, prior_samples=samples,
                            region=region, keep=keep, flat_peers=dict(enumerate(peers)))
    saved = data.copy()
    result = flat_meter.check(frame, .48)
    assert np.array_equal(data, saved)
    return result, frame.report


def narrow_halo():
    # A dark shoulder makes the very center appear more opaque than the
    # rest of the strip. Do not "correct" an already accurate first read.
    box = Region(62.3, 61.7, 90., 4., 67.)
    sides, _, mask = engine55.geometry((126, 125), box.rect())
    d = np.minimum.reduce(sides)
    halo = .125*np.exp(-.5*((d-1.)/.55)**2)
    image = Image.fromarray(np.rint(204.*(1.-.58*(mask+halo))).astype('uint8'))
    _, report = render(image, box)
    assert report['flat_meter_before'] == report['flat_meter_after']
    assert abs(report['opacity_used']-.58) < .006


def independent_page():
    # A much larger neighbor must not pull a confidently measured flat box
    # toward its own reading before the local review even receives it.
    boxes = [Region(104., 32., 45., 22.), Region(104., 86., 165., 22.)]
    raw = np.full((115, 207), 200.)
    for box, alpha in zip(boxes, (.54, .565)):
        raw *= 1.-alpha*engine55.geometry(raw.shape, box.rect())[2]
    im = Image.fromarray(np.rint(raw).astype('uint8'))
    _, alone = render(im, boxes[0])
    _, (first, second) = repair.restore(im, boxes, algorithm='flat')
    assert first['flat_meter_before'] == alone['flat_meter_before']
    assert abs(first['opacity_used']-.54) < .003
    assert abs(second['opacity_used']-.565) < .003


def guards():
    image, box, _, depth = fixture()
    for amount in (0., .43, .76):
        out, report = render(image, replace(box, override=amount))
        assert report['flat_meter_reason'] == 'manual'
        assert amount == report['flat_meter_after'] == report['opacity_used']
        if amount == 0.:
            assert np.array_equal(out, image)
    assert probe(np.asarray(image), box, samples=16)[0] == .48
    # A darkened center cannot be inferred from blank, contradictory or
    # unrelated surroundings. The final case would clip interior details.
    sides, _, mask = engine55.geometry(depth.shape, box.rect())
    inconsistent = 210.*(1.-np.where(sides[3] < 50., .38, .60)*mask)
    assert probe(inconsistent, box)[1]['flat_meter_reason'] == 'conflict'
    clean = 210.*(1.-.59*mask)
    clipped = np.where(depth > 8., 149., clean)
    assert probe(clipped, box)[1]['flat_meter_reason'] == 'unsupported'
    assert probe(clean, replace(box, y=box.y+2.))[0] == .48
    assert probe(np.full_like(depth, 25.), box)[0] == .48
    assert probe(clean, box, peers=(.35, .44, .59))[0] == .48
    # One usable side is insufficient alone, but retains the prior page
    # calibration when independent boxes confirm its sparse reading.
    single = np.where((sides[0] < 7.) & (abs(sides[3]-50.) < 19.), clean, 20.)
    assert probe(single, box)[0] == .48
    value, report = probe(single, box, peers=(.59, .59, .59))
    assert report['flat_meter_reason'] == 'adjusted' and report['flat_meter_sides'] == 1
    assert abs(value-.59) < .002


if __name__ == '__main__':
    accuracy()
    independent_page()
    narrow_halo()
    guards()
    print('Flat exposure guards and sparse page consensus passed')
