"""黑白小框合成真值及常规路径回归。"""
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from PIL import Image
import clean_beta as api
import repair
import engine55
import small_tone
import surfaces
import polyshape
import inner_tone


def fixture(width=9.3, height=6.4, angle=-17., opacity=.68, noise=0., period=0.,
            stripe=False, x0=65.3, y0=56.2, phase=0., sigma=.535, polygon=None):
    y, x = np.mgrid[:128, :146]+.5
    r = api.Region(x0, y0, width, height, angle)
    if polygon:
        r = replace(r, inner_vertices=polygon, independent=True)
        d, mask, _ = inner_tone.geometry(polygon, np.s_[0:y.shape[0], 0:y.shape[1]])
    else:
        sides, _, _ = engine55.geometry(x.shape, r.rect())
        d = np.minimum.reduce(sides)
        mask = np.prod([engine55.cdf(z/sigma) for z in sides], axis=0)
    base = 206.+.27*(x-x0)-.38*(y-y0)
    if period:
        base += 43.*np.cos(2.*np.pi*x/period+phase)*np.cos(2.*np.pi*y/period+2.*phase)
    stroke = abs(x-x0+.36*(y-y0)) < .65
    if stripe:
        base[stroke] = 32.
    values = (1.-opacity*mask)*base
    values += mask*np.random.default_rng(61).normal(size=d.shape)*noise
    im = Image.fromarray(np.rint(values.clip(0., 255.)).astype('uint8')).convert('RGB')
    return im, r, d, np.clip(base, 0., 255.), stroke


def run(im, r, kind='uniform', mode='flat'):
    out, (note,) = repair.restore(im, [r], block_type=kind, surface=mode)
    return np.asarray(out.convert('L'), float), note


def original(im, r, kind, mode):
    with patch.object(small_tone, 'fallback', lambda frame: frame.seed):
        return run(im, r, kind, mode)

def check():
    cases = [
        {}, dict(width=7.8, height=7.1, angle=45., stripe=True, noise=3., period=3.44),
        dict(width=5., height=5., angle=0., opacity=.36),
        dict(width=7., height=7., period=3., stripe=True),
        dict(width=12., height=5., angle=32., noise=5.),
        dict(period=2.96, noise=4., x0=2.),
        dict(polygon=((61.,53.),(69.,53.),(69.,56.),(67.,60.),(61.,59.))),
        dict(width=4., height=4., angle=0., x0=65., y0=56.),
        dict(width=8.5, height=7., angle=33., opacity=.81, noise=2., period=3.6),
        dict(width=6.5, height=8., angle=11., opacity=.27, period=3.44),
    ]
    maes = []
    for case in cases:
        im, r, d, truth, line = fixture(**case)
        outside = np.asarray(polyshape.mask(im.size, (r,))) == 0
        for kind in ('edge', 'uniform'):
            for mode in ('flat', surfaces.GRID):
                actual, note = run(im, r, kind, mode)
                old, baseline = original(im, r, kind, mode)
                label = case, kind, mode, note
                assert note.get('small_tone') and note['small_tone_sides'] >= 2, label
                assert note['small_tone_pixels'] >= 4 and baseline['opacity_used'] == .48, label
                assert abs(note['opacity_used']-case.get('opacity', .68)) < .045, label
                assert np.array_equal(actual[outside], np.asarray(im.convert('L'))[outside]), label
                if case.get('stripe'):
                    assert np.median(actual[(d>1.) & line]) < 65., label
                errors = [np.abs(a-truth)[d>0].mean() for a in (old, actual)]
                assert errors[1] < .45*errors[0], (label, errors)
                maes.append(errors)
    print('Synthetic interior gray MAE, before and after', len(maes), np.round(np.mean(maes, axis=0), 2))

    # 手动值（包括 0）、已有检测值、无反差、暗场、长条和过小区域不走新路径。
    im, r, *_ = fixture()
    skip = [(im, replace(r, override=v)) for v in (0., .37, .79)]
    skip += [(im, replace(r, estimate=.61)), (Image.new('RGB', im.size, 'white'), r),
             (Image.new('RGB', im.size, (18,18,18)), r)]
    skip += [fixture(width=w, height=h)[:2] for w,h in ((3.,3.), (15.,4.), (46.,9.), (16.,16.))]
    for im, r in skip:
        for kind in ('uniform','edge'):
            for mode in ('flat', surfaces.GRID):
                actual, note = run(im, r, kind, mode)
                old, baseline = original(im, r, kind, mode)
                assert 'small_tone' not in note and note == baseline
                assert np.array_equal(actual, old)
                if r.override is not None:
                    assert note['opacity_used'] == r.override

    # 常规分区拟合成功，四周测光不能重写结果。
    im, r, *_ = fixture(width=11., height=9.)
    actual, note = run(im, r, 'edge')
    old, baseline = original(im, r, 'edge', 'flat')
    assert 'profile_skipped' not in note and 'small_tone' not in note
    assert note == baseline and np.array_equal(actual, old)

    # 独立外框只裁写回范围。夹在两种颜色模式之间时仍使用本框参数。
    im, r, *_ = fixture()
    clipped = replace(r, independent=True, vertices=((64.,53.),(69.,53.),(69.,59.),(64.,59.)))
    actual, note = run(im, clipped)
    outside = np.asarray(polyshape.mask(im.size, (clipped,))) == 0
    assert np.array_equal(actual[outside], np.asarray(im.convert('L'))[outside])
    assert note['opacity_used'] == run(im, r)[1]['opacity_used']
    other = api.Region(103., 70., 19., 8., override=.30)
    color = api.Region(20., 30., 8., 8., color_override=True, override=0.)
    image, reports = repair.restore(im, [color, r, other], block_type='uniform')
    assert [m.get('small_tone',False) for m in reports] == [False, True, False]
    assert reports[1] == run(im,r)[1] and reports[2] == run(im,other)[1]
    print('Small tone tests OK')


if __name__ == '__main__':
    check()
