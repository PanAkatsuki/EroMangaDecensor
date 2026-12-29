"""小尺寸彩色遮罩回归。图案、遮罩和比较真值均为合成信号。"""
from dataclasses import replace
import numpy as np
from PIL import Image
import cv2
import clean_beta as api
import color_restore as color
import engine55
import repair
import inner_tone
import polyshape


def fixture(width=7.8, height=7., angle=0., opacity=.855, noise=0., subsample=True, stripe=True, x0=62., y0=58.5):
    y, x = np.mgrid[:144, :172].astype('f')+.5
    r = api.Region(x0, y0, width, height, angle, color_override=True)
    sides, _, _ = engine55.geometry(x.shape, r.rect())
    d = np.minimum.reduce(sides)
    mask = np.prod([engine55.cdf(z/.45) for z in sides], axis=0)
    base = .91 + .055*np.cos(2.*np.pi*x/3.2)*np.cos(2.*np.pi*y/3.2)
    base[x > 116.] = 0.
    base[y < 16.] = 1.
    line = (abs(x-x0+.33*(y-y0)) < .7) & (y > y0-1.)
    if stripe:
        base[line] = .06
    ink = np.array([153., 36., 137.])
    def render(signal):
        c = ink + (255.-ink)*signal[..., None]
        if subsample:
            lum = color.luma(c)
            c = lum[..., None]+cv2.GaussianBlur(c-lum[..., None], (0, 0), 1.)
        return np.rint(c.clip(0., 255.)).astype('uint8')
    actual = render(base*(1.-opacity*mask)).astype(float)
    actual += (mask * np.random.default_rng(172).normal(size=d.shape)*noise)[..., None]
    return Image.fromarray(np.rint(actual.clip(0., 255.)).astype('uint8')), r, d, render(base), line


def check():
    from unittest.mock import patch
    import color_small
    for opt in ({}, {'noise': 8.}, {'width': 5., 'height': 5., 'angle': 27.},
                {'angle': 35.}, {'width': 12., 'height': 6.}, {'subsample': False},
                {'opacity': .55, 'width': 6., 'height': 6., 'angle': 18.}, {'x0': 1.5}):
        im, r, d, truth, stroke = fixture(**opt)
        out, (note,) = repair.restore(im, (r,), block_type='edge', surface='adaptive_paper')
        assert note['color_small'] and note['color_pixels'] > 0 and note['color_samples'] >= 2
        assert abs(note['opacity_used']-opt.get('opacity', .855)) < .055
        src, result = np.asarray(im), np.asarray(out)
        valid = np.asarray(polyshape.mask(im.size, (r,))) > 0
        assert np.array_equal(src[~valid], result[~valid])
        assert np.abs(result.astype(float)-truth)[(d > 0) & ~stroke].mean() < 10.
        assert np.median(color.luma(result)[(d > 0) & stroke]) < 150.
        assert repair.restore(im, [replace(r, book_color=True, color_override=None)])[0].tobytes() == out.tobytes()
        with patch.object(color_small, 'measure', return_value=None):
            old, (previous,) = repair.restore(im, [r])
        assert previous['color_skip'] == 'reference' and old.tobytes() == im.tobytes()
    im, r, d, _, _ = fixture()
    manual, (info,) = repair.restore(im, (replace(r, override=.55),))
    assert info['opacity_used'] == .55 and color.luma(np.asarray(manual))[d > 1].mean() < 190.
    assert repair.restore(im, (replace(r, override=0.),))[0].tobytes() == im.tobytes()
    # 空白、无有效中心和缺乏对比度的选区不应被提亮。
    for original, box in [(Image.new('RGB', im.size, 'white'), r), (im, replace(r, w=2., h=2.)),
                          (im, replace(r, x=21., y=36.))]:
        checked, (info,) = repair.restore(original, (box,))
        assert checked.tobytes() == original.tobytes() and info.get('color_skip') == 'reference'
    large, big, *_ = fixture(width=65., height=22.)
    with patch.object(color_small, 'measure', side_effect=AssertionError('unexpected fallback')):
        repair.restore(large, (big,))
        repair.restore(im, (replace(r, color_override=False),))
    print('Small color sampling, ink and guards OK', flush=True)


if __name__ == '__main__':
    check()
