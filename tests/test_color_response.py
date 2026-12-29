"""全彩色块的合成回归。真值为渐变、饱和色、交叉墨线与高光。"""
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from PIL import Image
import clean_beta as api
import color_response as response
import color_restore as color
import inner_tone
import polyshape
import repair
import engine55


def fixture(angle=-32., width=16., ringing=True, neutral=False, ink=True):
    y, x = np.mgrid[:160, :244].astype('f')
    r = api.Region(122., 80., 166., width, angle, book_color=True)
    d, _, _ = inner_tone.geometry(color.shape(r), np.s_[0:160, 0:244])
    v = x*.85 - y*.48
    Y = 174. + 31.*np.sin(v/26.) + .16*x
    if ink:
        Y -= 112.*np.exp(-.5*((x-.28*y-94.)/1.1)**2)
        Y += 27.*np.exp(-.5*((x+.19*y-158.)/3.)**2)
    red, blue = 18.+5.*np.cos(v/18.), -14.-6.*np.cos(v/14.)
    red = np.where((x < 38) & (y < 65), -46., red)
    blue = np.where((x < 38) & (y < 65), 19., blue)
    green = (-.299*red-.114*blue)/.587
    original = np.clip(Y[:, :, None]+np.stack([red, green, blue], axis=-1), 0., 255.)
    shade = np.stack([red/1.8, green/1.8, blue/1.8], axis=-1)
    tinted = (Y[:, :, None]-56.)/3.3+shade
    if neutral:
        tinted = original*.28
    mask = engine55.cdf(d/.4)
    if ringing:
        mask += .205*(np.exp(-((d-.87)/.55)**2)-np.exp(-((d+.87)/.55)**2))
    raw = original + mask[:, :, None]*(tinted-original)
    im = Image.fromarray(np.rint(raw).clip(0,255).astype('uint8'))
    return im, r, d, original


def check():
    for angle, width, ring in ((-32, 16, True), (0, 28, True), (62, 15, True), (-17, 28, False)):
        im, r, d, truth = fixture(angle, width, ring)
        before = im.tobytes()
        out, (note,) = repair.restore(im, (r,))
        assert note['color_response_samples'] >= 5
        assert note.get('color_ringing', False) == ring
        with patch.object(response, 'restore', return_value=None):
            baseline, _ = repair.restore(im, (r,))
        actual, old = np.asarray(out), np.asarray(baseline)
        edge = abs(d) < 2.
        ink = edge & (color.luma(truth) < 115.)
        for mask, factor in [(d >= 3., .35), (edge, .45), (ink, 1.)]:
            ref = abs(old[mask]-truth[mask]).mean()
            error = abs(actual[mask]-truth[mask]).mean()
            print(angle, int(mask.sum()), round(float(ref), 2), round(float(error), 2))
            assert error < factor*ref
        allowed = np.asarray(polyshape.mask(im.size, (r,))) > 0
        assert np.array_equal(actual[~allowed], np.asarray(im)[~allowed])
        assert before == im.tobytes()
        assert repair.restore(im, [replace(r, override=0.)])[0].tobytes() == before
        dark, _ = repair.restore(im, [replace(r, override=note['opacity_used']-.05)])
        assert np.asarray(dark)[d > 4].mean() < actual[d > 4].mean()
        assert repair.restore(im, [r, r])[0].tobytes() == out.tobytes()
        assert repair.restore(im, [replace(r, book_color=False, color_override=True)])[0].tobytes() == out.tobytes()
    # 普通黑色透明层即使不透明度很高也不应重新拟合色差。
    im, r, _, _ = fixture(neutral=True, ringing=False)
    out, (note,) = repair.restore(im, (r,))
    assert 'color_response_gains' not in note
    with patch.object(response, 'restore', return_value=None):
        assert repair.restore(im, (r,))[0].tobytes() == out.tobytes()
    with patch.object(response, 'restore', side_effect=AssertionError('route')):
        repair.restore(im, [replace(r, color_override=False)])
    # 裁去短边后侧边索引不再连续，仍按可见轮廓工作。
    im, r, _, _ = fixture(angle=0)
    clipped = im.crop((55, 0, im.width, im.height))
    cut, (note,) = repair.restore(clipped, (replace(r, x=r.x-55.),))
    assert cut.size == clipped.size and note['color_ringing']
    print('Full color response and rim guards OK', flush=True)


if __name__ == '__main__':
    check()
