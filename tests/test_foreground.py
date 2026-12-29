"""前景复核回归。合成不同方向的网点、单向排线和叠加笔画。"""
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from PIL import Image
import clean_beta as api
import adaptive_screen
import engine55
import foreground
import repair
import surfaces


def sample(period=3.44, tilt=0., alpha=.69):
    y, x = np.mgrid[-88:88, -108:108]
    r = api.Region(108., 88., 132., 54., -17., override=alpha)
    sides, _, mask = engine55.geometry(x.shape, r.rect())
    dist = np.minimum.reduce(sides)
    f = np.deg2rad(tilt+45.)
    c, s = np.sqrt(2.)*np.array([np.cos(f), np.sin(f)])/period
    grid = adaptive_screen.Lattice(((c, s), (s, -c)), 8, 9)
    wave = np.cos(2*np.pi*(c*x+s*y))+np.cos(2*np.pi*(s*x-c*y))
    # 模拟缩放后网点亮峰超过色块的名义透光上限。
    raw = (186.+62.*wave)*(1.-mask*alpha)
    raw = np.rint(raw).clip(0., 255.)
    line = ((x == 24) & (abs(y+8) < 13)) | ((abs(x-24)<10) & (y == -7))
    raw[line] = round(255.*(1.-alpha)+18.)
    raw[88, 85] = 215
    return raw, r, grid, dist, line


def check():
    for period, tilt, alpha in ((3.44, 0., .69), (3., 0., .63), (4., 5., .68),
                                (5.3, 23., .55), (2.97, -7., .70)):
        raw, r, grid, d, line = sample(period, tilt, alpha)
        t = 1.-alpha
        freed = foreground.release(raw, t, d, grid, np.s_[:, :])
        assert freed is not None and freed[88, 108]
        assert not freed[line].any() and not freed[88, 85]
        assert not freed[~foreground.protected(raw, t, d)].any()
        im = Image.fromarray(raw.astype('uint8')).convert('RGB')
        out, (note,) = repair.restore(im, [r], block_type='edge', surface=surfaces.GRID)
        after = np.asarray(out)[:, :, 0]
        assert note['foreground_released'] > 0 and after[88, 108] > 230
        assert np.array_equal(after[line], raw[line]) and after[88, 85] == 215
        assert np.array_equal(after[d < -8], raw[d < -8])
        with patch.object(foreground, 'release', return_value=None):
            before, (old,) = repair.restore(im, [r], block_type='edge', surface=surfaces.GRID)
        assert np.asarray(before)[88, 108, 0] == raw[88, 108]
        assert old['foreground_kept']-note['foreground_kept'] == note['foreground_released']
        assert old['opacity_used'] == note['opacity_used']

    raw, r, grid, d, line = sample()
    t = 1.-r.override
    # 中心改成亮点，但四周仍处在暗相位。缺少有效邻居或只有单向线条也应放弃。
    opposite = 115. - raw
    opposite[88, 108] = raw[88, 108]
    stripe = np.full_like(raw, 76.)
    stripe[88, 108] = 96.
    y, x = np.indices(raw.shape)
    lines = 68. + 28.*np.cos(2*np.pi*(x+y-196)/grid.period)
    for case in (opposite, stripe, lines):
        released = foreground.release(case, t, d, grid, np.s_[:, :])
        assert released is None or not released[88, 108]
    assert foreground.release(raw, t, d, grid, np.s_[86:90, 106:110]) is None
    im = Image.fromarray(raw.astype('uint8')).convert('RGB')
    with patch.object(foreground, 'release', side_effect=AssertionError('unexpected release')):
        for mode, kind in [('flat', 'edge'), ('flat', 'uniform'), (surfaces.GRID, 'uniform')]:
            repair.restore(im, [r], block_type=kind, surface=mode)
        repair.restore(im, [replace(r, color_override=True)], block_type='edge', surface=surfaces.GRID)
        repair.restore(im, [replace(r, override=0.)], block_type='edge', surface=surfaces.GRID)
    print('Foreground phase, continuous ink, clipping and routes OK', flush=True)


if __name__ == '__main__':
    check()
