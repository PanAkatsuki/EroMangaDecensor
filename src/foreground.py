"""有边缘网点的前景复核。在原图上判断，绝不使用反算后的亮度作为证据。"""
import math

import cv2
import numpy as np

from phase_screen import offsets


def protected(raw, trans, dist):
    return (dist > 1.9) & (raw > 255.*trans + max(14., trans*31.))


def _basis(grid):
    # 用两支实测频率拟合局部底色、坡度和任意相位的网纹。去掉待判的中心像素，
    # 避免孤立的白字或反光点把自己的预测值拉高。
    sigma = max(1.85, .58*grid.period)
    r = math.ceil(2.3*sigma)
    y, x = np.mgrid[-r:r+1, -r:r+1]
    use = (x*x+y*y <= r*r) & ((x != 0) | (y != 0))
    x, y = x[use], y[use]
    weight = np.exp(-.5*(x*x+y*y)/sigma**2)
    basis = [np.ones_like(x), x/sigma, y/sigma]
    for fx, fy in grid.waves:
        phase = 2*np.pi*(fx*x+fy*y)
        basis.extend([np.cos(phase), np.sin(phase)])
    design = np.stack(basis, axis=1)
    moments = (design[:, :, None]*design[:, None, :]).reshape(len(x), -1)
    return x, y, weight, design, moments


def _predict(raw, valid, x, y, basis, ceiling):
    dx, dy, weight, design, moments = basis
    iy, ix = y[:, None]+dy, x[:, None]+dx
    # 框外、柔边和强前景都不参与拟合。轻微正则化处理极窄选区的退化分布。
    values = raw[iy, ix]
    w = weight * valid[iy, ix]
    # 第二次拟合降低穿过网点的笔画对相位和亮度的干扰。
    for iteration in range(2):
        normal = (w @ moments).reshape(-1, 7, 7) + np.eye(7)*.001
        rhs = (w*values) @ design
        coeff = np.linalg.solve(normal, rhs[:, :, None])[:, :, 0]
        error = values - coeff @ design.T
        if iteration == 0:
            w *= np.minimum(1., 12./np.maximum(1., abs(error)))
    mass = w.sum(axis=1)
    tone, _, _, a, b, c, d = coeff.T
    amp1, amp2 = np.hypot(a, b), np.hypot(c, d)
    noise = np.sqrt((w*error**2).sum(axis=1)/np.maximum(mass, 1.))
    amp = np.hypot(amp1, amp2)
    # 两个方向都要有稳定信号，且中心应落在亮相位。按局部网点振幅和残差
    # 放宽透光上限，仍设硬上限，避免吞掉比网点亮得多的前景。
    crest = a+c
    predicted = tone+crest
    tolerance = np.clip(.60*amp + 1.35*noise, 6., 24.)
    return ((mass >= .35*weight.sum()) &
            (np.minimum(amp1, amp2) >= np.maximum(2., .48*noise)) &
            (amp >= noise) & (crest >= .55*(amp1+amp2)) &
            (predicted >= ceiling - .5*tolerance) &
            (raw[y, x] <= predicted+tolerance))


def release(raw, trans, dist, grid, keep):
    """仅复核略超透光上限的孤点。没有足够可靠的同相位邻居时保留旧判断。"""
    ceiling = 255.*trans
    limit = max(14., trans*31.)
    inside = np.zeros(raw.shape, bool)
    inside[keep] = True
    inside &= dist > 1.25
    candidates = protected(raw, trans, dist) & inside & (raw <= ceiling+limit+18.)
    if not candidates.any():
        return None
    bright = inside & (raw > ceiling + .7*limit)
    # 八邻域内相连的亮点按笔画保护，包含反锯齿边缘。
    isolated = cv2.boxFilter(bright.astype('uint8'), -1, (3, 3), normalize=False) == 1
    candidates &= isolated
    if not candidates.any():
        return None
    pairs = offsets(grid, lite=True)
    if not pairs:
        return None
    basis = _basis(grid)
    # local_patch 的边缘有复制填充。索引必须仍在数组内，样本须落在实际图像内。
    pad = max(int(basis[0].max()), max(max(abs(u), abs(v)) for u, v, _ in pairs))
    candidates[:pad] = candidates[-pad:] = False
    candidates[:, :pad] = candidates[:, -pad:] = False
    y, x = np.nonzero(candidates)
    valid = inside & (raw <= ceiling+limit+18.)
    released = np.zeros(raw.shape, bool)
    for start in range(0, len(x), 512):
        xx, yy = x[start:start+512], y[start:start+512]
        # 同一条直线上的两个亮点只能投一票，避免把单向排线判成网点。
        votes = np.zeros(len(xx), 'uint8')
        for u, v, _ in pairs:
            pos, neg = (yy+v, xx+u), (yy-v, xx-u)
            votes += ((valid[pos] & (raw[pos] >= ceiling-limit)) |
                      (valid[neg] & (raw[neg] >= ceiling-limit)))
        xx, yy = xx[votes >= 2], yy[votes >= 2]
        if len(xx):
            released[yy, xx] = _predict(raw, valid, xx, yy, basis, ceiling)
    return released if released.any() else None
