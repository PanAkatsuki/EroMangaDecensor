"""普通逐段测光没有可用样本时，合并同一小框的有效边和中心像素。"""
from dataclasses import dataclass
import cv2
import numpy as np
import engine55


@dataclass
class Measurement:
    light: float
    core: float
    alpha: float
    sides: int
    spread: float
    noise: float


def _mad(v):
    return float(np.median(abs(v-np.median(v))))*1.4826


def measure(y, depth, contour, floor):
    # 每个核心像素只用一次，保留距真实轮廓足够远的样本。小于四个核心像素时
    # 无法区分单个墨点和遮罩，仍提示手动调节。
    radius = float(depth.max())
    if radius < 1.2 or radius > 5.8:
        return None
    inside = y[depth > np.clip(.38*radius, .85, 1.25)]
    if len(inside) < 4:
        return None
    references, drops = [], []
    for side in contour.sides:
        v = y[side.y, side.x]
        outer = v[(side.d < -1.4) & (side.d > -4.6)]
        inner = v[side.d > .8]
        if len(outer) < 4 or len(inner) < 2:
            continue
        references.append(outer)
        drops.append(np.median(outer)-np.median(inner))
    if len(references) < 2 or np.sum(np.asarray(drops) > 13.) < max(2, .6*len(drops)):
        return None
    outside = np.concatenate(references)
    # 使用相同的中高分位，减少穿过色块的墨线、阴影和少数高光的影响。
    light = float(np.percentile(outside, 60))
    core = float(np.percentile(inside, 60))
    if light < floor+27. or light-core < 14.:
        return None
    alpha = (light-core)/(light-floor)
    if not .075 < alpha < .95:
        return None
    return Measurement(light, core, alpha, len(references), _mad(outside), _mad(inside))


def _fit(side, y, data):
    # 连续位移和柔边宽度一起估计。像素很少时向标注位置收敛。
    valid = abs(side.d) <= 1.65
    if valid.sum() < 4 or not np.any(side.d[valid] < 0) or not np.any(side.d[valid] > 0):
        return 0., .46
    z = side.d[valid]
    value = y[side.y[valid], side.x[valid]]
    observed = (data.light-value)/(data.light-data.core)
    shift, sigma = np.meshgrid(np.arange(-.8, .81, .04), np.arange(.18, .86, .04))
    predicted = engine55.cdf((z-shift[..., None])/sigma[..., None])
    loss = np.mean(np.minimum(abs(predicted-observed), .22)**2, axis=2)
    loss += .007*shift**2 + .017*(sigma-.46)**2
    k = np.argmin(loss)
    return float(shift.flat[k]), float(sigma.flat[k])


def profiles(y, contour, data):
    return tuple(_fit(s, y, data) for s in contour.sides)


def coverage(y, depth, contour, coords, data, report, *, fits=None):
    if fits is None:
        fits = profiles(y, contour, data)
    report.update(color_small=True, color_fits=[[round(a, 3), round(b, 3)] for a, b in fits])
    # 凸轮廓在拐角处同时受两条边影响。凹多边形仍按最近实边和有符号距离处理。
    if len(fits) == len(coords) and cv2.isContourConvex(np.asarray(coords, dtype='f')):
        yy, xx = np.ogrid[:depth.shape[0], :depth.shape[1]]
        mask = np.ones_like(y)
        for side, (shift, sigma) in zip(contour.sides, fits):
            x, y0 = coords[side.index]
            nx, ny = side.normal
            distance = (xx+.5-x)*nx+(yy+.5-y0)*ny
            mask *= engine55.cdf((distance-shift)/sigma)
    else:
        mask = engine55.cdf(depth/.46)
        for side, (shift, sigma) in zip(contour.sides, fits):
            mask[side.y, side.x] = engine55.cdf((side.d-shift)/sigma)
    mask[mask < .001] = 0.
    return mask


def stabilize(restored, mask, data, floor, alpha):
    """透光率低时抑制反算放大的量化噪声。相连的深色线条和框外像素保持原值。"""
    expected = (1.-data.alpha)*data.spread
    excess = np.sqrt(max(0., data.noise**2-expected**2))
    if excess < 1.6 or alpha < .45:
        return restored
    base = min(255., floor+(data.core-floor)/max(.05, 1.-alpha))
    strength = np.clip((alpha*mask-.24)/.53, 0., 1.)
    strength *= min(1., (excess-1.6)/4.) * np.clip((38.-data.spread)/22., 0., 1.)
    delta = base-restored
    # 在反算前的尺度判断暗点是否异常；一条穿出小框的细线可从框外获得佐证。
    significance = delta*(1.-alpha*mask)/max(4., .88*excess)
    dark = np.clip((significance-.85)/1.25, 0., 1.)
    adjacent = cv2.boxFilter(dark, -1, (3, 3), normalize=False)-dark
    support = dark*np.clip((adjacent-.7)/1.35, 0., 1.)
    # 一像素细线上的局部噪声可能让中间一个点偏亮。只在两端均为深色，
    # 且中心也有亮度下降证据时减弱降噪，不跨越图像边界。
    bridge = np.zeros_like(restored)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = restored[1+dy:restored.shape[0]-1+dy, 1+dx:restored.shape[1]-1+dx]
        b = restored[1-dy:restored.shape[0]-1-dy, 1-dx:restored.shape[1]-1-dx]
        np.maximum(bridge[1:-1,1:-1], base-np.maximum(a,b), out=bridge[1:-1,1:-1])
    through = np.clip((bridge-60.)/56., 0., 1.) * np.clip((significance-.35)/.55, 0., 1.)
    support = np.maximum(support, through)
    value = restored+.88*strength*(1.-support)*delta
    value -= .75*through*strength*np.clip(bridge-delta, 0., 88.)
    return np.clip(value, 0., 255.).astype('f')
