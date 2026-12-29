"""针对近灰色漫画的逐框色度校准。比较等亮度的内外样本，保持合成后的 8 位灰度。"""
from dataclasses import dataclass

import cv2
import numpy as np

import polyshape as poly


@dataclass(frozen=True)
class Contour:
    inner: tuple
    bounds: tuple


def contours(regions):
    items = []
    for r in regions:
        inner = tuple(tuple(p) for p in getattr(r, 'inner_vertices', ())) or tuple(
            tuple(r.point(u, v)) for u, v in ((-1,-1),(1,-1),(1,1),(-1,1)))
        x, y = zip(*inner)
        items.append(Contour(inner, (min(x), min(y), max(x), max(y))))
    return items


def snapshot(src, weights, contour):
    sl = poly.bounds(contour.inner, weights.shape[::-1], pad=21)
    rgb = src[sl]
    # 超大区域走原有分块流程，避免在简化路径上分配整页工作数组。
    if rgb.size > 3*1_200_000 or not rgb.size:
        return None
    if np.array_equal(rgb[...,0], rgb[...,1]) and np.array_equal(rgb[...,2], rgb[...,1]):
        return None
    return sl, weights[sl].copy()


def _ring(contours, index, sl):
    inner = poly.raster(contours[index].inner, sl)
    if not inner.any() or inner.all():
        return None, None
    dist = cv2.distanceTransform((~inner).astype('uint8'), cv2.DIST_L2, 5)
    ring = (dist >= 4.) & (dist <= 17.)
    row, col = sl
    # 无论相邻选区是否已经写回，均排除其实际内框和过渡带。
    for j, other in enumerate(contours):
        x0, y0, x1, y1 = other.bounds
        if (j == index or other.inner == contours[index].inner or x0 >= col.stop+3 or y0 >= row.stop+3
                or x1 <= col.start-3 or y1 <= row.start-3):
            continue
        blocked = poly.raster(other.inner, sl).astype('uint8')
        ring &= cv2.dilate(blocked, np.ones((7,7),'uint8')) == 0
    core = cv2.erode(inner.astype('uint8'), np.ones((3,3),'uint8')) != 0
    return core, ring


def _luma(rgb):
    # 与 Pillow 的 RGB 转 L 相同的定点系数和舍入。
    r, g, b = rgb.astype(np.int32).T
    return (19595*r + 38470*g + 7471*b + 32768) >> 16


def _diff(rgb):
    return rgb[:,(0,2)].astype(float) - rgb[:,1:2]


def _curve(lum, diff):
    # 灰度轴上平滑统计，按样本量限制可用的亮度范围。
    kernel = np.maximum(0., 1. - np.abs(np.arange(-18,19))/19.)
    def smooth(values=None):
        return np.convolve(np.bincount(lum, weights=values, minlength=256), kernel, 'same')
    support = smooth()
    def average(data):
        return np.column_stack([smooth(channel) for channel in data.T])/np.maximum(support[:,None], .001)
    first = average(diff)
    # 限制少数异色像素对参考调子的影响，保留随亮度改变的纸色、墨色。
    center = first[lum]
    return average(center + np.clip(diff-center, -3., 3.)), support


def _bias(lum, diff, side, ref_lum, ref_diff, ref_side):
    inside, n = _curve(lum, diff)
    outside, m = _curve(ref_lum, ref_diff)
    support = np.clip((np.minimum(n,m)-5.)/20., 0., 1.)
    good = support[lum] > .25
    if good.sum() < max(40, .30*len(lum)):
        return None
    # 两个方向的偏色分量在多个区段上都应得到支持。
    error = inside - outside
    shift = np.median(error[lum[good]], axis=0)
    norm = np.linalg.norm(shift)
    if not 1.15 < norm < 12.:
        return None
    axis = shift / norm
    for half in (side, ~side):
        chosen = good & half
        if chosen.sum() < 12:
            return None
        delta = (diff[chosen] - outside[lum[chosen]]) @ axis
        if np.median(delta) < .45*norm or np.mean(delta > .25) < .60:
            return None
    # 框外两侧若分别来自不同色调区域，不把其中一侧的颜色带入选区。
    for half in (ref_side, ~ref_side):
        valid = half & (support[ref_lum] > .25)
        if valid.sum() < 20:
            return None
        residual = ref_diff[valid] - outside[ref_lum[valid]]
        if np.linalg.norm(np.median(residual, axis=0)) > np.clip(.50*norm, 1.4, 2.5):
            return None
    # 亮度档之间允许偏移量不同，拒绝与总体偏色方向矛盾的局部信号。
    length = np.linalg.norm(error, axis=1)
    alignment = (error @ axis) / np.maximum(.01, length)
    strength = support * np.clip((alignment-.35)/.45, 0., 1.)
    strength *= np.clip((length-.45)/.95, 0., 1.) * min(1., (norm-1.15)/.8)
    strength *= np.minimum(1., 8./np.maximum(.01,length))
    return error * strength[:,None], outside


def _encode(lum, diff, previous):
    # 从 R-G、B-G 和已确定的灰度重建三通道。越界时收缩色度，不裁掉亮度。
    output = previous.copy()
    pending = np.arange(len(lum))
    for scale in (1., .80, .55, .25):
        if not len(pending):
            break
        a, b = np.rint(scale * diff[pending]).astype(np.int32).T
        g = lum[pending] - ((19595*a + 7471*b + 32768) >> 16)
        rgb = np.column_stack((g+a, g, g+b))
        ok = (rgb.min(1) >= 0) & (rgb.max(1) <= 255)
        output[pending[ok]] = rgb[ok]
        pending = pending[~ok]
    return output


def record(pending, area, weights, index):
    if area is None:
        return
    sl, before = area
    # 仅记录实际取得覆盖权的像素，按最终覆盖率排除被后续框替代的部分。
    w = weights[sl]
    changed = (w > before) & (w > .035)
    if changed.sum() >= 48:
        pending.append((index, sl, np.packbits(changed), w[changed]))


def calibrate(src, gray, result, weights, area, contours, r, report):
    index, sl, bits, values = area
    w = weights[sl]
    y, x = np.nonzero(np.unpackbits(bits, count=w.size).reshape(w.shape))
    won = w[y,x] == values
    y, x = y[won], x[won]
    if len(y) < 48:
        return
    rgb = result[sl][y,x]
    lum = _luma(rgb)
    lift = lum - gray[sl][y,x]
    saturation = np.ptp(rgb, axis=1)
    if (saturation > 24).mean() > .06 or np.count_nonzero(saturation) < 35:
        return
    core, ring = _ring(contours, index, sl)
    if ring is None:
        return
    ry, rx = np.nonzero(ring)
    if len(ry) < 80:
        return
    ref = src[sl][ry,rx]
    value = gray[sl][ry,rx]
    near_gray = np.ptp(ref, axis=1) <= 24
    if near_gray.mean() < .94:
        return
    use = core[y,x] & (w[y,x] >= .85) & (lift >= 6) & (lum >= 45) & (saturation <= 24)
    ref_ok = near_gray & (value >= 35)
    if use.sum() < 48 or ref_ok.sum() < 64:
        return
    u, v = r.axes()
    if r.h > r.w:
        u, v = v, u
    def half(ys, xs, direction):
        return ((xs + sl[1].start + .5 - r.x)*direction[0] +
                (ys + sl[0].start + .5 - r.y)*direction[1]) >= 0.
    diff = _diff(rgb)
    model = _bias(lum[use], diff[use], half(y[use],x[use],u),
                  value[ref_ok], _diff(ref[ref_ok]), half(ry[ref_ok],rx[ref_ok],v))
    if model is None:
        return
    correction, target = model
    # 按覆盖率和实际提亮幅度衰减，保留深色墨线、纯灰点和高彩度笔触。
    gain = np.clip((w[y,x]-.06)/.78, 0., 1.) * np.clip((lift-1.)/10., 0., 1.)
    gain *= np.clip((lum-24.)/38., 0., 1.) * np.clip((24.-saturation.astype(float))/6., 0., 1.)
    gain *= saturation > 0
    adjustment = correction[lum] * gain[:,None]
    # 只接受使该点更接近本地纸色的变化，避免在原本正常的部分造成反向偏色。
    trial = _encode(lum, diff-adjustment, rgb)
    new = _diff(trial)
    improve = np.sum((diff-target[lum])**2, axis=1) - np.sum((new-target[lum])**2, axis=1)
    keep = improve > .01
    if keep.any():
        result[sl][y[keep],x[keep]] = trial[keep]
        report['chroma_pixels'] = int(keep.sum())
