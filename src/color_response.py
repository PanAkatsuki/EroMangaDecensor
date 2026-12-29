"""全彩深色遮罩的亮度、色差和边缘测量。全部参考来自当前框的原图。"""
from dataclasses import dataclass
import numpy as np
import cv2


def luma(rgb):
    return rgb[..., 0]*.299 + rgb[..., 1]*.587 + rgb[..., 2]*.114


def _pairs(raw, contour):
    # 远离缩放产生的亮边和暗边。切向短段独立采样，淘汰跨线条的强变化段。
    samples = []
    for side in contour.sides:
        if side.length < 9:
            continue
        rgb = raw[side.y, side.x]
        z, t = side.d, side.t
        for start in np.arange(2, side.length-4, 4):
            ok = (t >= start) & (t < start+4) & (side.end > 1.8)
            outside = rgb[ok & (z <= -2.) & (z >= -4.5)]
            inside = rgb[ok & (z >= 2.65) & (z < 5.25)]
            if min(len(outside), len(inside)) < 6:
                continue
            a, b = np.median(outside, axis=0), np.median(inside, axis=0)
            if np.median(abs(outside-a)) <= 6. and np.median(abs(inside-b)) <= 3.5:
                samples.append((a, b))
    return np.asarray(samples)


@dataclass
class Response:
    gain: float
    bias: float
    red: float
    blue: float
    count: int

    def decode(self, rgb):
        # 原图中微小量化误差在低透光率下会被成倍放大，低反差处先做保边去噪。
        low = cv2.bilateralFilter(rgb, 5, 7., 1.05)
        lum = luma(.38*rgb + .62*low)
        tone = self.gain*lum + self.bias*np.clip(lum/max(4., self.bias*.20), 0., 1.)
        # 保留中性高光和墨线。两个色差通道独立拟合，绿色由亮度约束求得。
        chroma = .18*rgb + .82*low
        y = luma(chroma)
        r = (chroma[..., 0]-y)*self.red
        b = (chroma[..., 2]-y)*self.blue
        delta = np.stack([r, (-.299*r-.114*b)/.587, b], axis=-1)
        return np.clip(tone[..., None] + delta, 0., 255.).astype('f')


def calibrate(raw, contour, alpha):
    if alpha < .50:
        return None
    pairs = _pairs(raw, contour)
    if len(pairs) < 6:
        return None
    bg, fg = pairs[:, 0].astype(float), pairs[:, 1].astype(float)
    y, x = luma(bg), luma(fg)
    attenuation = x/np.maximum(y, 1.)
    valid = (y > 60.) & (x > 6.) & (attenuation < .54)
    if valid.sum() < 6:
        return None
    tr = np.median(attenuation[valid])
    valid &= abs(attenuation-tr) < .075
    # 真实黑色透明叠层的色差与亮度按相同比例缩小，应沿用直接反算。
    outer = (bg-y[:, None])[:, (0, 2)]
    inner = (fg-x[:, None])[:, (0, 2)]
    saturation = np.linalg.norm(inner, axis=1)
    consistent = np.sum(outer*inner, axis=1) > .80*saturation*np.linalg.norm(outer, axis=1)
    usable = valid & consistent & (saturation > 5.)
    if usable.sum() < max(5, .45*valid.sum()):
        return None
    gain_c = np.sum(outer*inner, axis=1)/np.maximum(saturation**2, 1.)
    median_c = np.median(gain_c[usable])
    if not (.65 < median_c < .81/tr):
        return None
    usable &= abs(gain_c-median_c) < .56*median_c
    if usable.sum() < 5:
        return None
    gains = []
    for a, b in zip(outer.T, inner.T):
        good = usable & (abs(b) > 4.) & (a*b > 0.)
        value = np.median(a[good]/b[good]) if good.sum() >= 4 else median_c
        gains.append(float(np.clip(value, .65*median_c, 1.45*median_c)))
    # 底色跨度小的框用透光率及色差增益约束斜率。跨色块突变的样本降低权重。
    x, y = x[valid], y[valid]
    prior = np.sqrt(median_c/tr)
    slope = prior
    for _ in range(4):
        bias = np.median(y-slope*x)
        weight = 1./(1.+((y-slope*x-bias)/10.)**2)
        xc = x-np.average(x, weights=weight)
        yc = y-np.average(y, weights=weight)
        reg = 30.*weight.sum()
        slope = np.clip(((weight*xc) @ yc + reg*prior)/((weight*xc) @ xc + reg), .70*prior, 1./tr)
    bias = np.median(y-slope*x)
    if np.median(abs(y-slope*x-bias)) > 14.:
        return None
    return Response(float(slope), float(bias), *gains, int(usable.sum()))


def _ring_profile(y, contour, fits):
    """拟合相对边界的亮度变化。只有内侧下冲与外侧过冲同时出现才启用。"""
    samples = []
    for s, (shift, _) in zip(contour.sides, fits):
        if s.length < 10:
            continue
        z = s.d - shift
        v = y[s.y, s.x]
        for j in np.unique(s.t.astype(int)//7):
            sel = (s.t >= j*7) & (s.t < j*7+7) & (s.end > 2.)
            a = v[sel & (z < -2.1) & (z > -4.8)]
            b = v[sel & (z > 2.7) & (z < 5.4)]
            if min(len(a), len(b)) < 5:
                continue
            high, low = np.median(a), np.median(b)
            if high < 80 or high-low < 35 or np.median(abs(a-high)) > 18 or np.median(abs(b-low)) > 8:
                continue
            samples.append((z[sel], (high-v[sel])/(high-low)))
    if len(samples) < 5:
        return None
    dist, signal = (np.concatenate(values) for values in zip(*samples))
    stops = np.arange(-2.5, 3., .125)
    values = np.array([np.median(signal[ok]) if (ok := abs(dist-d) < .115).sum() >= 3
                       else np.nan for d in stops])
    reliable = np.isfinite(values)
    if reliable.sum() < 5 or not np.any(reliable & (stops < -1.)) or not np.any(reliable & (stops > 1.)):
        return None
    curve = np.interp(stops, stops[reliable], values[reliable])
    curve = np.convolve(np.pad(curve, 1, mode='edge'), [.2, .6, .2], mode='valid')
    # 水平和垂直边只有少数几层采样，峰值常落在两层之间。
    if reliable.sum() < 16:
        if curve[stops > .3].max() < 1.035 or curve[stops < -.3].min() > -.035:
            return None
    elif (np.median(curve[(stops >= .5) & (stops <= 1.35)]) < 1.055 or
          np.median(curve[(stops >= -1.3) & (stops <= -.55)]) > -.035):
        return None
    return stops, np.clip(curve, -.25, 1.24)


def _decode_edge(rgb, q, response, scale):
    y = luma(rgb)
    transmission = 1.-q+q/response.gain
    light = (y+q*(response.bias/response.gain))/np.maximum(.12, transmission)
    red = (rgb[:, 0]-y)/np.maximum(.25, 1.-q+q/response.red)
    blue = (rgb[:, 2]-y)/np.maximum(.25, 1.-q+q/response.blue)
    chroma = np.stack([red, (-.299*red-.114*blue)/.587, blue], axis=-1)
    guide = np.clip(light[:, None]+chroma, 0., 255.)
    guide *= 1.+(scale-1.)*np.clip(q[:, None], 0., 1.)
    return guide, light, transmission


def _bridge(raw, base, depth, contour, fits, profile, response, scale):
    # 在可靠的框内、框外之间估计很窄的低透光带。对线条仍有反差的地方，
    # 用测得的边缘响应反算细节。暗部已经截断的地方优先保持两侧颜色连续。
    z = depth.copy()
    for s, (shift, _) in zip(contour.sides, fits):
        z[s.y, s.x] -= shift
    outside = -2.3
    inside = 2.65
    band = (z > outside) & (z < inside)
    yy, xx = np.nonzero(band)
    d = z[yy, xx]
    q = np.interp(d, *profile).astype('f')
    rgb = raw[yy, xx]
    guide, light, transmission = _decode_edge(rgb, q, response, scale)
    # 采用四周可靠像素作为固定边界，避免将整条黑边或白边反算成新的轮廓。
    result = base.copy()
    fraction = np.clip((d-outside)/(inside-outside), 0., 1.)
    result[yy, xx] = guide
    h, w = z.shape
    up, down = np.maximum(0, yy-1), np.minimum(h-1, yy+1)
    left, right = np.maximum(0, xx-1), np.minimum(w-1, xx+1)
    for _ in range(24):
        value = (result[up, xx]+result[down, xx]+result[yy, left]+result[yy, right])*.25
        result[yy, xx] = value
    target = result[yy, xx]
    delta = guide-target
    # 颜色曲线斜率最大处的一点点定位误差会被放大，避免把它当作线条。
    steep = np.interp(d, profile[0], np.abs(np.gradient(profile[1], profile[0])))
    confidence = np.clip(1.-.90*steep, 0., 1.)*np.clip((transmission-.16)/.65, 0., 1.)
    confidence *= np.clip((255.-rgb.max(axis=1))/26., .05, 1.)
    confidence = np.maximum(confidence, np.clip((abs(fraction-.5)-.39)*8., 0., 1.))
    # 从两侧可靠底色判断暗笔画。沿真正笔画保留高反差信号，暗边区仍以两侧估计为主。
    stroke = np.clip((luma(target)-light-15.)/35., 0., 1.) * np.clip((transmission-.15)/.36, 0., 1.)
    stroke *= np.clip(1.35-.43*steep, .45, 1.)
    confidence = np.maximum(confidence, .92*stroke)
    anchor = target + np.clip(delta, -110., 65.)*confidence[:, None]
    result[yy, xx] = anchor
    # 向信号被截断的窄带内继续传递两边的线条。
    for _ in range(6):
        value = (result[up, xx]+result[down, xx]+result[yy, left]+result[yy, right])*.25
        result[yy, xx] = value + confidence[:, None]*(anchor-value)
    return result, np.clip((z-outside)/1.8, 0., 1.)


def restore(raw, depth, contour, mask, report, alpha, manual):
    response = calibrate(raw, contour, alpha)
    if response is None:
        return None
    scale = 1. if manual is None else (1.-alpha)/max(.05, 1.-manual)
    core = response.decode(raw)*scale
    result = raw + mask[..., None]*(core-raw)
    write = mask
    report.update(color_response_samples=response.count,
                  color_response_gains=[round(v, 4) for v in (response.gain, response.red, response.blue)],
                  color_response_bias=round(response.bias, 3))
    fits = report['color_fits']
    profile = _ring_profile(luma(raw), contour, fits)
    if profile is not None:
        result, write = _bridge(raw, result, depth, contour, fits, profile, response, scale)
        report['color_ringing'] = True
    else:
        # 正常柔边按有效覆盖率反算，避免将部分覆盖的像素当成完整遮罩。
        edge = (mask > .001) & (mask < .995)
        if edge.any():
            result[edge] = _decode_edge(raw[edge], mask[edge], response, scale)[0]
    return result, write
