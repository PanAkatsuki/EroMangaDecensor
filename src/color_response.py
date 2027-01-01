"""全彩深色遮罩的亮度、色差和边缘测量。全部参考来自当前框的原图。"""
from dataclasses import dataclass
import numpy as np
import cv2
import pixel_trace as audit
from color_samples import luma, windows


def _pairs(raw, contour):
    # 远离缩放产生的亮边和暗边。切向短段独立采样，淘汰跨线条的强变化段。
    samples = []
    for side in contour.sides:
        if side.length < 9:
            continue
        rgb = raw[side.y, side.x]
        for _, sl in windows(side, 4., start=2., tail=4.):
            z = side.d[sl]
            ok = side.end[sl] > 1.8
            outside = rgb[sl][ok & (z <= -2.) & (z >= -4.5)]
            inside = rgb[sl][ok & (z >= 2.65) & (z < 5.25)]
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


def _anchors(raw,core,contour,depth):
    samples=[]
    for side in contour.sides:
        if side.length<12:
            continue
        pos=side.y,side.x
        v=raw[pos]
        u=core[pos]
        distances=depth[pos]
        for _,sl in windows(side,4.,start=2.,tail=5.):
            ok=side.end[sl]>1.7
            z=distances[sl]
            outside=ok&(z< -2.6)&(z> -5.7)
            inside=ok&(z>2.8)&(z<5.7)
            if min(outside.sum(),inside.sum())<6:
                continue
            bg,fg=v[sl][outside],v[sl][inside]
            color=np.median(bg,axis=0)
            tone=np.median(fg,axis=0)
            if np.median(abs(bg-color))>9. or np.median(abs(fg-tone))>5.:
                continue
            error=color-np.median(u[sl][inside],axis=0)
            if abs(error).max()>66. or luma(color)<26. or luma(tone)<4.5:
                continue
            samples.append((*tone,side.x[sl][inside].mean(),side.y[sl][inside].mean(),*error))
    # Bound both the pairwise consistency matrix and tiled pixel queries.
    if len(samples)>192:
        samples=[samples[k] for k in np.linspace(0,len(samples)-1,192,dtype=int)]
    return np.array(samples,dtype='f')


def _local(raw,core,contour,z,report):
    a=_anchors(raw,core,contour,z)
    audit.facts(rgb_anchors=len(a))
    if len(a)<7:
        return core
    # Local residual by observed colour and spatial proximity. Reject
    # isolated colour jumps in either direction along a boundary.
    e=a[:,5:]
    factors=np.array([17.,13.,13.,26.,26.],dtype='f')
    coords=a[:,:5]/factors
    norms=np.sum(coords*coords,axis=1)
    def distance(u):
        return np.maximum(0.,np.sum(u*u,axis=1)[:,None]+norms-2.*(u@coords.T))
    w=np.exp(-.5*distance(coords))
    diff=np.mean((e[:,None]-e[None,:])**2,axis=2)
    agree=(w/(1.+diff/225.)).sum(axis=1)-1.
    trust=np.clip(agree/1.9,0.,1.)**2
    trust/=1.+np.mean(e*e,axis=1)/1600.
    if (trust>.12).sum()<5:
        return core
    report['color_local_samples']=int((trust>.12).sum())
    lo=cv2.bilateralFilter(raw,5,9.,1.2)
    out=core.copy()
    y,x=np.nonzero(z>1.5)
    u=np.column_stack([lo[y,x],x,y]).astype('f')/factors
    for start in range(0,len(x),1024):
        sl=slice(start,start+1024)
        weight=np.exp(-.5*distance(u[sl]))*trust
        offset=(weight@e)/(weight.sum(axis=1,keepdims=True)+.5)
        offset*=np.clip((luma(lo[y[sl],x[sl]])-4.)/7.,0.,1.)[:,None]
        out[y[sl],x[sl]]+=np.clip(offset,-34.,34.)
    return np.clip(out,0.,255.)


def _ring_profile(y, contour, fits):
    """分别识别双侧振铃、轻微亮暗带。正常柔边仍按实际覆盖率反算。"""
    samples = []
    for s, (shift, _) in zip(contour.sides, fits):
        if s.length < 10:
            continue
        values = y[s.y, s.x]
        for _, sl in windows(s, 7.):
            z = s.d[sl] - shift
            v = values[sl]
            sel = s.end[sl] > 2.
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
    if reliable.sum() < 16:
        ringing = curve[stops > .3].max() >= 1.035 and curve[stops < -.3].min() <= -.035
    else:
        ringing = (np.median(curve[(stops >= .5) & (stops <= 1.35)]) >= 1.055 and
                   np.median(curve[(stops >= -1.3) & (stops <= -.55)]) <= -.035)
    if not ringing:
        # Mild shoulders or offsets need not form a strong overshoot pair.
        use = abs(dist)<2.
        if use.sum()<90 or reliable.sum()<18:
            return None
        error = abs(signal[use]-np.interp(dist[use],stops,curve))
        if np.median(error)<.025 and curve.min()>-.02 and curve.max()<1.02:
            return None
        if curve[stops<=-1.5].max()>.22 or curve[stops>=1.5].min()<.78:
            return None
    return (stops, np.clip(curve, -.25, 1.24)), ringing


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


def _crossing_detail(result, z, yy, xx, guide, transmission):
    """Transfer only the missing tangential contrast within the corrected seam."""
    if not yy.size:
        return
    height, width = z.shape
    joined = result[yy, xx]
    d = z[yy, xx]
    # The gradient of signed distance points into the mask. Its length
    # departs from one at vertices and where opposite sides meet.
    nx = cv2.Sobel(z, cv2.CV_32F, 1, 0, scale=.125)[yy, xx]
    ny = cv2.Sobel(z, cv2.CV_32F, 0, 1, scale=.125)[yy, xx]
    regular = np.clip(1.3-3.*abs(nx*nx+ny*ny-1.), 0., 1.)

    # Filter both signals along the same contour. Weight the actual depth
    # after rounding, so a parallel dark or light band largely cancels out.
    index = np.full(z.shape, -1, np.int32)
    index[yy, xx] = np.arange(yy.size)
    signals = np.column_stack([guide, joined])
    total = np.ones(yy.size, dtype='f')
    sums = signals.copy()
    for k in range(-5, 6):
        if not k:
            continue
        x = xx + np.rint(k*ny).astype(int)
        y = yy - np.rint(k*nx).astype(int)
        valid = (x>=0)&(x<width)&(y>=0)&(y<height)
        j = index[y.clip(0,height-1), x.clip(0,width-1)]
        valid &= j>=0
        j = j[valid]
        weight = np.exp(-.5*((k/3.2)**2+((d[j]-d[valid])/.38)**2))
        sums[valid] += signals[j]*weight[:, None]
        total[valid] += weight
    source, current = np.split(signals-sums/total[:, None], 2, axis=1)

    # Both reference strips must be accessible. Do not sample across a
    # corner, a clipped page edge or an adjacent side of a thin polygon.
    def support(depth):
        x = xx + nx*(depth-d)
        y = yy + ny*(depth-d)
        samples = []
        valid = np.ones(yy.size, bool)
        for t in (-3., -1.5, 0., 1.5, 3.):
            i = np.rint(x+t*ny).astype(int)
            j = np.rint(y-t*nx).astype(int)
            valid &= (i>=0)&(i<width)&(j>=0)&(j<height)
            i = i.clip(0, width-1)
            j = j.clip(0, height-1)
            valid &= abs(z[j,i]-depth)<1.1
            samples.append(result[j,i])
        return np.mean(np.std(samples, axis=0), axis=1), valid

    outer, ok_out = support(-3.7)
    inner, ok_in = support(3.9)
    contrast = .5*(outer+inner)
    evidence = regular * (ok_out & ok_in) * np.clip((contrast-3.)/6., 0., 1.)
    a, b = luma(source), luma(current)
    strength = np.maximum(abs(a), .75*np.mean(abs(source), axis=1))
    agreement = np.clip((.6*a*b+.4*np.mean(source*current, axis=1)-1.)/35., 0., 1.)
    gain = np.clip((strength-1.5)/8., 0., 1.)*(.12+.88*agreement)*evidence
    gain *= np.clip((transmission-.105)/.19, 0., 1.)
    gain *= np.clip((2.55-abs(d-.175))/.85, 0., 1.)
    # Keep existing sharp strokes, cap chroma and taper toward both margins.
    diff = source-current
    light = luma(diff)[:, None]
    diff = light+np.clip(diff-light, -16., 16.)*.72
    gain *= np.where((a-b)*a>0., 1., .08)
    change = np.clip(diff, -52., 52.)*(1.08*gain[:, None])
    limit = (contrast+15.)[:, None]
    result[yy,xx] = np.clip(joined+np.clip(change, -limit, limit), 0., 255.)


def _bridge(raw, base, z, profile, response, scale, ringing, screen):
    # 在可靠的框内、框外之间估计很窄的低透光带。对线条仍有反差的地方，
    # 用测得的边缘响应反算细节。暗部已经截断的地方优先保持两侧颜色连续。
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
    if not ringing:
        confidence *= .32
    confidence = np.maximum(confidence, np.clip((abs(fraction-.5)-.39)*8., 0., 1.))
    # 从两侧可靠底色判断暗笔画。沿真正笔画保留高反差信号，暗边区仍以两侧估计为主。
    stroke = np.clip((luma(target)-light-15.)/35., 0., 1.) * np.clip((transmission-.15)/.36, 0., 1.)
    stroke *= np.clip(1.35-.43*steep, .45, 1.)
    if not ringing:
        stroke *= np.clip((luma(target)-light-18.)/32.,0.,1.)
    confidence = np.maximum(confidence, .92*stroke)
    anchor = target + np.clip(delta, -110., 65.)*confidence[:, None]
    result[yy, xx] = anchor
    # 向信号被截断的窄带内继续传递两边的线条。
    for _ in range(6):
        value = (result[up, xx]+result[down, xx]+result[yy, left]+result[yy, right])*.25
        result[yy, xx] = value + confidence[:, None]*(anchor-value)
    audit.color_step('rgb_join',result)
    if screen:
        v = result[yy,xx]
        detail = luma(guide)-luma(v)
        detail *= .88*np.clip((transmission-.08)/.25,0.,1.)
        result[yy,xx] = np.clip(v+detail[:,None],0.,255.)
        audit.color_step('rgb_screen',result)
    _crossing_detail(result, z, yy, xx, guide, transmission)
    audit.color_step('rgb_detail',result)
    return result, np.clip((z-outside)/1.8, 0., 1.)


def restore(raw, depth, contour, mask, report, alpha, manual, *, fits=None, screen=None):
    audit.record('rgb_calibrate')
    response = calibrate(raw, contour, alpha)
    if response is None:
        return None
    scale = 1. if manual is None else (1.-alpha)/max(.05, 1.-manual)
    # The original seven-argument helper supplied these in the report.
    if fits is None:
        fits = report['color_fits']
    if screen is None:
        screen = bool(report.get('period_px'))
    z = depth.copy()
    for s, (shift, _) in zip(contour.sides, fits):
        z[s.y, s.x] -= shift
    decoded = response.decode(raw)
    if audit.active():
        audit.color_step('rgb_response',raw+mask[...,None]*(decoded*scale-raw))
    core = _local(raw,decoded,contour,z,report)
    result = raw + mask[..., None]*(core*scale-raw)
    if core is not decoded:
        audit.color_step('rgb_local',result)
    write = mask
    report.update(color_response_samples=response.count,
                  color_response_gains=[round(v, 4) for v in (response.gain, response.red, response.blue)],
                  color_response_bias=round(response.bias, 3))
    edge_fit = _ring_profile(luma(raw), contour, fits)
    if edge_fit is not None:
        profile,ringing = edge_fit
        result, write = _bridge(raw, result, z, profile, response, scale, ringing, screen)
        report['color_ringing' if ringing else 'color_seam'] = True
    else:
        # 正常柔边按有效覆盖率反算，避免将部分覆盖的像素当成完整遮罩。
        edge = (mask > .001) & (mask < .995)
        if edge.any():
            result[edge] = _decode_edge(raw[edge], mask[edge], response, scale)[0]
            audit.color_step('rgb_partial',result)
    return result, write
