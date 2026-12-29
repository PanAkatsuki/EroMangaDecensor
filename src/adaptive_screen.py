"""试验性二维网点滤波。以像素为坐标，频率单位为每像素周数。"""
from dataclasses import dataclass
from functools import lru_cache
import math
import cv2
import numpy as np


@dataclass(frozen=True)
class Lattice:
    # 互不共线的两个谱峰。保留方向和频率，不能用显示周期反推滤波器。
    waves: tuple
    votes: int
    windows: int

    @property
    def period(self):
        # 和旧版对角网点的轴向间距比较。旋转方格换算为等效 45° 间距。
        return math.sqrt(2) / np.mean(np.linalg.norm(self.waves, axis=1))

    def summary(self):
        return dict(screen_frequency_xy=[[round(v, 7) for v in f] for f in self.waves],
                    screen_votes=self.votes, screen_windows=self.windows)


def _offset(a, b, c):
    # 对数功率在谱峰顶端的抛物线插值。
    u, v, w = np.log(np.maximum([a, b, c], 1e-18))
    return float(np.clip(.5*(u-w)/min(u+w-2*v, -1e-12), -.5, .5))


@lru_cache(maxsize=6)
def _grid(n):
    window = np.outer(np.hanning(n), np.hanning(n))
    f = np.fft.fftshift(np.fft.fftfreq(2*n))
    x, y = np.meshgrid(f, f)
    # 让接近水平或竖直的网格在跨轴时也能投票。共轭峰只计一份。
    band = np.hypot(x, y) >= max(.095, 3.8/n)
    valid = band & (np.maximum(abs(x), abs(y)) <= (n-2)/(2*n))
    diagonal = valid & (np.minimum(abs(x), abs(y)) > 1.6/n)
    axial = valid & (np.minimum(abs(x), abs(y)) < 2.8/n)
    pairs = ((diagonal & (x>0) & (y>0), diagonal & (x>0) & (y<0)),
             (axial & (x>abs(y)), axial & (y>abs(x))))
    return window, band, pairs


def _vote(tile):
    n = tile.shape[0]
    window, band, pairs = _grid(n)
    if tile.std() < .75:
        return None
    power = np.fft.fftshift(abs(np.fft.fft2(tile*window, s=(2*n, 2*n)))**2)
    total = .5*power[band].sum()
    for quarters in pairs:
        vote = _peaks(power, total, quarters, n)
        if vote is not None:
            return vote


def _peaks(power, total, quarters, n):
    waves, scores = [], []
    for quarter in quarters:
        y, x = np.unravel_index(np.argmax(np.where(quarter, power, 0)), power.shape)
        v = power[y, x]
        if v < .0035*total or total <= 0 or not quarter[y, x]:
            return None
        if v < power[y-1:y+2, x-1:x+2].max():
            return None
        fx = (x-n + _offset(*power[y, x-1:x+2]))/(2*n)
        fy = (y-n + _offset(*power[y-1:y+2, x]))/(2*n)
        waves.append((fx, fy))
        scores.append(v/total)
    a, b = np.asarray(waves)
    la, lb = np.linalg.norm(waves, axis=1)
    # 单向排线、色块转角、压缩噪点都不应单独触发网点滤波。
    if abs(a @ b) > .07*la*lb or min(la, lb) < .93*max(la, lb):
        return None
    # 统一接近坐标轴的共轭峰方向和次序，避免刚好位于分区交界的投票被拆开。
    if min(abs(a).min(),abs(b).min()) < 2.2/n:
        if abs(a[0])<abs(b[0]):a,b=b,a
        waves = [a*np.sign(a[0]), b*np.sign(b[1])]
    return waves, math.sqrt(scores[0]*scores[1])


def detect(data, dist=None, *, weak=None, proposals=None):
    """在局部窗口投票。多个周期势均力敌、或框内没有同频信号时保留平涂。"""
    n = min(48, *data.shape)
    if n < 24:
        return None
    src = np.ascontiguousarray(data, dtype=np.float32)
    hp = src - cv2.GaussianBlur(src, (0, 0), 1.25)
    def starts(length):
        return np.unique(np.linspace(0, length-n, 5, dtype=int))
    rows, cols = starts(src.shape[0]), starts(src.shape[1])
    count = len(rows)*len(cols)
    votes = []
    for y in rows:
        for x in cols:
            vote = _vote(hp[y:y+n, x:x+n])
            if vote is not None:
                votes.append(vote)
    if not votes:
        return None
    waves = np.array([v[0] for v in votes])
    scores = np.array([v[1] for v in votes])
    # 同时约束两支谱峰。中位数抵抗跨过边界的窗口产生的偏移。
    close = np.max(abs(waves[:, None]-waves[None, :]), axis=(2, 3)) < .52/n
    group = close[np.argmax(close @ scores)]
    short = group.sum() < min(count, max(3, math.ceil(.16*count)))
    if short and (weak is None or dist is None or group.sum()<2):
        return None
    if scores[group].sum() < .58*scores.sum() or scores[group].mean() < .005:
        return None
    center = np.median(waves[group], axis=0)
    fit = Lattice(tuple(tuple(map(float, v)) for v in center), int(group.sum()), count)
    # A proposal is not evidence of a grid inside the box. Retain only
    # its frequency for an independent phase test on a narrow interior.
    if proposals is not None:
        proposals.append(fit)
    if dist is not None:
        # 仅框外有网点时不把纹理带进框内。使用未反算的信号独立验证。
        inner = dist > max(1.5, .55*fit.period)
        if inner.sum() < 16:
            return None
        signal, _, _ = _components(hp, fit)
        power = _blur(hp*hp, fit.period)
        proven = inner & (signal > np.maximum(.75, .18*power))
        if proven.sum() < max(12, .055*inner.sum()):
            return None
    if short:
        from page_screen import coherent_inside
        if coherent_inside(hp,dist,fit):
            weak.append(fit)
        return None
    return fit


@lru_cache(maxsize=48)
def _kernels(waves):
    """局部加权最小二乘。线性灰度坡度和两支任意相位的网点在中心处原样通过。"""
    a, b = np.asarray(waves)
    period = math.sqrt(2) / np.mean(np.linalg.norm(waves, axis=1))
    # 高密度网点也要给约十个待估系数留出足够样本，避免把随机噪声拟合成谐波。
    # 二维高斯权的等效样本数约为 4πσ²，最小窗口取约 120 个有效样本。
    sigma = max(math.sqrt(120/(4*math.pi)), .68*period)
    r = math.ceil(2.6*sigma)
    y, x = np.mgrid[-r:r+1, -r:r+1]
    weight = np.exp(-.5*(x*x+y*y)/sigma**2)
    design = [np.ones_like(x), x/sigma, y/sigma]
    # 把可以分辨的低次谐波也纳入拟合，保护非正弦网点的形状。
    freqs = [a, b]
    def gap(v):
        return np.linalg.norm(v-np.rint(v))
    for f in (a+b, a-b, 2*a, 2*b):
        if min(gap(f), gap(2*f)) < .55/sigma:
            continue
        if all(min(gap(f-g), gap(f+g)) > .55/sigma for g in freqs):
            freqs.append(f)
    for fx, fy in freqs:
        angle = 2*np.pi*(fx*x + fy*y)
        design.extend((np.cos(angle), np.sin(angle)))
    basis = np.array(design).reshape(len(design), -1)
    wt = basis*weight.ravel()
    filters = np.linalg.solve(wt @ basis.T, wt)
    center = filters[0] + filters[3::2].sum(axis=0)
    # 白噪声通过残差滤波器后的标准差倍率。
    residual = -center.copy()
    residual[residual.size//2] += 1.
    kernels = np.vstack([filters[3:7], center]).reshape(-1, *weight.shape)
    return kernels.astype('f'), float(np.linalg.norm(residual))


def _blur(data, period):
    return cv2.GaussianBlur(data, (0, 0), max(1.45, .58*period))


def _components(src, fit):
    kernels, noise_factor = _kernels(fit.waves)
    a, b, c, d, target = (cv2.filter2D(src, -1, k) for k in kernels)
    # 弱的一支决定置信度。单条笔画或单向斜线不足以成为纹理依据。
    signal = np.minimum(a*a+b*b, c*c+d*d)
    return signal, target, noise_factor


def _deviation(sample, factor):
    return float(np.median(abs(sample-np.median(sample)))/(.67449*factor))


def _noise_stats(data, mask, fit, report):
    """测量网点残差。测量本身不改变像素，供预降噪和深色笔画处理共用。"""
    src = np.ascontiguousarray(data, dtype=np.float32)
    signal, prediction, factor = _components(src, fit)
    diff = prediction-src
    scatter = _blur(diff*diff, fit.period)
    coherent = signal > np.maximum(2., .65*scatter)
    reliable = (mask > .94) & coherent
    if report is not None:
        report.update(screen_noise=0., screen_reference_noise=None, screen_filtered_pixels=0)
    if reliable.sum() < 16:
        return None
    # 不用相邻整数位移之差估噪。中位绝对偏差对少量实线更稳健。
    noise = _deviation(diff[reliable], factor)
    if report is not None:
        report['screen_noise'] = round(noise, 3)
    return src, signal, factor, diff, scatter, coherent, reliable, noise


def measure_noise(data, mask, fit, report):
    _noise_stats(data, mask, fit, report)


def filter_tone(data, mask, fit, report=None):
    """只在有网点且残差像噪声时收缩残差。没有可信信号时完全保留输入。"""
    stats = _noise_stats(data, mask, fit, report)
    if stats is None:
        return data
    src, signal, factor, diff, scatter, coherent, reliable, noise = stats
    # 圆点或硬边网点有未建模的高次谐波。将邻近同频网点的残差视作纹理底噪，
    # 只抑制框内额外的方差。排除跨越边界的窗口和对比度相差很大的参考区。
    radius = int(math.ceil(fit.period))
    gap = cv2.distanceTransform((mask<=0).astype('uint8'), cv2.DIST_L2, 3)
    level = np.median(signal[reliable])
    reference = coherent & (gap>radius) & (gap<radius+18)
    reference &= (signal>level*.3) & (signal<level*3.3)
    floor = .85
    if reference.sum()>=48:
        outside = _deviation(diff[reference], factor)
        # 框外残差中和高次谐波同相的部分代表真实细节。压缩噪声通常不锁定相位。
        floor = max(floor, outside*_locked_fraction(diff, reference, fit))
        if report is not None:
            report['screen_reference_noise'] = round(outside, 3)
    if noise <= floor:
        return data
    # 不按不透明度分档。局部非周期能量显著超过估计噪声时保护笔画和突变。
    sigma = min(noise, 22.)*factor
    confidence = np.clip((signal/(scatter+2.)-.42)/1.8, 0., 1.)
    stable = 1./(1.+(scatter/(4.*sigma*sigma+1.))**3)
    protect = 1./(1.+(diff/(3.8*sigma+1.))**6)
    gain = min(.94, 1.-(floor/noise)**2)*confidence*stable*protect
    gain *= np.clip((src-25.)/38., 0., 1.)*np.clip((254.-src)/10., 0., 1.)
    corrected = data + mask*gain*np.clip(diff, -2.8*sigma, 2.8*sigma)
    if report is not None:
        report['screen_filtered_pixels'] = int(np.count_nonzero(np.rint(data) != np.rint(corrected)))
    return corrected


def _locked_fraction(diff, reference, fit):
    """用框外同相谐波的解释度区分真实的网点形状和随机误差。"""
    y, x = np.nonzero(reference)
    stride = max(1, math.ceil(len(y)/2048))
    y, x = y[::stride], x[::stride]
    values = diff[y,x].astype(float)
    values -= np.median(values)
    clip = 4.*np.median(abs(values))
    if clip < 1e-5:
        return 1.
    values = np.clip(values, -clip, clip)
    # 在较少样本上拟合很多项会高估解释度，此时保守地保留原纹理。
    if len(values)<160:
        return 1.
    basis = []
    a, b = np.asarray(fit.waves)
    for i in range(5):
        for j in range(-4,5):
            if (i==0 and j<=0) or not 2 <= i*i+j*j <= 16:
                continue
            fx, fy = i*a + j*b
            phase = 2*np.pi*(fx*x+fy*y)
            basis.extend((np.cos(phase),np.sin(phase)))
    h = np.asarray(basis)
    coef = np.linalg.solve(h@h.T + np.eye(len(h))*len(values)*.005, h@values)
    ratio = np.sum((values-coef@h)**2)/max(1e-8,values@values)
    return float(np.clip((1.-ratio)*2., .2, 1.))
