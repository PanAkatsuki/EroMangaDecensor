"""局部样本与透光率估计。只在用户点图后，对该点附近的连通区域拟合边缘。"""
from dataclasses import dataclass
from fragments import edge_hits


import numpy as np
from PIL import Image, ImageFilter


def grow(mask, radius):
    src = Image.fromarray(mask.astype(np.uint8) * 255)
    return np.asarray(src.filter(ImageFilter.BoxBlur(radius))) > 0


def ramp(a, lo, hi):
    z = np.clip((a-lo)/(hi-lo), 0., 1.)
    return z*z*(3-2*z)


def blur(g, n=1):
    w = 2*n+1
    b = np.pad(g.astype(float), n, mode='edge')
    b = np.pad(b, ((1, 0), (1, 0))).cumsum(1).cumsum(0)
    return (b[w:, w:] + b[:-w, :-w] - b[:-w, w:] - b[w:, :-w]) / (w*w)


# 复用 Clean3 Beta 6.7 中按行程合并连通域的函数。仅依赖 NumPy。
def components(core, minarea, maxarea, point, margin=2):
    """Union adjacent horizontal runs. Each yielded mask has a small local allocation."""
    edges = np.diff(np.pad(core,((0,0),(1,1))),axis=1)
    ys,xs = np.nonzero(edges)
    if not xs.size:return
    y,x,z=ys[::2],xs[::2],xs[1::2]
    idx=np.where(z-x>=2)[0]
    y,x,z=y[idx],x[idx],z[idx]
    n=len(y)
    if not n:return
    stride=core.shape[1]+3
    left=y*stride+x
    right=y*stride+z
    lo=np.searchsorted(right,left-stride)
    hi=np.searchsorted(left,right-stride,side='right')
    parent=np.arange(n)
    # Parallel union by minimum index, path compression after each round.
    links=np.repeat(np.arange(n),hi-lo)
    targets=np.arange(len(links))+np.repeat(lo-(hi-lo).cumsum()+hi-lo,hi-lo)
    while links.size:
        a,b=parent[links],parent[targets]
        valid=a!=b
        if not valid.any():break
        links,targets=a[valid],b[valid]
        np.minimum.at(parent,np.maximum(links,targets),np.minimum(links,targets))
        while True:
            p=parent[parent]
            if np.array_equal(p,parent):break
            parent=p
    area=np.bincount(parent,z-x)
    # 只生成与点击位置相交的区域，绝不枚举整页候选。
    px,py=point
    near=(abs(y-py)<=margin)&(x<=px+margin)&(z>px-margin)
    touched=np.zeros(len(area),bool)
    touched[parent[near]]=True
    valid=touched&(area>=minarea)&(area<=maxarea)
    idx=np.flatnonzero(valid[parent])
    if not len(idx):return
    idx=idx[np.argsort(parent[idx],kind='stable')]
    for indices in np.split(idx,np.flatnonzero(np.diff(parent[idx]))+1):
        a,b,c=x[indices],y[indices],z[indices]
        x0,y0=int(a.min()),int(b[0])
        w,h=int(c.max()-x0),int(b[-1]-y0+1)
        if w*h>maxarea*3 or min(w,h)<3:continue
        local=np.zeros((h,w+1),bool)
        local[b-y0,a-x0]=local[b-y0,c-x0]=1
        yield x0,y0,(np.cumsum(local[:,:-1],axis=1,dtype=np.uint16)&1).astype(bool)


def fit_edge(gray, core, direction):
    """逐列寻找半高交点，用稳健直线拟合排除排线、外轮廓和缺口。"""
    if np.count_nonzero(core.sum(0)>4) < 24:
        return None
    x, z, *_ = edge_hits(gray, core, direction)
    p = core
    if len(x) < 20:
        return None
    slope, bias = np.polyfit(x, z, 1)
    for cap in (3., 1.5, 1., .4, .2):
        wt = 1/(1+((z-slope*x-bias)/cap)**2)
        slope, bias = np.polyfit(x, z, 1, w=wt)
    inlier = abs(z-slope*x-bias) < .48
    if inlier.sum() < max(18, .45*len(x)) or abs(slope) > 1.1:
        return None
    if np.ptp(x[inlier]) < .36*np.ptp(np.where(p)[1]):
        return None
    return float(slope), float(bias)


def cap_distance(depth, along, core):
    """按到长边的距离分组，沿原图暗部取短边，避免把两端拉成矩形。"""
    k = np.maximum(0, np.rint(depth[core]).astype(int))
    z = np.arange(k.max()+1)
    u = np.full(len(z), np.inf)
    np.minimum.at(u, k, along[core])
    ok = np.isfinite(u) & (z >= 2) & (z <= len(z)-3)
    if len(z) < 8 or ok.sum() < 4:
        return None
    line = np.interp(z, z[ok], u[ok])
    slope = np.clip((line[6]-line[2])/4, -.6, .6)
    line[:2] = line[2]+(z[:2]-2)*slope
    slope = np.clip((line[-3]-line[-7])/4, -.6, .6)
    line[-2:] = line[-3]+(z[-2:]-z[-3])*slope
    return along-np.interp(depth, z, line)


def side_levels(g, core, near, distance, reference):
    outside = g[(distance < -2.7) & (distance > -5.5) & near & (g > 153)]
    inside = g[(distance > 3.5) & (distance < 8) & core & (abs(g-reference) < 7)]
    if len(outside) < 16 or len(inside) < 12:
        return None
    bright, dark = float(np.median(outside)), float(np.median(inside))
    if not .18 <= dark/bright <= .44:
        return None
    return bright, dark/bright


def local_tone(g, near, distance, along, level):
    """用外面一条窄带测量平缓渐变，避开墨线和高光。"""
    q = near & (distance < -2.9) & (distance > -6.1) & (abs(g-level) < 12)
    z = np.rint(along[q]).astype(int)
    kernel = np.exp(-.5*(np.arange(-19, 20)/7.)**2)

    def smooth(value):
        bins = np.bincount(z, value, minlength=int(along.max())+2)
        return np.convolve(np.pad(bins, 19), kernel, mode='valid')

    delta = smooth(g[q]-level)/(smooth(np.ones(len(z)))+6)
    return np.interp(along, np.arange(len(delta)), delta)*ramp(distance, 27, 1)


def sample(gray, y, x):
    y = np.clip(y, 0, gray.shape[0]-1.0001)
    x = np.clip(x, 0, gray.shape[1]-1.0001)
    i, j = y.astype(int), x.astype(int)
    f, h = y-i, x-j
    return ((1-f)*((1-h)*gray[i, j]+h*gray[i, j+1])
            + f*((1-h)*gray[i+1, j]+h*gray[i+1, j+1]))


def bridge(mix, mask, g, tone, d, end, ny, nx):
    """仅在边缘窄带检查跨边细线。两侧各取三个点，缺少一侧证据即放弃。"""
    idx = np.where(mask & (abs(d) < 3.25) & (end > 3))
    y, x = idx
    depth = d[idx]
    dy, dx = ny[idx], nx[idx]
    black = np.clip(np.where(mask, tone-mix, tone-g)-10, 0, 140)
    support = np.zeros(len(y))
    for k in np.arange(-.94, .96, .105):
        def at(target):
            off = target-depth
            yy, xx = y+(dy+dx*k)*off, x+(dx-dy*k)*off
            valid = (yy >= 0) & (yy < len(g)-1) & (xx >= 0) & (xx < g.shape[1]-1)
            return sample(black, yy, xx)*valid
        a, b, c, e, f, h = map(at, (-5.3, -4.3, -3.3, 3.3, 4.3, 5.3))
        evidence = np.minimum((a+b+c)/3, (e+f+h)/3)
        evidence = np.minimum(evidence, np.minimum(np.maximum(a, b), np.maximum(f, h)))
        support = np.maximum(support, evidence)
    strength = ramp(support, 18, 54)*ramp(abs(depth), 3.25, 1.25)
    ink = np.maximum(0, tone[idx]-mix[idx])
    correction = np.maximum(0, support*1.22+9-ink)
    density = blur(black > 31., 5)[idx]
    mix[idx] -= correction*strength*.88*ramp(density, .35, .19)


# 针对本次 WebP 样图测得的黑白过渡。大于 1 和小于 0 的部分对应压缩锐化的过冲。
EDGE_DISTANCE = [-3, -2., -1.6, -1.2, -1, -.8, -.6, -.4, -.2, 0, .2, .4,
                 .6, .8, 1., 1.2, 1.4, 1.6, 1.8, 2., 2.5, 3.]
EDGE_COVER = [0, 0, -.02, -.063, -.076, -.058, -.01, .11, .285, .5, .715, .89,
              1, 1.06, 1.076, 1.069, 1.05, 1.027, 1.016, 1.009, 1.002, 1]


def recover(g, mask, d, end, tone, transmission):
    """反算灰阶，平涂、线条和高光分别抑噪。"""
    cover = np.interp(d, EDGE_DISTANCE, EDGE_COVER)
    inv = np.minimum(g/(1-(1-transmission)*cover), 265)
    diff = inv-tone
    rim = ramp(d, -2, -.3)*ramp(d, 3.5, 1.3)
    inner = np.where(mask, np.maximum(0, -diff), 0)
    ink = blur(np.maximum(inner-(13+22*rim), 0), 2)
    light = blur(np.where(mask, np.maximum(diff-11, 0), 0), 2)
    pen = ramp(ink, 1.9, 10)
    bright = ramp(light, 2.2, 8)
    hi = blur(np.where(mask & (d > 2.9), np.maximum(diff-10, 0), 0), 3)
    bright *= 1-ramp(d, 6., 2.)*(1-ramp(hi, .8, 3.0))
    rim = np.maximum(rim, .55*ramp(d, 6, 3))
    line = ramp(-diff, 4+(1-pen)*rim*36, 19+(1-pen)*rim*55)
    line *= 1-(1-pen)*rim*.91
    strength = np.where(diff < 0, line, ramp(diff, 7, 27)*bright)
    strength = np.where((end < 1) & (diff < 0), np.maximum(strength, ramp(-diff, 24, 45)), strength)
    dc = np.clip(blur(inv)-tone, -9, 9)
    pred = tone+dc*.23*(1-rim)*ramp(d, 2, 7)
    mix = np.minimum(pred+(inv-pred)*strength, 255)
    blend = ramp(d, -2.55, -1.)
    mix = np.where((d < 2.5) & (g > 135), g+blend*(mix-g), mix)
    return np.where((end < .25) & (g > 104) & (d > .6), g, mix)


def short_ends(g, core, mask, mix, tone, trans, along, d, width, slope):
    """窄条短端抽样。只有连续多个剖面提供相近的半高位置才延伸到边缘过渡带。"""
    if not (6 <= width < 16 and np.ptp(along[core])>2.3*width):
        return
    norm=np.hypot(1.,slope)
    for sign in (-1,1):
        axis=along*sign
        zone=core&(d>.65)&(g<105)
        if not zone.any():
            continue
        start=np.percentile(axis[zone],.3)
        approx=axis-start
        search=(abs(approx)<2.35)&(d>.25)
        yy,xx=np.where(search)
        if len(xx)<4:
            continue
        exterior=sample(g,yy-sign*3*slope/norm,xx-sign*3/norm)
        interior=sample(g,yy+sign*3*slope/norm,xx+sign*3/norm)
        t=trans[yy,xx]
        good=(exterior>158)&(interior>t*exterior*.66)&(interior<t*exterior*1.3)
        q=g[yy,xx]/np.maximum(100,exterior)
        half=good&(q>t+.04)&(q<.93)
        if half.sum()<max(3,width*.28):
            continue
        inferred=approx[yy,xx]+(q-(1+t)*.5)/(1-t)
        edge=np.median(inferred[half])
        if np.sum(half&(abs(inferred-edge)<.42))<max(3,width*.27):
            continue
        a=approx[yy,xx]-edge
        select=good&(abs(a-.35)<1.1)&(q>.217)
        select|=good&(a>1.4)&(a<1.95)&(q>.235)&(q<.31)
        idx=yy[select],xx[select]
        if not len(idx[0]):
            continue
        target=.66*exterior[select]+.34*tone[idx]
        value=np.maximum(mix[idx],target)
        mix[idx]=np.where(mask[idx],np.minimum(value,target+9),np.maximum(g[idx],target))
        mask[idx]=True


def solve(g, core, connect, sides=None):
    top, bottom = sides or (fit_edge(g, core, 1), fit_edge(g, core, -1))
    if top is None:
        return None
    if bottom is None and core[-1].sum() < 6:
        return None
    if bottom and abs(top[0]-bottom[0]) > .045:
        return None
    y, x = np.indices(g.shape)
    slope, bias = top
    norm = np.hypot(1, slope)
    t = (y-slope*x-bias)/norm
    if bottom:
        h = (bottom[0]*x+bottom[1]-y)/np.hypot(1, bottom[0])
        if np.min((t+h)[core]) < 8:
            return None
    else:
        h = np.full_like(t, np.inf)
    s = (x+slope*y)/norm
    s -= np.floor(s.min())
    d = np.minimum(t, h)
    if (d[core] >= 0).mean() < .9 or np.max(d[core]) < 4:
        return None
    near = grow(core, 5)
    left, right = cap_distance(t, s, core), cap_distance(t, -s, core)
    if left is None or right is None:
        return None
    if not bottom:
        # 在图像下沿截断时，用画布边界限制缺失的一端。
        crop = (len(g)-1-y < 6) & (d < 4)
        if slope > .05:
            right[crop] = np.maximum(right[crop], 1.)
        elif slope < -.05:
            left[crop] = np.maximum(left[crop], 1.)
    end = np.minimum(left, right)
    mask = near & (d >= -2.55) & (end > -1.55) & ((g < 104) | (d < 1.2))
    interior = g[core & (d > 3)]
    if len(interior) < 90:
        return None
    reference = np.median(interior)
    if (abs(interior-reference) < 8).mean() < .42 or np.ptp(interior) < 4:
        return None
    upper = side_levels(g, core, near, t, reference)
    lower = side_levels(g, core, near, h, reference) if bottom else upper
    if upper is None or lower is None or abs(upper[1]-lower[1]) > .06:
        return None
    fraction = np.clip(t/np.maximum(t+h, .01), 0, 1)
    tone = upper[0]*(1-fraction)+lower[0]*fraction
    tone += local_tone(g, near, t, s, upper[0])
    if bottom:
        tone += local_tone(g, near, h, s, lower[0])
    trans = upper[1]*(1-fraction)+lower[1]*fraction
    mix = recover(g, mask, d, end, tone, trans)
    if connect:
        ny = np.where(t < h, 1./norm, -1./norm)
        bridge(mix, mask, g, tone, d, end, ny, -slope*ny)
    # 压缩晕边可落在几何长边外。只在距边 5 像素以内的平坦背景抑制残留。
    pad = grow(core, 7) & (end > 2) & (d < 0) & (d > -5)
    quiet = blur(np.where(d < -1.8, ramp(abs(g-tone), 9, 31), 0), 3)
    blend = ramp(d, -5, -2.3)*ramp(quiet, .13, .025)*ramp(abs(g-tone), 27, 12)
    mix[pad & ~mask] = g[pad & ~mask]
    mix[pad] += blend[pad]*(tone[pad]-mix[pad])
    mask |= pad & (blend > 0)
    if bottom:
        short_ends(g, core, mask, mix, tone, trans, s, d, np.median((t+h)[core]), slope)
    # 亮色缺口若伸入深灰条内部，连同相邻亮边一起保护。否则去晕边会把遮挡压暗。
    foreground=(g>=165)&(d>1.6)&near
    mask &= ~((g>=165)&grow(foreground,6))
    return mix, mask, d, (upper[1], lower[1])



def solve_partial(g, core, connect, sides):
    import fragments
    top, bottom = sides
    if top is None and bottom is None:
        return None
    # 已有可靠双边时不绕开原有的灰度和纹理检查。
    if top and bottom and abs(top[0]-bottom[0]) <= .045:
        return None
    detected = fragments.measure(g, core, top, bottom)
    if detected is None:
        return None
    t, width, sign, slope, exact, base = detected
    near = grow(core, 5)
    anchor = side_levels(g, core, near, t, base)
    if not anchor:
        return None
    bright, ratio = anchor
    if not .20 <= ratio <= .40:
        return None
    close = grow(core, 1)
    strong = exact >= max(13, .28*np.count_nonzero(core.sum(0)>4))
    if not strong:
        width = fragments.refine_width(g, t, width, close, bright, base)
    other = width-t
    d = np.minimum(t, other)
    outer = side_levels(g, core, near, other, base) if strong else None
    if outer is not None and abs(outer[1]-ratio)>.045:
        return None
    # 只在对侧能测到可靠台阶时估计那一侧的底色，避免读到前景的白色。
    far_bright, far_ratio = outer or anchor
    fraction = np.clip(t/width, 0, 1)
    tone = bright+(far_bright-bright)*fraction
    trans = ratio+(far_ratio-ratio)*fraction
    y, x = np.indices(g.shape)
    num = np.hypot(1., slope)
    along = (x+slope*y)/num
    along -= np.floor(along.min())
    tone += local_tone(g, near, t, along, bright)
    if outer:
        tone += local_tone(g, near, other, along, far_bright)
    mask, end = fragments.visible(g, core, t, width, sign, close, near, base)
    if not mask.any():
        return None
    mix = recover(g, mask, d, end, tone, trans)
    if connect:
        ny = np.where(t < other, sign/num, -sign/num)
        bridge(mix, mask, g, tone, d, end, ny, -slope*ny)
    # 色块外的白底和连续高光可能比测得的底色还要亮。跨越一整段高光时不把它压成灰色。
    shine = blur((g > tone+22) & (d < 0), 2)
    highlight = (d<0) & (g>tone+13) & ((shine>.18) | (end<0) | ((other < t) & (not strong)))
    mask &= ~highlight
    # 边缘旁的实黑笔画常是前景轮廓。只在确实有衰减信号的地方调整。
    visible_ink = ramp(g, 10, 37)
    weight = np.where((end<1.5) & (g<37), visible_ink, 1.)
    mix = g + weight * (mix-g)
    return mix, mask, d, (ratio, far_ratio)


@dataclass
class Patch:
    key: tuple
    roi: tuple
    mask: np.ndarray
    dist: np.ndarray
    delta: np.ndarray
    stats: tuple
    kind: str
    axis: tuple | None = None
    edge_dist: np.ndarray | None = None
    edge_mask: np.ndarray | None = None
    edge_delta: np.ndarray | None = None
    initial: tuple | None = None

    def hit(self, x, y, margin=0):
        row, col = self.roi
        u, v = x-col.start, y-row.start
        h, w = self.mask.shape
        if not (-margin <= u < w+margin and -margin <= v < h+margin):
            return False
        return bool(self.mask[max(0,v-margin):v+margin+1, max(0,u-margin):u+margin+1].any())


