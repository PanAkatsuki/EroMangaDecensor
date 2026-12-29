"""在整条边拟合失败时，用另一条直边作方向约束，并按可见暗部裁掉遮挡。"""
import numpy as np


def edge_hits(g, core, sign):
    """每个剖面取半高交点。穿过黑色轮廓的剖面不用于确定基准方向。"""
    raw, mask = g[::sign], core[::sign]
    x = np.flatnonzero(mask.sum(0) > 4)
    y = np.argmax(mask[:, x], axis=0)
    keep = (y >= 6) & (y < len(g)-6)
    x, y = x[keep], y[keep]
    z = raw[y[:, None]+np.arange(-6, 7), x[:, None]]
    outside, inside = np.median(z[:, :4], 1), np.median(z[:, 8:], 1)
    j = np.arange(len(y))
    loc = (z[:, :-1]-z[:, 1:]).argmax(axis=1)
    delta = z[j, loc]-z[j, loc+1]
    mid = .5*(outside+inside)
    level = y+loc-6+np.clip((z[j, loc]-mid)/np.maximum(delta, 10), 0, 1)
    if sign == -1:
        level = len(g)-1-level
    valid = ((outside > 140) & (inside > 20) & (inside < 97) & (loc >= 2)
             & (loc <= 7) & (delta > 26))
    return x[valid], level[valid], outside[valid], inside[valid], delta[valid]


def reference(g, core, sides):
    """只启用位置稳定、反差大且覆盖足够长度的一边。"""
    span = np.count_nonzero(core.sum(0) > 4)
    best = None
    for sign, line in zip((1, -1), sides):
        if line is None:
            continue
        slope, bias = line
        x, y, a, b, fall = edge_hits(g, core, sign)
        residual = abs(y-slope*x-bias)/np.hypot(1., slope)
        valid = (residual < .42) & (fall > 46) & (b/a > .16) & (b/a < .46)
        n = valid.sum()
        if (n < max(20, .46*span) or np.ptp(x[valid]) < .50*span
                or np.median(residual[valid]) > .19):
            continue
        score = n/(.2+np.median(residual[valid]))
        if best is None or score > best[0]:
            best = score, sign, slope, bias
    return best


def other_edge(g, core, sign, slope, bias, depth):
    """把对侧的片段投影到同一法线，按最外侧仍有实测支撑的位置估计宽度。"""
    norm = np.hypot(1., slope)
    x, y, a, b, fall = edge_hits(g, core, -sign)
    candidate = (y-slope*x-bias)*sign/norm
    extent = np.where(core, depth, -np.inf).max(0)
    extent = extent[core.sum(0)>4]
    tail = np.percentile(extent, 90)
    keep = (candidate >= tail-1.25) & (candidate <= tail+3.5)
    if keep.sum() < 6:
        return None
    cluster = candidate[keep]
    grid = np.arange(tail-1.25, tail+3.51, .05)
    count = np.sum(1/(1+((cluster[None, :]-grid[:, None])/.45)**2), axis=1)
    width = grid[count.argmax()]
    for size in (.65,.42,.27):
        w = 1/(1+((cluster-width)/size)**2)
        width = np.average(cluster, weights=w)
    vote = abs(candidate-width) < .68
    if vote.sum()<6 or np.ptp(x[vote]) < 7:
        return None
    return width, vote.sum(), np.count_nonzero(abs(candidate-width)<.3)


def measure(g, p, top, bottom):
    best = reference(g, p, (top, bottom))
    if best is None:
        return None
    _, sign, slope, bias = best
    norm = np.hypot(1, slope)
    y, x = np.indices(g.shape)
    t = (y-slope*x-bias)*sign/norm
    aux = other_edge(g, p, sign, slope, bias, t)

    cols = np.flatnonzero(p.sum(0)>4)
    span = len(cols)
    # 要求被截断的位置有实际深色轮廓。
    idx = np.argmax(p[::-sign, cols], axis=0)
    rows = np.clip(idx[:,None]+np.arange(-4,1), 0, len(g)-1)
    black = g[::-sign][rows,cols[:,None]].min(1) < 26
    extent = np.where(p, t, -np.inf).max(0)[cols]
    if aux is not None:
        width, votes, exact = aux
    else:
        # 轮廓遮住了另一边。只生成待定区域，过半剖面必须有实测墨线支撑。
        if black.mean() < .55 or span < 34:
            return None
        width = np.percentile(extent, 97.5)+.7
        votes = exact = 0
    if (width < 9 or width > .74*span or (votes < .12*span and black.mean()<.55)
            or (t[p] < -.75).mean()>.035 or (t[p] > width+1.).mean()>.04):
        return None
    recess = black & (extent < width-min(3.2, .145*width))
    if black.sum() < max(5, .15*span) or recess.sum() < max(3, .075*span):
        return None
    central = g[p & (t > 3) & (t < width-3)]
    if len(central) < 100 or np.ptp(central)<9:
        return None
    base = np.median(central)
    if not (38 <= base <= 90 and (abs(central-base)<8).mean() >= .45):
        return None
    return t, width, sign, slope, exact, base


def refine_width(g, t, width, near, bright, dark):
    # 墨线会把最强梯度拉到色块外。用未压黑的过渡像素给实际覆盖率加上界。
    q = near & (g>dark+18) & (g<bright-26) & (abs(t-width)<3.)
    if q.sum() < 9:
        return width
    frac = (bright-g[q])/(bright-dark)
    delta = np.interp(frac, [0,.11,.285,.5,.715,.89,1], [-.6,-.4,-.2,0,.2,.4,.6])
    bound = float(np.percentile(t[q]+delta, 22))
    return np.clip(bound, width-2., width)


def visible(g, core, t, width, sign, close, fringe, base):
    # 分别检查两条边和真实连通域的距离。端部不按投影矩形填充，保留前景缺口。
    height = len(g)
    rows = np.arange(height)[:, None]
    first = np.argmax(core, axis=0)
    last = height-1-np.argmax(core[::-1], axis=0)
    first = np.where(core.any(0), first, height)
    last = np.where(core.any(0), last, -1)
    lo = rows-first
    hi = last-rows
    a, b = (lo, hi) if sign == 1 else (hi, lo)
    d = np.minimum(t, width-t)
    inward = np.where(t < width-t, a, b)
    # 轮廓外的黑边保持原样。可见长边处允许额外覆盖过渡灰阶。
    center = close & (g < max(101,base+22)) & (g > 9) & (d > -.5) & ((np.minimum(a,b) >= 0) | (g > 30))
    near_side = (d >= -2.55) & (d <= 1.45) & (inward >= -4) & (np.minimum(a,b)>=-4)
    rim = fringe & near_side & (g > 18) & (core.any(0)[None,:])
    return center | rim, np.minimum(lo,hi)
