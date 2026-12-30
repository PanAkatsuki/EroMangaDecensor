"""增强选框的二次验证。模型只接收局部统计量，不使用文件名、页码和绝对位置。"""
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from barscan import axes, read, profile


def interior(gray, boxes, half_span=.34):
    """避开轮廓和端点，分别测量亮部上限、灰阶分布及上下文。"""
    ax = axes(boxes)[0]
    x, y = np.meshgrid(np.linspace(-.43, .43, 29, dtype='f'),
                       np.linspace(-half_span, half_span, 11, dtype='f'))
    pts = (boxes[:, None, :2] + x.reshape(1, -1, 1)*boxes[:, None, 2:3]*ax[:, 0, None]
           + y.reshape(1, -1, 1)*boxes[:, None, 3:4]*ax[:, 1, None])
    return read(gray, pts)


def extra_contours(gray, ceiling):
    """在本页已有强候选时，找短边被墨线切断或边界不完全平直的灰阶区域。"""
    records = {}
    for radius in (1, 2, 4):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
        plane = cv2.dilate(gray, kernel)
        for lower, upper in ((.12, 1.28), (.53, 1.12), (.70, 1.40), (.40, 1.02)):
            mask = cv2.inRange(plane, round(ceiling*lower), min(189, round(ceiling*upper)))
            if radius > 1:
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            for ct in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
                area = cv2.contourArea(ct)
                if area < 12:
                    continue
                (x, y), (w, h), a = cv2.minAreaRect(ct)
                if h > w:
                    w, h, a = h, w, a+90.
                if h < 1.4 or w+2*radius < 9 or w > 20*(h+2*radius) or area < .43*w*h:
                    continue
                z = x+.5, y+.5, w+2*radius+1.5, h+2*radius+1.5, (a+90)%180-90
                records.setdefault(tuple(round(q) for q in z), z)
    return np.asarray(list(records.values()), dtype='f').reshape(-1, 5)


def shortlist(gray, rows, ceiling):
    """先用稀疏采样排除普通笔画，避免逐一精修整页的连通分量。"""
    ax, span, depth = axes(rows)
    x, y = np.meshgrid(np.linspace(-.36, .36, 11, dtype='f'),
                       np.linspace(-.3, .3, 7, dtype='f'))
    mid = rows[:, None, :2]
    inside = read(gray, mid+x.reshape(1, -1, 1)*rows[:, None, 2:3]*ax[:, 0, None]
                  + y.reshape(1, -1, 1)*rows[:, None, 3:4]*ax[:, 1, None])
    valid = ((inside > .20*ceiling) & (inside < ceiling*1.25+8)).mean(1)
    keep = (valid > .52) & ((inside > ceiling+35).mean(1) < .26)
    if not keep.any():
        return rows[:0]
    rows = rows[keep]
    ax, span, depth = ax[keep], span[keep], depth[keep]
    pts = (rows[:, None, None, :2] + ax[:, :, None]*depth[:, :, None, None]*.5
           + np.roll(ax, -1, axis=1)[:, :, None]*span[:, :, None, None]
           * np.linspace(-.4, .4, 13, dtype='f')[None, None, :, None])
    jump = read(gray, pts+ax[:, :, None]*2)-read(gray, pts-ax[:, :, None]*2)
    support = (jump > 44).mean(2)
    return rows[(support.sum(1) > 1.18) & (support.max(1) > .45)]


def context(gray, primary):
    if not len(primary):
        return 0.
    anchors = primary[(primary[:, 5] >= .85) & (primary[:, 6] == 0)]
    if not len(anchors):
        return 0.
    high = np.percentile(interior(gray, anchors), 94, axis=1)
    values = high[(high >= 25) & (high < 185)]
    return float(np.median(values)) if len(values) else 0.


def candidates(gray, primary, weaker, ceiling):
    # 最后两列是第一阶段的评分和候选来源。只在同页有可靠参照时放宽搜索。
    if not ceiling:
        return primary
    pool = [primary]
    if len(weaker):
        pool.append(np.column_stack((weaker[:, :5], .46+.47*weaker[:, 5], np.full(len(weaker), 2))))
    raw = extra_contours(gray, ceiling)
    # 同一条带的上包络可能连到附近的笔画。以同页平行条带的厚度重新试一次。
    variants = []
    for anchor in primary[(primary[:, 5] >= .85) & (primary[:, 6] == 0)]:
        delta = raw[:, :2]-anchor[:2]
        neighbor = (np.abs((raw[:, 4]-anchor[4]+90)%180-90) < 9)
        neighbor &= (np.hypot(*delta.T) < 2*anchor[2]+30)
        neighbor &= (raw[:, 3] > 1.10*anchor[3]) & (raw[:, 3] < 1.65*anchor[3])
        neighbor &= raw[:, 2] > 1.6*anchor[3]
        if neighbor.any():
            alt = raw[neighbor].copy()
            alt[:, 3] *= .80
            variants.append(alt)
    if variants:
        raw = np.vstack((raw, np.unique(np.concatenate(variants), axis=0)))
    if len(raw):
        plane = cv2.GaussianBlur(gray, (5, 5), .76)
        for i in range(0, len(raw), 512):
            z = shortlist(plane, raw[i:i+512], ceiling)
            if not len(z):
                continue
            moved = profile(plane, z, 17, True)
            shift = np.max(abs(moved[:, :4]-z[:, :4]), axis=1)
            z = np.concatenate((z, moved[(shift > .55) & (moved[:, 2] > 8) & (moved[:, 3] > 4.5)]))
            pool.append(np.column_stack((z, np.zeros(len(z)), np.full(len(z), 3))))
    return np.concatenate(pool).astype('f')


def describe(gray, rows, ceiling):
    """多点检查内外灰度关系。成对统计两条长边与两端，不依赖旋转方向。"""
    a = rows[:, :5]
    ax, span, depth = axes(a)
    px = interior(gray, a)
    low, p10, median, p80, p95, p99 = np.percentile(px, [2, 10, 50, 80, 95, 99], axis=1)
    high = np.maximum(14., p95)
    ratio = np.clip(high/248., .05, .80)
    typical = ceiling if ceiling else high
    extent = min(gray.shape)
    w, h = a[:, 2:4].T
    features = [rows[:, 5], w/extent, h/extent, w/h, np.minimum(abs(a[:, 4])%90, 90-abs(a[:, 4])%90),
                p10/high, low/high, median/high, p80/high, p99/high, (median-low)/high,
                (p95-p80)/high, (p99-p95)/high, (px < 8).mean(1),
                (px > 185).mean(1), (abs(px-median[:, None]) < 4).mean(1),
                (abs(px-p95[:, None]) < 5).mean(1), (px > high[:, None]+14).mean(1),
                abs(high-typical)/typical, abs(p80-typical)/typical,
                (px > typical+23).mean(1) if ceiling else (px > high[:, None]+23).mean(1)]
    center = a[:, None, :2] + .5*ax*depth[:, :, None]
    edge = (center[:, :, None]+np.roll(ax, -1, axis=1)[:, :, None]*span[:, :, None, None]
            * np.linspace(-.435, .435, 25, dtype='f')[None, None, :, None])
    offsets = np.array([-3., -1.6, -.7, .7, 1.6, 3.], dtype='f')
    z = read(gray, edge[:, :, :, None]+ax[:, :, None, None]*offsets[None, None, :, None])
    deep, inner, near, far, outer, away = z.transpose(3, 0, 1, 2)
    jump = outer-inner
    sharp = np.clip((far-near-12)/50, 0., 1.)
    match = 1/(1+((inner-ratio[:, None, None]*outer)/15)**2
               + ((deep-ratio[:, None, None]*away)/23)**2)
    diff = abs(inner-deep)+abs(outer-away)
    for value in (sharp, sharp*match, (jump > 50) & (away-deep > 32),
                  (jump > 45) & (diff < 38), inner < 14, outer < 115,
                  abs(outer-away) > 50, abs(inner-deep) > 23):
        l, t, r, b = value.mean(2).T
        features.extend([np.minimum(l, r), np.maximum(l, r), np.minimum(t, b),
                         np.maximum(t, b), l+r+t+b])
    return np.column_stack(features).astype('f')


@lru_cache(maxsize=1)
def verifier():
    with np.load(Path(__file__).with_name('review.npz'), allow_pickle=False) as model:
        return model['trees']


def evaluate(x, trees):
    # 每层一次索引，已经到达叶子的树留在原结点。
    if not len(x):
        return np.empty(0)
    row = np.arange(len(x))[:, None]
    column = np.arange(len(trees))[None, :]
    node = np.ones((len(x), len(trees)), np.int32)
    for _ in range(trees.shape[1].bit_length()-2):
        split = trees[column, node]
        f = split[:, :, 0].astype(np.int32)
        node = np.where(f < 0, node, node*2+(x[row, f] >= split[:, :, 1]))
    logit = trees[column, node, 2].sum(1)
    return 1/(1+np.exp(-logit))


def screen_evidence(gray, primary):
    """只在强候选周围测出规则网纹时，启用耗时的平行边补检。"""
    from adaptive_screen import detect
    anchors = primary[(primary[:, 5] >= .85) & (primary[:, 6] == 0)]
    for row in anchors[:4]:
        x, y = map(int, row[:2])
        if detect(gray[max(0, y-120):y+120, max(0, x-120):x+120]):
            return True
    return False


def extend_strip(gray, rect, ceiling):
    """沿长边越过遮住条带的暗笔画。遇到明亮间隙、边界不成对或端部不明即放弃。"""
    if not ceiling or rect[2] > 5.5*rect[3] or rect[3] < 5:
        return rect
    length, height = rect[2:4]
    u, v = axes(rect[None, :5])[0][0, :2]
    reach = int(min(210, max(48, height*4.8)))
    s = np.arange(-4, reach+6, dtype='f')
    cross = np.linspace(-.36*height, .36*height, 13, dtype='f')
    offsets = np.r_[cross, -.5*height-2, .5*height+2, -.5*height+1.7, .5*height-1.7]
    t = np.array([-1, 1], dtype='f')[:, None]*(length*.5+s)
    pos = rect[None, None, :2]+t[:, :, None]*u
    px = read(gray, pos[:, :, None]+v*offsets[None, None, :, None])
    ext = []
    for data in px:
        core = data[:, :len(cross)]
        light = (core > ceiling+38).mean(1)
        stop = np.flatnonzero((light[4:-1] > .27) & (light[5:] > .27))
        limit = int(stop[0])+2 if len(stop) else reach
        if limit < max(9, .5*height):
            ext.append(0.)
            continue
        ends = (core[6:]-core[:-6] > 43).mean(1)
        side = data[:, -4:-2]-data[:, -2:]
        border = (side > 40).mean(1)
        # 原来有强封口的边不延长。新端点前须重新露出两条边。
        distance = np.arange(len(ends))-1
        peaks = np.flatnonzero((ends >= .54) & (distance <= limit)
                               & (distance > max(7., .44*height)))
        extra = 0.
        if len(peaks) and ends[:4].max() < .41:
            for j in peaks[::-1]:
                n = distance[j]
                support = side[4:4+n] > 38
                if (support.mean(0).min() > .17 and border[4:4+n].mean() > .27
                        and border[max(4, 4+n-12):4+n].mean() > .38
                        and np.mean(light[4:4+n]) < .08):
                    extra = float(n)
                    break
        ext.append(extra)
    if not sum(ext):
        return rect
    moved = rect.copy()
    moved[:2] += .5*(ext[1]-ext[0])*u
    moved[2] += sum(ext)
    fitted = profile(gray, moved[None, :5], 35, True)[0]
    if abs(fitted[3]-height) < max(1., height*.09):
        moved[:5] = fitted
    return moved


def combine_strips(gray, primary, ceiling):
    """合并被墨迹切断的两个端部，防止跨越纸白或合并平行相邻条。"""
    if len(primary) < 2 or not ceiling:
        return
    axes4 = axes(primary)[0]
    for i, a in enumerate(primary):
        if a[6] or a[2] > 5*a[3]:
            continue
        u, v = axes4[i, :2]
        for b in primary[:i]:
            if b[6] or abs((a[4]-b[4]+90)%180-90) > 3.5:
                continue
            if abs(a[3]-b[3]) > max(1., a[3]*.085):
                continue
            delta = b[:2]-a[:2]
            dist, drift = delta@u, delta@v
            gap = abs(dist)-.5*(a[2]+b[2])
            if abs(drift) > max(1.85, .12*a[3]) or not 0 < gap < min(120, 9*a[3], (a[2]+b[2])*1.45):
                continue
            start = a[:2]+np.sign(dist)*a[2]*u*.5
            end = b[:2]-np.sign(dist)*b[2]*u*.5
            pts = np.linspace(start, end, max(5, round(gap)))[:, None, :]
            strip = read(gray, pts+v*np.linspace(-.32, .32, 7)[:, None]*a[3])
            if (strip > ceiling+36).mean() > .08 or ((strip > ceiling+38).mean(1) > .5).any():
                continue
            merged = a.copy()
            angle = np.rad2deg(np.arctan(drift/dist))
            merged[:2] = .5*(a[:2]+b[:2]) + .25*np.sign(dist)*(b[2]-a[2])*u
            merged[2] = gap+a[2]+b[2]
            merged[4] += angle
            merged[5] = max(a[5], b[5])
            yield merged


def thresholds(gray, rows, scores, ceiling, book_level, colorful):
    """模型分数不代表概率。只让跨页亮度证据影响较弱的候选。"""
    source = rows[:, 6].astype(int)
    cutoff = np.choose(source, [.63, .86, .54, .68])
    count = int((source < 2).sum())
    first = rows[:count]
    if not count:
        return cutoff
    low, high, top = np.percentile(interior(gray, first), [2, 95, 99], axis=1)
    solid = (high-low < np.maximum(8., .20*high)) & (top-high < 8)
    axis = np.minimum(abs(first[:, 4])%90, 90-abs(first[:, 4])%90) < 2
    grid = (axis.sum() >= 4) & (axis.mean() > .70)
    main = first[:, 6] == 0
    rank = first[:, 5]
    direct = cutoff[:count]
    if colorful:
        # 黑白版对彩色页只提示证据最强的待定框。
        direct[:] = 1.075
        return cutoff
    if not ceiling:
        direct[:] = np.where(main, .75, .94)
        if (scores[:count] > .83).any() and not grid:
            direct[main & (high-low > .32*high)] = .41
    else:
        direct[main & (rank >= .87)] = .38
        # 对同页多处具有相同透底上限的条带，保护因网纹强、笔画多而降分的真框。
        consistent = (abs(high-ceiling) <= max(9., .15*ceiling)) & (top < ceiling*1.28)
        if (consistent & main & (rank >= .85)).sum() >= 2:
            direct[main & consistent & (rank >= .85) & ~solid] = 0.
            # 同一页的模型分数偏低时以重复的亮度证据辅助判断。
            if np.median(scores[:count][main & consistent]) < .70:
                direct[main & consistent & (rank < .85) & ~solid] = .21
            # 只出现一小截、且明显暗于同页其它色块时，优先检查完整长条。
            direct[main & consistent & (rank < .95) & (high < .92*ceiling)] = .30
        if grid and (rank[axis] > .85).sum() >= 5:
            direct[axis & (high < .80*ceiling)] = 1.2
        # 多处灰阶同步、四边突变很强的小条允许低分补检。
        weak = np.flatnonzero(source == 2)
        if len(weak):
            desc = describe(gray, rows[weak], ceiling)
            support = (desc[:, 25] > 3.2) & (desc[:, 18] < .16)
            cutoff[weak[support]] = .25
            if (first[:, 5] >= .85).sum() >= 4:
                cutoff[weak[(desc[:, 19] < .24) & (desc[:, 25] > 1.8) & (desc[:, 3] < 3.)]] = .23
    if book_level:
        close = abs(high-book_level) <= max(9., .15*book_level)
        very_different = abs(high-book_level) > max(18., .28*book_level)
        if not ceiling:
            supported = close & main & ~solid & ((rank >= .74) | (scores[:count] >= .6))
            direct[supported] = np.minimum(direct[supported], .23)
        elif abs(ceiling-book_level) < .12*book_level:
            supported = (abs(high-book_level) < .06*book_level) & main & ~solid & (rank > .72) & (top < 1.45*book_level)
            # 一般灰色的背景描线也可能接近跨页上限。该页另有参照时，两者都须吻合。
            supported &= abs(high-ceiling) < max(7., .085*ceiling)
            # 窄条只要多框一两像素，就可能采到两侧白边。比较中间约四成的
            # 灰阶分布与同页可靠条带，须同时符合全书亮度，且保留真实的深浅变化。
            ref = main & (rank >= .85) & (scores[:count] >= .75) & close
            thin = main & ~solid & close & ~supported & (rank > .72) & (first[:, 2] >= 4*first[:, 3])
            if ref.any() and thin.any():
                idx = np.flatnonzero(thin)
                sample = np.concatenate([first[idx], first[ref]])
                levels = np.percentile(interior(gray, sample, half_span=.20), [10, 50, 95, 99], axis=1).T
                core, peers = levels[:len(idx)], levels[len(idx):]
                distance = abs(core[:, None, :]-peers[None, :, :]).mean(axis=2).min(axis=1)
                agrees = (abs(core[:, 2]-book_level) < .06*book_level) & (core[:, 3] < 1.25*book_level)
                agrees &= (core[:, 2]-core[:, 0] > .20*book_level) & (distance < .10*book_level)
                supported[idx[agrees]] = True
            direct[supported] = np.minimum(direct[supported], .23)
        direct[close & ~main & ~solid] = np.minimum(direct[close & ~main & ~solid], .54)
        suspect = very_different & (rank < .85) & (solid | (high < book_level))
        direct[suspect] = np.maximum(direct[suspect], .96)
    # 全书亮度只能作为辅助，不能推翻重复栅格的排除证据。
    if grid and not ceiling:
        direct[axis] = 1.2
    direct[solid & (rank < .81)] = np.maximum(direct[solid & (rank < .81)], .97)
    return cutoff


def reject_grid(primary):
    keep = np.ones(len(primary), bool)
    for vertical in (True, False):
        aligned = abs(abs(primary[:, 4])-(90 if vertical else 0)) < 1.6
        if aligned.sum() < 6:
            continue
        rows = primary[aligned]
        starts = rows[:, int(vertical)]-.5*rows[:, 2]
        width = rows[:, 3]
        # 线条起点落在同一条分格线上且粗细相仿。
        for lo, w in zip(starts, width):
            same = (abs(starts-lo) < 2.) & (abs(width-w) < .18*w)
            if same.sum() >= 6 and np.median(rows[same, 2]/width[same]) < 2.2:
                keep[np.flatnonzero(aligned)[same]] = False
    return primary[keep]


def classify(gray, primary, weaker, auxiliary=(), colorful=False, book_level=None, alternates=None):
    """按证据分流。先核对主检测，随后补充独立候选，待定框不参与修复。"""
    anchors = primary
    if len(primary) >= 6:
        # 栏杆、表格中的其它片段可能因透视呈现不同的长度。
        # 移除排成一列的重复格。其余同方向的框只独立验证，不拿来触发全页补检。
        filtered = reject_grid(primary)
        if not len(filtered):
            return [], []
        if len(filtered) != len(primary):
            anchors = filtered
            for axis in (0, 90):
                before = abs(abs(primary[:, 4])-axis) < 7
                after = abs(abs(filtered[:, 4])-axis) < 7
                if before.sum() > after.sum():
                    anchors = anchors[abs(abs(anchors[:, 4])-axis) >= 7]
            primary = filtered
            if not len(anchors):
                auxiliary = ()
    ceiling = 0. if colorful else context(gray, anchors)
    rows = candidates(gray, primary, weaker, ceiling)
    if not len(rows):
        return [], []
    trees = verifier()
    values = []
    for i in range(0, len(rows), 192):
        x = describe(gray, rows[i:i+192], ceiling)
        values.append(evaluate(x, trees))
    scores = np.concatenate(values)
    if alternates is not None:
        from bar_context import reserve
        alternates.append(reserve(rows, scores))
    accepted, uncertain = [], []
    source = rows[:, 6].astype(int)
    cutoff = thresholds(gray, rows, scores, ceiling, book_level, colorful)
    if ceiling:
        for z in combine_strips(gray, primary, ceiling):
            accepted.append((2.3, z))
        for z in primary:
            if z[6] == 0 and z[5] >= .85:
                grown = extend_strip(gray, z, ceiling)
                if grown[2] > z[2]+.5*z[3]:
                    accepted.append((2.18, grown))
    for j in np.flatnonzero(scores >= cutoff-.13):
        q, z, kind = float(scores[j]), rows[j].copy(), source[j]
        if kind >= 2:
            z[5] = min(.79, .47+.32*q)
        if q >= cutoff[j]:
            priority = (1. if kind < 2 else 0.)+q+.06*z[5]
            if kind == 3 and q > .8:
                # 同轴、等厚、又由近邻平行框支持的长条，优先于被墨线截短的片段。
                u, v = axes(z[None, :5])[0][0, :2]
                delta = primary[:, :2]-z[:2]
                parallel = abs((primary[:, 4]-z[4]+90)%180-90) < 4.
                aligned = parallel & (abs(delta@u) < .45*z[2]) & (abs(primary[:, 3]-z[3]) < .16*z[3])
                piece = aligned & (abs(delta@v) < .15*z[3]) & (primary[:, 2] < .86*z[2])
                peer = aligned & (abs(delta@v) > .9*z[3]) & (abs(delta@v) < 5*z[3])
                if piece.any() and peer.any():
                    priority += 1.
            accepted.append((priority, z))
        else:
            uncertain.append((q, z))
    for z in auxiliary:
        expanded = extend_strip(gray, z, ceiling)
        accepted.append((2.15 if expanded[2] > z[2] else 1.24, expanded))
    def ordered(items):
        return [z for _, z in sorted(items, key=lambda v: -v[0])]
    return ordered(accepted), ordered(uncertain)
