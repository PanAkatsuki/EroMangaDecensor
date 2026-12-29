"""长边被暗部打断时的补检。每个矩形独立取证，旧框只用于去重。"""
from dataclasses import replace
from itertools import islice

import numpy as np
from PIL import ImageFilter

import detector as d
import screening as guard


# 在排线或网点非常密的页面限制精拟合次数。线段已经按质量降序排列。
MAX_FITS = 192


def end_pairs(lines, short):
    """以一条清楚的短边为起点，匹配法向相反、衰减接近的另一端。"""
    centers = np.array([e[1] for e in lines])
    normals = np.array([e[3] for e in lines])
    lengths = np.array([e[4] for e in lines])
    ratios = np.array([e[5] for e in lines])
    for quality, p, _, u, height, ratio in lines:
        if not (.20 < ratio < .75 and max(12., short*.012) < height < .13*short
                and quality > max(.54*height, short*.013)):
            continue
        v = np.array([-u[1], u[0]])
        delta = centers-p
        x, y = delta@u, delta@v
        matches = ((normals@u < -.99) & (abs(ratios-ratio) < .125)
                   & (abs(y) < .70*height) & (lengths > .38*height)
                   & (lengths < 2.8*height) & (x > 1.65*height) & (x < 8*height))
        for j in np.flatnonzero(matches):
            yield p, u, v, x[j], height, ratio


def support(z, ratio):
    """沿法线从外向内取样。随背景亮度调整对比度门槛，近黑的像素不作正面证据。"""
    a, b, c, _, e, f, g = np.moveaxis(z, -1, 0)
    outside = .65*b + .35*a
    inside = .65*f + .35*g
    light = np.clip((outside-15.)/45., 0, 1)
    sharp = np.clip((c-e-3.)/(8.+outside*.10), 0, 1)
    change = np.clip((outside-inside-5.)/(10.+outside*.15), 0, 1)
    fit = np.exp(-.5*((inside-outside*ratio)/(7.+outside*.08))**2)
    return light*sharp*change*fit


def locate(img, p, u, v, length, height, ratio):
    """分别找两条长边，按得到的宽度重测两端，最后做亚像素拟合。"""
    x = np.linspace(1.7, length-1.7, min(76, int(length)))
    z = np.arange(.23*height, 1.12*height, .5)
    offsets = np.stack([-z, z])
    cross = np.array([1., -1.])[:, None, None, None]*d.CROSS
    strips = d.profiles(img, p, u, v, x[None, :, None], offsets[:, :, None, None]+cross)
    strength = support(strips, ratio).mean(2)
    if min(strength.max(1)) < .065:
        return
    low, high = offsets[np.arange(2), np.argmax(strength, axis=1)]
    width = high-low
    if not .72*height < width < 1.8*height or not 1.8*width < length < 7.5*width:
        return
    y = np.linspace(low+1.3, high-1.3, min(44, int(width)))
    shifts = np.arange(-5, 5.1, .25)
    at = np.array([0., length])[:, None, None, None] + shifts[None, :, None, None] + cross
    ends = d.profiles(img, p, u, v, at, y[None, :, None])
    evidence = support(ends, ratio).mean(2)
    if min(evidence.max(1)) < .25:
        return
    left, right = shifts[np.argmax(evidence-.015*abs(shifts), axis=1)]
    return d.refine(img, (p+v*low+u*left, u, v, length+right-left, width, ratio))


def evaluate(img, geom, guess):
    """暗段不计入可见长度，但每条边仍需有足够的绝对支持和常规边缘响应。"""
    p, u, v, length, width = geom
    samples = []
    for start, tangent, inward, size in d.sides(*geom):
        x = np.arange(1.7, size-1.5, .82)
        samples.append(d.profiles(img, start, tangent, inward, x[:, None], d.CROSS))
    light = np.array([(.65*z[:, 1]+.35*z[:, 0] > 45.).mean() for z in samples])
    if min(light[::2]) >= .80:
        return  # 两条长边外侧都很亮，交回原流程判断。
    z = np.concatenate(samples)
    outside = .65*z[:, 1]+.35*z[:, 0]
    inside = .65*z[:, 5]+.35*z[:, 6]
    valid = (outside > 65) & (support(z, guess) > .35)
    if valid.sum() < 12:
        return
    ratios = inside[valid]/outside[valid]
    ratio = np.median(ratios)
    if not .22 <= ratio <= .75 or np.median(abs(ratios-ratio)) >= .085:
        return
    absolute = np.array([support(z, ratio).mean() for z in samples])
    relative = absolute/np.maximum(.15, light)
    if min(absolute) < .12 or min(relative) < .32:
        return
    if min(absolute[1::2]) < .4 or absolute[1::2].mean() < .6:
        return
    if any(d.edge_support(z, ratio).mean() < .08 for z in samples):
        return
    interior = d.profiles(img, p, u, v, np.linspace(2, length-2, 85)[:, None],
                          np.linspace(2, width-2, 25))
    if (interior > ratio*255+22.).mean() >= .04 or np.ptp(np.percentile(interior, [10, 90])) < 16:
        return
    strength = float(relative.mean()+absolute.mean())
    # 证据残缺的补检框始终进入低评分复核队列。仅用于排序，不表示概率。
    score = min(.79, .60+.10*strength)
    return strength, (p+.5*(u*length+v*width), u, v, length, width, score, 1.-ratio, None)


def duplicate(a, b):
    return (guard.same_patch(a, b) or guard.same_patch(b, a)
            or guard.end_fragment(a, b) or guard.end_fragment(b, a))


def extend(im, active, pending, trace, make_region):
    """仅追加经原图复核的完整矩形，保留原框数值和编号。"""
    if not trace.get('lines'):
        return active, pending
    img = trace['plane']
    sh, sw = img.shape
    plane = None
    proposals = []
    for seed in islice(end_pairs(trace['lines'], min(sh, sw)), MAX_FITS):
        geom = locate(img, *seed)
        if geom is None:
            continue
        result = evaluate(img, geom, seed[-1])
        if result is None:
            continue
        rank, box = result
        if im.size != (sw, sh):
            box = d.original_size([box], *im.size, sw, sh)[0]
        r = make_region(box)
        if r.h < .01*min(im.size) or any(duplicate(r, old) for old in active):
            continue
        corners = d.corners(box)
        if (corners < 0).any() or (corners > im.size).any():
            continue
        if plane is None:
            plane = np.asarray(im.convert('L').filter(ImageFilter.GaussianBlur(.8)), np.float32)
        stats = guard.measure(plane, box)
        if stats['rim'] > .4 or stats['ridge'] > .10 or stats['span'] < 16 or stats['mad'] < 1.8:
            continue
        color = guard.boundary(im, box)
        if (not color or color['fit'] < .25 or color['ch50'] > 5
                or color['sd1'] < 8 or color['corr'] < .50):
            continue
        proposals.append((rank, replace(r, origin='adaptive')))
    if not proposals:
        return active, pending
    added = []
    for _, region in sorted(proposals, key=lambda item: -item[0]):
        if not any(duplicate(region, old) for old in added):
            added.append(region)
    added.sort(key=lambda r: (r.y, r.x))
    remaining = tuple((r, why) for r, why in pending
                      if not any(guard.same_patch(r, x) or guard.end_fragment(r, x) for x in added))
    return active+tuple(added), remaining

