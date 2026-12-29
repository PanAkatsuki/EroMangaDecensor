"""灰度小框的备用测光。只修正本框先验，不改变同页其他选区的样本池。"""
import numpy as np
import engine55
import inner_tone
import rim_geometry
import surfaces
import pixel_trace as audit


def _geometry(frame):
    raw, r = frame.raw, frame.box
    polygon = None
    if inner_tone.changed(r):
        x = frame.region[1].start - frame.keep[1].start
        y = frame.region[0].start - frame.keep[0].start
        polygon = tuple(map(tuple, np.asarray(inner_tone.simplified(r.inner_vertices)) - (x, y)))
        if np.max(np.ptp(polygon, axis=0)) > 23:
            return None
        depth, _, _ = inner_tone.geometry(polygon, np.s_[0:raw.shape[0], 0:raw.shape[1]])
    else:
        sides, _, _ = engine55.geometry(raw.shape, frame.bar)
        depth = np.minimum.reduce(sides)
    contour = rim_geometry.Contour(raw.shape, frame.keep, frame.bar, frame.grid, polygon, depth)
    return depth, contour


def _measure(raw, depth, contour):
    # 裁掉页面外的复制填充和过渡带，核心像素只统计一次。
    radius = float(depth.max())
    if radius < 1.45:
        return None
    core = raw[contour.valid & (depth > min(1.30, max(.95, .48*radius)))]
    if core.size < 4:
        return None
    # 比较匹配分位的透过率，减少穿过中心的细墨线、单个亮点及网点相位的影响。
    ranks = (70, 80, 90)
    levels = np.percentile(core, ranks)
    if levels[0] < 12. or levels[-1] > 228.:
        return None
    votes = []
    for side in contour.sides:
        v = raw[side.y, side.x]
        outer = v[(side.d < -1.45) & (side.d > -5.)]
        inner = v[side.d > .75]
        if outer.size < 5 or inner.size < 1:
            continue
        ref = np.percentile(outer, ranks)
        if ref[1] < 88. or ref[1]-np.median(inner) < 20.:
            continue
        votes.append(ref)
    if len(votes) < 2:
        return None
    # 每条边只投一票。要求至少两边对不透明度的判断接近。
    refs = np.asarray(votes)
    alpha = np.median(1.-levels/np.maximum(refs, 1.), axis=1)
    agree = abs(alpha-np.median(alpha)) < .065
    if agree.sum() < max(2, len(votes)*.5):
        return None
    ratios = 1.-levels/np.maximum(np.median(refs[agree], axis=0), 1.)
    value = float(np.median(ratios))
    if not .14 <= value <= .90 or np.ptp(ratios) > .145:
        return None
    # 约束亮端的裁切比例。超过正常范围的孤立高光不能拉低整框的不透明度。
    if np.mean(core > (1.-value)*255.+10.) > .22:
        return None
    if core.size >= 10 and levels[-1] < levels[1]+12.:
        value = min(value, 1.-(levels[-1]-1.)/255.)
        if value < .14:
            return None
    return float(value), int(agree.sum()), int(core.size)


def _narrow(frame, short, long):
    """Require independent paper samples before changing a narrow box's exposure."""
    if (not frame.uniform or frame.mode != surfaces.GRID or frame.grid is not None
            or frame.weak_grid is not None or not frame.report.get('period_fallback')
            or inner_tone.changed(frame.box) or not 6.5 <= short <= 16.
            or long < 1.6*short or not .12 < frame.seed < .86):
        return frame.seed
    sides, _, mask = engine55.geometry(frame.raw.shape, frame.bar)
    audit.record('narrow_meter')
    depth = np.minimum.reduce(sides)
    contour = rim_geometry.Contour(frame.raw.shape, frame.keep, frame.bar, None, depth=depth)
    estimate = _measure(frame.raw, depth, contour)
    if estimate is None:
        audit.reason('narrow_meter','weak_sample')
        return frame.seed
    value, _, pixels = estimate
    audit.facts(estimate=value)
    if value <= frame.seed or value-frame.seed > .04:
        audit.reason('narrow_meter','outside_prior')
        return frame.seed

    # Judge paper continuity at the old exposure so a brighter proposal
    # cannot create the white evidence needed to approve itself.
    import fallback_paper
    probe = np.minimum(frame.raw/(1.-frame.seed*mask), 255.)
    inner = contour.valid & (depth > 1.6)
    # On an almost entirely bright field the existing paper pass has
    # broad support. Remeasure mixed strips where ink interrupts it.
    if np.count_nonzero(inner) < 20 or np.mean(probe[inner] >= 230.) > .90:
        audit.reason('narrow_meter','mixed_only')
        return frame.seed
    votes = []
    for _, _, paper, gap, _ in fallback_paper._anchors(probe, contour, short):
        # One vote per edge, even when many overlapping windows match.
        votes.append(float(np.median((1.-frame.seed)*gap/paper)))
    audit.facts(votes=len(votes))
    if len(votes) < 2 or min(votes) <= 0. or np.ptp(votes) > .012:
        audit.reason('narrow_meter','no_agreement')
        return frame.seed
    # Keep two gray levels of headroom at the 90th percentile, including
    # samples tied at that value after quantization.
    ceiling = 1.-np.percentile(frame.raw[inner], 90)/253.
    prior = float(min(value, ceiling, frame.seed+min(votes)))
    if prior-frame.seed < .002:
        audit.reason('narrow_meter','headroom')
        return frame.seed
    frame.report.update(narrow_tone=True, narrow_tone_sides=len(votes),
                        narrow_tone_pixels=pixels, narrow_tone_estimate=round(value, 6),
                        narrow_tone_prior=round(prior, 6))
    return prior


def fallback(frame):
    """有手调、检测器估计、正常测光或分区结果时，保留原路径。"""
    r = frame.box
    if (r.override is not None or r.estimate is not None or frame.prior_samples
            or frame.mode not in surfaces.CHOICES or min(r.w, r.h) < 4.):
        return frame.seed
    short, long = sorted((r.w, r.h))
    if long > 16. or long > 3.*short:
        return _narrow(frame, short, long)
    shape = _geometry(frame)
    audit.record('small')
    result = _measure(frame.raw, *shape) if shape is not None else None
    if result is None:
        audit.reason('small','weak_sample')
        return frame.seed
    alpha, count, pixels = result
    frame.report.update(small_tone=True, small_tone_sides=count, small_tone_pixels=pixels,
                        small_tone_prior=round(alpha, 6))
    return alpha
