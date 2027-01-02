"""从两支实测空间频率寻找同相位邻居，按纸色、噪声和边缘可信度限制降噪。"""
import math

import cv2
import numpy as np

import phase_strength
from phase_strength import _line_kernels, _measure, _paper_maps
from local_screen import _depth, unit


def offsets(fit, *, lite=False):
    """每对正负位移只存一次。两支波的相位差都要接近整周。"""
    period = fit.period
    # 单次降噪时允许跨更多个周期，以找到非整数网格上更接近同相的采样点。
    radius = min(21, math.ceil(4.15 * period)) if lite else min(16, math.ceil(2.8 * period))
    separation = .15 if lite else .28
    max_pairs = 12 if lite else 8
    y, x = np.mgrid[0:radius+1, -radius:radius+1]
    r = np.hypot(x, y)
    use = ((y > 0) | (x > 0)) & (r <= radius)
    xy = np.stack([x[use], y[use]], axis=1)
    waves = np.asarray(fit.waves)
    cycles = xy @ waves.T
    err = cycles - np.rint(cycles)
    cost = np.sum(err**2, axis=1) + (.032*r[use]/period)**2
    pairs = []
    for j in np.argsort(cost, kind='stable'):
        dx, dy = map(int, xy[j])
        if np.max(abs(err[j])) > .115 or not np.rint(cycles[j]).any():
            continue
        # 同一方向只取最可靠的一对。优先短距离，允许跨数个周期。
        if any(abs(dx*v-dy*u) < separation*math.hypot(dx,dy)*math.hypot(u,v)
               for u,v,_ in pairs):
            continue
        pairs.append((dx, dy, tuple(err[j])))
        if len(pairs) == max_pairs:
            break
    return pairs if len(pairs) >= 2 else []


def _shift(a, dx, dy):
    # 非循环平移。越过图像或选区的样本由同样平移的有效掩码剔除。
    out = np.zeros_like(a)
    h, w = a.shape
    if abs(dx)>=w or abs(dy)>=h:
        return out
    x0, x1 = max(0,-dx), min(w,w-dx)
    y0, y1 = max(0,-dy), min(h,h-dy)
    out[y0:y1,x0:x1] = a[y0+dy:y1+dy,x0+dx:x1+dx]
    return out


def _coverage(active, depth, valid, limit, report):
    """边界可双向取样，写回仍受原始覆盖率、前景锁定和轮廓限制。"""
    inside = valid & (active>0)
    if limit is not None:
        inside &= limit>0
    usable = inside | (valid & (depth < -1.7))
    # 无边缘模式沿反算的柔边自然衰减。分区模式还要确认局部透过率拟合可靠。
    blend = unit((depth+1.55)/1.75) * inside
    if report['block_type_used']=='edge':
        confidence = float(report.get('profile_confidence',0.))
        trust = float(unit((confidence-.1)/.6))
        blend *= trust+(1.-trust)*unit(depth/4.)
    if limit is not None:
        blend *= limit
    return usable.astype('f'), blend


def _average(src, usable, pairs, coeff, sigma, noise, period, *, lite=False, strip=False):
    """逐方向比较笔画所在的小块。只校正剩余的相位差，不对高频点阵做双线性插值。"""
    a,b,c,d = coeff
    size = 2*max(1,round(period*.4))+1
    total = np.zeros_like(src)
    delta = np.zeros_like(src)
    # 局部尺度过大常来自轮廓或亮度台阶，不能随之无限放宽容差。
    if lite:
        scale = np.clip((sigma+.35*noise)/7., .6, 1.42)
        self_weight = 1./scale**.55
        distance = .033
    else:
        scale = np.clip((sigma+.35*noise)/9., .5, 1.42)
        self_weight = 1.5/scale**.8
        distance = .045
    for dx,dy,phase in pairs:
        u,v = 2*math.pi*np.array(phase)
        even = (math.cos(u)-1)*a + (math.cos(v)-1)*c
        odd = math.sin(u)*b + math.sin(v)*d
        trust = math.exp(-3.5*(phase[0]**2+phase[1]**2)-distance*(dx*dx+dy*dy)/period**2)
        for sign in (-1,1):
            shift = (sign*dx,sign*dy)
            diff = _shift(src,*shift) - src - (even+sign*odd)
            # In a two-period strip, a crossing stroke can occupy part of
            # every comparison patch. Bound its leverage on the patch score,
            # but still reject an actual stroke at the central sample.
            patch = np.clip(diff, -36., 36.) if strip else diff
            mean = cv2.blur(patch,(size,size))
            mse = cv2.blur(patch*patch,(size,size))
            weight = trust * _shift(usable,*shift)
            weight /= 1. + (mse/(475.*scale**1.6))**2
            weight /= 1. + (mean/(14.*scale**.65))**4
            weight /= 1. + (diff/(39.*scale**.65))**4
            if strip:
                weight *= unit((48.-np.abs(diff))/22.)
            delta += weight*diff
            total += weight
    return unit((total-.45)/1.45)*delta/(total+self_weight)


def refine(base, mask, fits, bar, keep, alpha, limit, report, *, continuous=False, lite=False,
           interior_updates=None, verified_strip=False, verified_outer=None, trace=None,
           raw_reference=None, gap_updates=None, small_minimum=None, predict_lattice=False,
           screen_state=None, strip_recheck=False):
    report.update(phase_pixels=0, phase_grids=[])
    if continuous:
        report.update(phase_rim_pixels=0, phase_paper_pixels=0)
    def skip(reason):
        if screen_state is not None and not verified_strip and reason in ('geometry','core_short'):
            screen_state.short_core = True
        if trace is not None:
            for step in ('phase','phase_strength','adaptive'):
                trace.reasons[step]=reason
        return base
    thickness = min(bar[-2:])
    budget = None
    if verified_strip and verified_outer is not None and len(fits)==1:
        from thin_strip import phase_budget
        budget = phase_budget(bar[3:],fits[0].period)
    if not 0. < alpha < 1. or (thickness < 6.5 and budget is None):
        return skip('geometry')
    depth = _depth(base.shape,bar)
    if not verified_strip:
        if interior_updates is not None and lite and continuous and len(fits)==1:
            # Fewer than three periods can still support ordinary phase
            # filtering if a full row survives the rim exclusion on both sides.
            if thickness < 3.*fits[0].period:
                # Fractional support avoids counting a partially covered row
                # as a full one on horizontal and vertical strips.
                margin = 4.
                interior = unit(depth[keep]-margin+.5)*(mask[keep]>.97)
                if limit is not None:
                    interior *= limit[keep]>.95
                if interior.sum()<max(12.,max(bar[-2:])-2.*margin):
                    return skip('core_short')
        elif thickness < 9.:
            # Retain historical support for the other modes.
            return skip('geometry')
    valid = np.zeros(base.shape,bool)
    valid[keep] = True
    if continuous:
        usable,fade = _coverage(mask,depth,valid,limit,report)
        if lite:
            # 框外像素未经反算放大。仅提高候选权重，亮度和笔画差异仍由 _average 检查。
            usable[depth < -1.7] *= 3.
        inner = fade>0.
    else:
        inner = valid & (depth>2.) & (mask>.97)
        if limit is not None:
            inner &= limit>.95
        usable = inner.astype('f')
        fade = unit((depth-3.)/1.8)*inner
        if limit is not None:
            fade *= unit((cv2.distanceTransform(inner.astype('uint8'),cv2.DIST_L2,5)-1.)/1.8)
    outer = valid & (depth < -4.) & (depth > -26.) & (mask<=0.)
    if trace is not None:
        trace.facts.update(phase_inner=int(inner.sum()),phase_outer=int(outer.sum()))
    required = min(48,budget[2]) if budget else 48
    if small_minimum is not None:required=min(48,small_minimum)
    sections = report.get('strip_phase_sections') if budget else None
    if sections and sum(sections)==1:
        required = min(48,max(20,(budget[2]+1)//2))
    if outer.sum()<48 or inner.sum()<required:
        return skip('coverage_short')
    src = np.ascontiguousarray(base,dtype='f')
    precision = .289/max(.06,1.-alpha)
    if continuous:
        on_paper = np.zeros(src.shape,bool)
        maps = _paper_maps(src,inner)
    best = np.zeros_like(src)
    adjustment = np.zeros_like(src)
    if trace is not None:trace.facts['phase_offsets']=0
    sample = _average
    if strip_recheck:
        from functools import partial
        sample = partial(_average, strip=True)
    for fit in fits:
        pairs = offsets(fit,lite=lite)
        if not pairs:
            continue
        if trace is not None:trace.facts['phase_offsets']+=len(pairs)
        plan=phase_strength.evaluate(src,fit,outer,precision,pairs,sample,usable,depth,
            fade,valid,maps if continuous else None,best,report,continuous=continuous,lite=lite,
            allow_regular=not sections and continuous and lite and len(fits)==1 and interior_updates is not None,
            verified_outer=verified_outer,trace=trace,predict_lattice=predict_lattice)
        if plan is None:
            continue
        if plan.late is not None:
            interior_updates.append(plan.late)
        use=plan.use
        if not use.any():
            continue
        if gap_updates is not None:
            import phase_gaps
            phase_gaps.propose(raw_reference,src,depth,fade,outer,fit,pairs,plan,
                               precision,report,gap_updates,trace)
        if continuous:
            on_paper[use]=plan.paper[use]
        adjustment[use]=(plan.delta*plan.strength*fade)[use]
        best[use]=plan.context[use]
        report['phase_grids'].append(dict(period=round(float(fit.period),4),
            offsets_xy=[[dx,dy] for dx,dy,_ in pairs]))
    if not np.any(adjustment):
        if trace is not None and not trace.facts['phase_offsets']:
            return skip('limit_direction')
        return base
    if lite:
        adjustment *= unit((src-24.)/32.)
    if sections:
        # Keep the auxiliary pass local and bounded near strokes. Do not
        # apply page-wide calibration to a segment with its own evidence.
        cap = 8.*fade
        adjustment = np.clip(adjustment,-cap,cap)
    elif report.get('page_screen_peers') and len(fits)==1:
        from page_screen import blend
        weight = blend(src,adjustment,depth,fade,fit,pairs,plan.coeff,plan.amp,outer,report)
        report['page_screen_weight'] = round(float(weight),4)
        if trace is not None:trace.phase_weights[0] *= weight
        if (interior_updates is not None and raw_reference is not None
                and continuous and lite and 0.<weight<1.):
            late=phase_strength.verify_interior(raw_reference,src,depth,fade,outer,
                                               fit,plan,adjustment,weight,trace)
            if late is not None:
                interior_updates.append(late)
                report['page_interior_verified']=True
        adjustment *= weight
    out = np.where(adjustment!=0.,np.clip(base+adjustment,0.,255.),base)
    changed = np.rint(out)!=np.rint(base)
    report['phase_pixels'] = int(changed.sum())
    if continuous:
        report['phase_rim_pixels'] = int(np.count_nonzero(changed & (depth<3.)))
        report['phase_paper_pixels'] = int(np.count_nonzero(changed & on_paper))
    return out
