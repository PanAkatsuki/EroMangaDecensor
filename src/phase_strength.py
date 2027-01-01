"""One phase blend decision per lattice. Both weights share one neighbor estimate."""
from dataclasses import dataclass
from functools import lru_cache
import math

import cv2
import numpy as np
import adaptive_screen as spectral
from adaptive_screen import _blur
from local_screen import unit
from phase_regular import _coherence, _directions, _scatter, _near_gain, local_reference
from phase_regular import _pair_errors, split_agreement


def _reference(tone, amp, sigma, quality, outer, floor=.28):
    """按纸色估计框外残差。稀疏档合并邻近灰度，避免浅网点只剩强信号样本。"""
    ok = outer & (quality > floor) & (amp > 2.)
    if ok.sum() < 36:
        return None
    t, s = tone[ok], sigma[ok]
    levels = np.arange(0, 257, 8)
    noise, support = [], []
    for level in levels:
        local = s[abs(t-level) < 16]
        noise.append(float(np.median(local)) if len(local) else 0.)
        support.append(min(1., len(local)/32.))
    return (np.interp(tone,levels,noise).astype('f'),
            np.interp(tone,levels,support).astype('f'))


def _measure(src, fit, outer, precision, continuous=False, *, lite=False, verified_outer=None):
    kernels, factor = spectral._kernels(fit.waves)
    a,b,c,d,pred = (cv2.filter2D(src,-1,k) for k in kernels)
    tone = spectral._blur(src,fit.period)
    amp = np.sqrt(.5*(a*a+b*b+c*c+d*d))
    sigma = np.sqrt(spectral._blur((pred-src)**2,fit.period))/factor
    weak = np.minimum(a*a+b*b,c*c+d*d)
    quality = weak/(amp**2+sigma**2+1.)
    background = _reference(tone,amp,sigma,quality,outer)
    if background is None and verified_outer is not None:
        # Only the narrow exterior band already verified on both axes may
        # supply a lower-contrast reference. Keep the sample and tone checks.
        background = _reference(tone,amp,sigma,quality,verified_outer,floor=.16)
    if background is None and not continuous:
        return None
    if background is None:
        noise = support = np.zeros_like(tone)
    else:
        noise, support = background
    floor = np.sqrt(noise**2+precision**2)
    # 仅在相近亮度的框外网点比当前区域干净时介入。低对比度网点会被
    # 噪声淹没，用较宽邻域检测两支波是否都持续存在。
    context = cv2.GaussianBlur(quality,(0,0),max(2.,1.6*fit.period))
    evidence = unit((context-.021)/.045)*unit((amp-.3)/1.45)
    if lite:
        # 此时输入还未做频谱降噪。按当前区域相对同纸色背景的超额起伏决定参与程度。
        support = np.sqrt(support)
        excess = unit((sigma-floor-.18)/(.23*floor+.8))
    else:
        excess = unit((sigma-1.05*floor-.3)/(.36*floor+1.))
    strength = support * excess * evidence * unit((tone-36.)/45.)
    return strength, context, (a,b,c,d), sigma, noise, amp


@lru_cache(maxsize=1)
def _line_kernels():
    """沿笔画方向取样，并与两条平行的窄带比较。每个核的直流响应为零。"""
    y, x = np.mgrid[-5:6,-5:6]
    kernels = []
    for angle in np.arange(12)*np.pi/12:
        c,s = math.cos(angle), math.sin(angle)
        t = x*c+y*s
        n = y*c-x*s
        along = np.clip(4.8-abs(t),0.,1.)
        center = np.maximum(0.,1.-abs(n))*along
        sides = np.maximum(0.,1.45-abs(abs(n)-2.5))*along
        kernels.append((center/center.sum()-sides/sides.sum()).astype('f'))
    return kernels


def _paper_maps(src, inner):
    """检测平坦纸面及其中连续的浅色笔画。每个框共用一次方向分析。"""
    low = cv2.blur(src,(3,3))
    tone = cv2.blur(low,(7,7))
    variance = np.maximum(0.,cv2.blur(low*low,(7,7))-tone*tone)
    scatter = np.sqrt(variance)
    grain = np.sqrt(np.maximum(0.,cv2.blur((src-low)**2,(5,5))))
    flat = unit((tone-218.)/21.) * unit((7.-scatter)/3.5)
    if np.count_nonzero((flat>0) & inner)<16:
        return None
    score = np.zeros_like(src)
    for kernel in _line_kernels():
        np.maximum(score,abs(cv2.filter2D(src,-1,kernel)),out=score)
    ridge = cv2.dilate(score,cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)))
    floor = np.clip(1.18*cv2.blur(grain,(9,9)),5.,8.)
    protect = unit((ridge-floor)/3.)
    return grain,flat*(1.-protect)


def _paper(maps, outer, precision):
    """从明亮平坦的纸面估计底噪，保留与框外相近的起伏。"""
    if maps is None:
        return 0.
    grain, flat = maps
    samples = grain[outer & (flat>.8)]
    if len(samples)<32:
        return 0.
    # 浅网纹会抬高高频能量，估计底噪时优先参考波动较小的纸面。
    floor = math.hypot(float(np.percentile(samples,35)),precision)
    gain = np.clip(1.-(floor/np.maximum(grain,.1))**2,0.,.90)
    gain *= unit((grain-floor-.45)/1.6)
    return gain * flat


def calibrate(src, depth, fade, fit, pairs, coeff, sigma, amp, strength, delta, outer, precision, report, trace=None):
    def keep(cause):
        if trace is not None:trace.facts['phase_limit']=cause
        return strength

    axes = _directions(pairs)
    local = local_reference(fit)
    if len(axes)<2 or fit.votes<max(4, .18*fit.windows):
        return keep('direction')
    core = (depth>3.) & (fade>.99)
    if core.sum()<128 or np.all(strength[core]>.99):
        return keep('core')
    a,b,c,d = coeff
    quality = np.minimum(a*a+b*b,c*c+d*d)/(amp*amp+sigma*sigma+1.)
    tone = _blur(src,fit.period)
    stable = (quality>.30)&(amp>8.)&(tone>70.)&(tone<235.)
    sample = core&stable
    if sample.sum()<max(120, .40*core.sum()):
        return keep('stable')
    center = float(np.median(tone[sample]))
    level = float(np.median(amp[sample]))
    match = stable & (abs(tone-center)<12.) & (abs(amp-level)<.25*level)
    inside = core & match
    outside = outer & match
    if trace is not None:
        trace.facts.update(phase_in=int(inside.sum()),phase_out=int(outside.sum()))
    # Keep full-size reference decisions intact. A short local strip can have
    # many pairs along one axis but few across it. Count both independently.
    regular_min=90 if local else 120
    outer_count=int(outside.sum())
    if inside.sum()<120 or outer_count<(48 if local else regular_min):
        return keep('samples')
    detail=src-tone
    references=[_pair_errors(detail,coeff,axis,outside,1) for axis in axes]
    counts=[len(e) if e is not None else 0 for e in references]
    sparse=local and (outer_count<regular_min or min(counts)<40)
    if trace is not None:
        trace.facts.update(phase_sparse=sparse,phase_pairs=counts)
    required=.97 if sparse else (.94 if local else .90)
    agreement = _coherence(coeff,fit.waves,inside,outside)
    if trace is not None:
        trace.facts.update(phase_agreement=float(agreement),phase_required=required)
    if agreement < required:
        return keep('agreement')
    if sparse:
        # Require at least six repeated cells, plus two cells of pairs on
        # each axis. Long periods need more pixels than fine grids do.
        cell=1./max(abs(float(np.linalg.det(fit.waves))),1.e-6)
        if outer_count<6.*cell or min(counts)<max(16.,2.*cell):
            return keep('pairs')
        split=split_agreement(coeff,fit,inside,outside)
        if trace is not None:trace.facts['phase_split']=float(split)
        if split<.96:
            return keep('split_weak')
    elif min(counts)<40:
        return keep('pairs')
    current = detail+delta*strength*fade
    ratios = []
    for axis,errors in zip(axes,references):
        observed = _scatter(current,coeff,axis,inside)
        if observed is None:
            return keep('pairs')
        ref=float(np.median(errors))
        if sparse:
            # Raise the target by the uncertainty of the small sample so the
            # gain search stops sooner instead of smoothing to a lucky median.
            ref+=float(np.median(abs(errors-ref)))/math.sqrt(len(errors))
        ratios.append((observed,ref))
    # Excess must persist in both directions. A stroke alone often only
    # disagrees across the stroke, and nearly flat patterns have rounding noise.
    excess = min((value-ref)/max(1.,2.*precision,.20*ref) for value,ref in ratios)
    if trace is not None:trace.facts['phase_axes']=ratios
    if excess<=.25:
        return keep('balanced')
    confidence = unit((excess-.25)/.90) * unit((agreement-.90)/.075)
    weight = unit((depth-3.)/max(1.5,fit.period*.6))
    weight *= unit((quality-.24)/.20) * unit((20.-abs(tone-center))/9.)
    weight *= unit((.36-abs(amp-level)/level)/.16)
    weight *= unit((src-55.)/24.) * unit((252.-src)/18.)
    weight *= (fade>.99)
    if local:
        if sparse:
            # Only the matched texture qualifies. Don't extend this extra
            # correction onto nearby strokes, gradients or bare paper.
            weight*=inside
        extra = delta*fade*(1.-strength)*weight
        gain = _near_gain(current,extra,coeff,axes,inside,ratios)
        if gain<=0.:
            return keep('local')
        confidence = min(confidence,gain)
        report['near_phase_samples'] = int(outside.sum())
        if sparse:
            report.update(sparse_phase_pairs=counts,sparse_phase_split=round(float(split),4))
    adjusted = strength+(1.-strength)*weight*confidence
    report.update(phase_regular_agreement=round(agreement,4),
                  phase_regular_gain=round(float(confidence),4),
                  phase_regular_samples=int(np.count_nonzero(adjusted>strength+.01)))
    return adjusted


@dataclass
class Decision:
    # The earlier blend must be visible to edge/white measurements. The
    # remainder uses the same delta and is committed after those measurements.
    use: np.ndarray
    strength: np.ndarray
    context: np.ndarray
    delta: np.ndarray
    paper: np.ndarray | None
    coeff: tuple
    amp: np.ndarray
    late: tuple | None
    sigma: np.ndarray
    noise: np.ndarray


def evaluate(src,fit,outer,precision,pairs,sample,usable,depth,fade,valid,maps,best,
             report,*,continuous,lite,allow_regular,verified_outer,trace,predict_lattice=False):
    measured=_measure(src,fit,outer,precision,continuous,lite=lite,verified_outer=verified_outer)
    if measured is None:
        return None
    paper_wins=None
    strength, context, coeff, sigma, noise, amp = measured
    if continuous:
        # 网格区按局部剩余方差和框外噪声的比值限制强度。亮部即便
        # 只能测到极弱的周期，也可沿本框的同相位方向采样。
        floor2 = noise**2 + precision**2
        gain = np.clip(1.-floor2/np.maximum(sigma**2,.1),0.,1.)
        if lite:
            strength *= 1.-(1.-gain)*unit((fit.period-depth)/fit.period)*.45
        else:
            strength *= 1.-(1.-gain)*unit((fit.period*2.-depth)/fit.period)
        # 框外浅色网点也可能十分平整。用相同网格测得的振幅区分网点和纸白。
        paper = _paper(maps,outer & (amp<2.75),precision)
        light = paper * unit((4.5-amp)/2.8)
        context = np.maximum(context,light*.01)
        paper_wins = light>strength
        strength = np.maximum(strength,light)
    use=(strength*fade>.01) & (context>best)
    enough=np.count_nonzero(use)>=16
    if not enough and not allow_regular:
        return None
    delta=sample(src,usable,pairs,coeff,sigma,noise,fit.period,lite=lite)
    if predict_lattice and enough:
        from restoration.lattice import predict
        delta=predict(src,fit,depth,usable,fade,coeff,amp,sigma,noise,precision,
                      strength,delta,report)
    late=None
    if allow_regular:
        reference=outer
        if local_reference(fit):
            reference=valid & (depth < -1.7) & (depth > -max(7.,2.6*fit.period))
        target=calibrate(src,depth,fade,fit,pairs,coeff,sigma,amp,strength,delta,
                         reference,precision,report,trace)
        if target is not strength:
            pos=np.nonzero((target>strength) & (target*fade>.01) & (context>best))
            # Only subtract weight that will actually be applied now.
            extra=target[pos]-np.where(use[pos] & enough,strength[pos],0.)
            if trace is not None:
                trace.add_phase_weight(pos,extra*fade[pos]*unit((src[pos]-24.)/32.))
            extra *= delta[pos]*fade[pos]*unit((src[pos]-24.)/32.)
            late=pos,extra
    if not enough:
        use.fill(False)
    if trace is not None:
        trace.add_phase_weight(use,strength[use]*fade[use]*unit((src[use]-24.)/32.),primary=True)
    return Decision(use,strength,context,delta,paper_wins,coeff,amp,late,sigma,noise)


def verify_interior(raw,src,depth,fade,outer,fit,plan,adjustment,weight,trace):
    """Recover only the withheld part of a proven local filter, never a second pass.

    A peer can qualify the edge model. Require texture in both directions on
    this box itself before relaxing that model's conservative blending inside.
    """
    from phase_match import detect
    if detect(raw,depth,fade>.95,outer,[fit],trial_key='interior_trials') is None:
        return None
    # Fade in beyond the measured rim. Preserve dark strokes and clipped highlights.
    gain=(1.-weight)*unit((depth-3.)/max(1.,.5*fit.period))
    gain*=unit((src-55.)/24.)*unit((253.-src)/12.)
    pos=np.nonzero(plan.use & (fade>.99) & (gain>0.))
    if not pos[0].size:
        return None
    if trace is not None:
        trace.facts['phase_verified']=True
        trace.phase_weights[1][pos]+=gain[pos]*plan.strength[pos]*fade[pos]
    return pos,adjustment[pos]*gain[pos]
