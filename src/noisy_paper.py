"""为网点模式漏过的强噪声白底提供补偿。用同一截面的框外白纸校准，限制在连通亮区。"""
import pixel_trace as audit
import cv2
import numpy as np

from local_screen import _depth, unit
from phase_screen import _line_kernels, _shift
from white_restore import _along_normal, _blur


def _unfitted(hp, energy):
    """网格未检出时，检查多个方向上的重复性。避免将浅色条纹当作随机颗粒。"""
    best = np.zeros_like(hp)
    for lag in range(2,8):
        for dx,dy in ((lag,0),(0,lag),(lag,lag),(-lag,lag)):
            other = _shift(hp,dx,dy)
            cross = _blur(hp*other,9)
            correlation = cross**2/((energy+1.)*(_shift(energy,dx,dy)+1.))
            np.maximum(best,correlation,out=best)
    return best


def _phase(src, fits):
    # 用局部高频能量归一化，避免把偶然的大振幅当成有序网点。
    hp = src-_blur(src,3)
    energy = _blur(hp*hp,9)
    if not fits:
        return _unfitted(hp,energy)
    y,x = np.indices(src.shape, dtype='f')
    best = np.zeros_like(src)
    for fit in fits:
        power = np.zeros_like(src)
        for fx,fy in fit.waves:
            phi = (2.*np.pi)*(x*fx+y*fy)
            power += _blur(hp*np.cos(phi),9)**2+_blur(hp*np.sin(phi),9)**2
        np.maximum(best,2.*power/(energy+1.),out=best)
    return best


def _anchors(labels, depth, paper, tone, grain, edge):
    # 远、近两排框外样本都要是平坦白纸，框内两排都要有持续亮度差。
    start = 6 if edge else 4
    y,x = np.nonzero((labels>0) & (abs(depth-start)<.5))
    if len(x)<8:
        return {}
    sample = _along_normal(depth,y,x)
    a,b,c,d = sample(-10),sample(-6),(y,x),sample(start+5)
    keys = labels[c]
    ok = paper[a] & paper[b] & (depth[a]<-8.) & (abs(tone[a]-tone[b])<3.)
    ok &= (labels[d]==keys) & (depth[d]>start+3.) & (abs(tone[c]-tone[d])<10.)
    ref = .5*(tone[a]+tone[b])
    gap = ref-.5*(tone[c]+tone[d])
    # 亮度落差很明显时，允许中等强度的颗粒参与，不依赖最高噪声档。
    floor = np.clip(8.-.25*gap,3.8,6.)
    ok &= (gap>5.) & (gap<32.) & (grain[d]>floor) & (grain[c]>.8*floor)
    anchors = {}
    counts = np.bincount(keys[ok])
    if audit.active() is not None and counts.max(initial=0)<8:
        audit.facts(noisy_pairs=int(counts.max(initial=0)))
        audit.reason('noisy','noisy_short')
    for key in np.flatnonzero(counts>=8):
        use = ok & (keys==key)
        shift = float(np.median(gap[use]))
        if np.median(abs(gap[use]-shift))>max(3.,shift*.35):
            continue
        anchors[int(key)] = (float(np.median(ref[use])),shift,int(use.sum()))
    return anchors


def _continue_rim(delta, src, depth, inside, paper, support, ref, step, phase, ridge, limit):
    """只在法线上同时确认内外纸白时，衔接已反算的柔边与内侧白底。"""
    y,x = np.nonzero(inside & (depth<2.6) & (src>208.))
    if len(x)<8:
        return
    at = _along_normal(depth,y,x)
    a,b = at(-6.),at(4.)
    same = paper[a] & (depth[a]<-4.) & (depth[b]>3.) & (step[b]>0.)
    same &= (abs(src[a]-ref[b])<6.) & (support[b]>.22)
    if np.count_nonzero(same)<6:
        return
    p = y[same],x[same]
    q = b[0][same],b[1][same]
    # 根据已恢复的内侧强度过渡。外侧低覆盖率处衰减，绝不越过原有蒙版。
    strength = unit((depth[p]+1.5)/1.1)*unit((2.6-depth[p])/1.5)
    strength *= unit((src[p]-208.)/18.)*unit((23.-ridge[p])/10.)*unit((.23-phase[p])/.10)
    strength *= unit(support[q]/.75)
    if limit is not None:
        strength *= limit[p]
    lift = np.clip(ref[q]-src[p],0.,step[q]+14.)*strength*.94
    delta[p] = np.maximum(delta[p],lift)


def refine(base, active, bar, keep, alpha, fits, limit, report):
    if not .06<alpha<.91 or min(bar[-2:])<15.:
        audit.reason('noisy','geometry')
        return base
    edge = report['block_type_used']=='edge'
    if edge and report.get('profile_confidence',0.)<.28:
        return base
    valid = np.zeros(base.shape,bool)
    valid[keep] = True
    depth = _depth(base.shape,bar)
    inside = valid & (active>0.) & (depth>-1.50)
    if limit is not None:
        inside &= limit>0.
    if np.count_nonzero(inside & (base>240.))<48:
        return base
    src = np.ascontiguousarray(base,dtype='f')
    low = _blur(src,3)
    tone = _blur(low,7)
    # 浮点滑窗偶尔产生极小负值。保留 v1.7 的无效样本语义，避免对负数开方。
    energy = _blur((src-low)**2,5)
    grain = np.sqrt(energy, where=energy >= 0., out=np.full_like(energy, np.nan))
    spread = np.sqrt(np.maximum(0.,_blur(low*low,7)-tone*tone))
    complete = cv2.erode(valid.astype('uint8'),np.ones((9,9),'uint8'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    paper = complete & (active<=0) & (depth < -3.) & (depth > -14.)
    paper &= (tone>246.) & (grain<3.) & (spread<3.)
    candidates = inside & (tone>215.) & (spread<16.) & (grain<31.)
    if paper.sum()<24 or np.count_nonzero(candidates & (grain>4.))<64:
        return base
    phase = _phase(src,fits)
    # 在未被色块污染的一侧辨认浅网点。即使振幅很低，稳定的周期仍能排除它。
    paper &= phase<.16
    # 连通性允许白纸中夹有窄线，真正提亮时再逐像素检查纹理和笔画。
    candidates &= phase<.27
    count,labels = cv2.connectedComponents(candidates.astype('uint8'),connectivity=8)
    anchors = _anchors(labels,depth,paper,tone,grain,edge)
    if not anchors:
        return base
    levels = np.zeros(count,'f')
    steps = np.zeros(count,'f')
    samples = 0
    for key,(ref,gap,n) in anchors.items():
        levels[key],steps[key] = ref,gap
        samples += n
    ref = levels[labels]
    step = steps[labels]
    # 要求邻域中确有足够亮点。叠加亮度、噪声、相位和线条证据，避开连续灰阶。
    highlights = _blur((src>=np.maximum(ref-4.,242.)).astype('f'),7)
    support = unit((highlights-.04)/.12)*unit((tone-ref+step+11.)/8.)
    support *= unit((.245-phase)/.085)*unit((grain-4.)/4.)*unit((28.-grain)/9.)
    support *= unit((15.-spread)/6.)*unit((ref-tone-1.)/4.)
    support *= (step>0.)
    support = cv2.GaussianBlur(support,(0,0),.7)
    # 方向响应还要在笔画两侧延续，避免将单个深色颗粒误作连续细线。
    ridge = np.zeros_like(src)
    track = np.zeros_like(src)
    kernels = _line_kernels()
    for i,k in enumerate(kernels):
        response = -cv2.filter2D(src,-1,k)
        np.maximum(ridge,response,out=ridge)
        theta = i*np.pi/len(kernels)
        dx,dy = int(round(4*np.cos(theta))),int(round(4*np.sin(theta)))
        continued = np.minimum(_shift(response,dx,dy),_shift(response,-dx,-dy))
        np.maximum(track,np.minimum(response,continued),out=track)
    strength = unit((np.clip(1.95*grain,16.,25.)-ridge)/7.)
    strength *= 1.-.65*unit((track-5.)/5.)*unit((ridge-7.)/6.)*unit((tone-src)/11.)
    # 连续暗像素保留，四周明亮的孤立暗点可适度回补。
    dark = (src<ref-47.).astype('f')
    neighbors = cv2.boxFilter(dark,-1,(3,3),normalize=False)-dark
    # 较大邻域仍有成片的深色或长线响应时，按原画笔触保护。
    cluster = cv2.boxFilter(dark,-1,(5,5),normalize=False)-dark
    isolation = unit((3.-neighbors)/2.)*unit((5.-cluster)/2.)*unit((21.-ridge)/5.)
    line_density = cv2.boxFilter(((ridge>21.) & (src<ref-47.)).astype('f'),-1,(9,9),normalize=False)
    isolation *= unit((7.-line_density)/4.)
    strength *= unit((src-ref+60.+22.*isolation)/9.)*unit((.25-phase)/.08)
    strength *= unit((depth-1.)/2. if edge else (depth+.7)/1.6)
    if limit is not None:
        strength *= limit
    # 仅收缩偏暗残差。目标取自相邻纸面，绝不将整块区域填为纯白。
    delta = support*strength*np.minimum(np.maximum(ref-src,0.),step+37.+18.*isolation)*.95
    if not edge:
        _continue_rim(delta,src,depth,inside,paper,support,ref,step,phase,ridge,limit)
    use = inside & (delta>0.)
    out = base.copy()
    out[use] = np.minimum(255.,base[use]+delta[use])
    change = np.rint(out[use])-np.rint(base[use])
    pixels = int(np.count_nonzero(change))
    if not pixels:
        return base
    report.update(white_pixels=pixels,noisy_white_pixels=pixels,white_regions=len(anchors),
                  white_samples=samples,white_mean_lift=round(float(change.sum()/pixels),3))
    return out


def restore(base, active, bar, keep, alpha, fits, limit, report):
    """两路都从 v1.6 的原结果估计补偿，同一像素只选一次，避免重叠提亮。"""
    import white_restore
    mild_info = report.copy()
    noisy_info = report.copy()
    mild = white_restore.refine(base,active,bar,keep,alpha,fits,limit,mild_info)
    noisy = refine(base,active,bar,keep,alpha,fits,limit,noisy_info)
    audit.record('white',base)
    audit.record('noisy',base)
    report.update(white_pixels=0,white_mean_lift=0.,noisy_white_pixels=0)
    if mild is base and noisy is base:
        return base
    if mild is base:
        out = noisy
    elif noisy is base:
        out = mild
    else:
        from halftone_pipeline import choose_lift
        out = choose_lift(base,(mild,noisy))
    change = np.rint(out)-np.rint(base)
    pixels = int(np.count_nonzero(change))
    if not pixels:
        return base
    if audit.active() is not None:
        stronger=np.rint(noisy)>np.rint(mild)
        audit.record('white',out,~stronger)
        audit.record('noisy',out,stronger)
    report.update(white_pixels=pixels,white_mean_lift=round(float(change.sum()/pixels),3),
                  noisy_white_pixels=int(np.count_nonzero(np.rint(noisy)>np.rint(mild))),
                  paper_samples=mild_info.get('white_samples',0),
                  noisy_paper_samples=noisy_info.get('white_samples',0))
    return out
