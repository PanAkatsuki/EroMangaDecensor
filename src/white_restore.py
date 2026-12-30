"""沿选框边界估计连续白纸的亮度台阶，只在有框外依据的亮区补偿。"""
import cv2
import numpy as np
import pixel_trace as audit

from adaptive_screen import _kernels
from local_screen import _depth, unit
from phase_screen import _line_kernels


def _blur(x, n):
    return cv2.blur(x, (n,n))


def _pattern(src, fits):
    """每种局部网纹都可以否决提亮。两支基频的能量与方向无关。"""
    strength = np.zeros_like(src)
    for fit in fits:
        filters,_ = _kernels(fit.waves)
        power = np.zeros_like(src)
        for k in filters[:4]:
            power += cv2.filter2D(src,-1,k)**2
        np.maximum(strength, _blur(np.sqrt(.5*power),5), out=strength)
    return strength


def _along_normal(depth,y,x):
    """在参考矩形边缘的法线上取样。矩形几何独立于色块自身的柔边宽度。"""
    gy,gx = np.gradient(depth)
    def at(offset):
        shift = offset-depth[y,x]
        return (np.clip(np.rint(y+shift*gy[y,x]).astype(int),0,len(depth)-1),
                np.clip(np.rint(x+shift*gx[y,x]).astype(int),0,depth.shape[1]-1))
    return at


def _reference(labels, depth, valid, low, tone, paper, edge):
    """配对同一截面上的内外纸白，扣除原有的明暗坡度，再按连通区域汇总。"""
    # 分区边线较宽，取样点需离开原有描边。
    near = 5 if edge else 3
    y,x = np.nonzero((labels>0) & (abs(depth-near)<.5))
    if len(x)<10:
        audit.facts(white_near=len(x))
        audit.reason('white','white_short')
        return {}
    at = _along_normal(depth,y,x)
    a,b,c,d = at(-9),at(-4),(y,x),at(near+5)
    ok = (paper[b] & valid[a] & (depth[a]<-7.) & (depth[b]<-2.5) &
          (abs(low[a]-low[b])<5.) & (labels[d]==labels[c]) & (depth[d]>near+2.) &
          (abs(low[d]-low[c])<6.))
    # 只有贴着边界出现的向下跳变才提供证据。连续渐变的两侧斜率会抵消亮度差。
    gap = low[b]-low[c]
    trend = ((low[a]-low[b])+(low[c]-low[d]))*((4.+near)/10.)
    step = gap-trend
    ok &= (abs(trend)<6.) & (gap<15.) & (gap>-6.)
    refs = {}
    keys = labels[c]
    near_white = .5*(low[b]+tone[b])
    far_gap = low[b]-low[d]
    for key in np.flatnonzero(np.bincount(keys[ok])>=10):
        take = ok & (keys==key)
        n = int(take.sum())
        if np.count_nonzero(step[take]>1.)<.66*n:
            continue
        bias = float(np.median(step[take]))
        spread = float(np.median(abs(step[take]-bias)))
        if bias<1.45 or spread>max(1.8,.65*bias):
            continue
        # 目标亮度来自邻接纸面，补偿上限由两侧实测差给定。
        paper_level = float(np.median(near_white[take]))
        # 同相位邻居会先改善边界，深处仍可能偏灰。由第二排取样补足这部分差值。
        inner_gap = float(np.median(far_gap[take]))
        shift = min(10.,max(bias,inner_gap),float(np.median(gap[take]))+1.75)
        if shift>1.3:
            refs[int(key)] = (paper_level,shift,n)
    return refs


def _rim(src, low, tone, depth, paper, inside, target, step, dots, ridge, limit):
    """仅在同一法线上内外均为白纸时，将内部测得的补偿延续到柔边。"""
    rim = inside & (depth<3.8) & (src>227.)
    y,x = np.nonzero(rim)
    if not len(x):
        return None
    sample = _along_normal(depth,y,x)
    a,b = sample(-4.),sample(4.)
    good = paper[a] & (depth[b]>3.) & (step[b]>0.) & (dots[b]<1.9)
    good &= (abs(tone[b]+step[b]-target[b])<4.) & (abs(low[a]-target[b])<4.)
    if good.sum()<8:
        return None
    y,x = y[good],x[good]
    b = b[0][good],b[1][good]
    # 只传递平滑的亮度缺口，不搬移局部纹理。跨越深色笔画或强网纹时退出。
    lift = np.zeros_like(src)
    gap = target[b]-low[y,x]
    lift[y,x] = np.clip(gap+.6,0.,np.minimum(11.,step[b]+4.))
    lift = cv2.GaussianBlur(lift,(0,0),.7)
    weight = unit((depth+1.55)/1.25)*unit((3.8-depth)/1.6)
    weight *= unit((src-227.)/10.)*unit((3.6-dots)/1.5)*unit((12.-ridge)/6.)
    if limit is not None:
        weight *= limit
    change = np.minimum(np.maximum(target[b]+.65-src[y,x],0.),lift[y,x]*weight[y,x])
    return y,x,change


def refine(base, active, bar, keep, alpha, fits, limit, report):
    """在同相位处理和网纹校准之后补偿白底。没有证据时逐像素沿用原结果。"""
    report.update(white_pixels=0,white_regions=0,white_samples=0,white_mean_lift=0.)
    if not .06<alpha<.91 or min(bar[-2:])<12.:
        audit.reason('white','geometry')
        return base
    edge = report['block_type_used']=='edge'
    if edge and report.get('profile_confidence',0.)<.28:
        return base
    depth = _depth(base.shape,bar)
    valid = np.zeros(base.shape,bool)
    valid[keep] = True
    inside = valid & (active>0) & (depth>-1.55)
    if limit is not None:
        inside &= limit>0.
    outside = valid & (depth < -2.5) & (depth > -16.) & (active<=0)
    if np.count_nonzero(inside & (base>235.))<48 or np.count_nonzero(outside & (base>244.))<32:
        return base
    src = np.ascontiguousarray(base,dtype='f')
    low = _blur(src,3)
    tone = _blur(low,7)
    scatter = np.sqrt(np.maximum(0.,_blur(low*low,7)-tone*tone))
    grain = np.sqrt(np.maximum(0.,_blur((src-low)**2,5)))
    measured = cv2.erode(valid.astype("uint8"),np.ones((7,7),np.uint8))>0
    paper = outside & measured & (tone>244.) & (scatter<3.8) & (grain<5.)
    if np.count_nonzero(paper)<32:
        return base
    dots = _pattern(src,fits)
    paper &= dots<2.4
    pool = inside & (tone>234.) & (scatter<5.) & (grain<8.) & (dots<3.1)
    if pool.sum()<48 or paper.sum()<32:
        return base
    count,labels = cv2.connectedComponents(pool.astype('uint8'),connectivity=8)
    refs = _reference(labels,depth,valid,low,tone,paper,edge)
    if not refs:
        return base
    levels = np.zeros(count,dtype='f')
    steps = np.zeros(count,dtype='f')
    for key,(level,step,n) in refs.items():
        levels[key],steps[key] = level,step
        report['white_samples'] += n
    report['white_regions'] = len(refs)
    target = levels[labels]
    step = steps[labels]
    gap = target-tone
    # 补偿平坦白区的低频偏暗。比预期白底明显更暗的部分按原画阴影处理。
    flat = unit((4.8-scatter)/2.3)*unit((7.5-grain)/3.5)
    flat *= unit((3.-dots)/1.5)*unit((tone-(target-step)+6.)/4.5)
    flat *= unit((step-1.3)/2.)*unit((gap-.4)/1.8)
    # 先限制亮度场，再保护深色像素和连贯浅线。避免模糊原图或向阴影扩散。
    lift = flat*np.minimum(step+1.35,np.maximum(0.,gap+.65))
    lift = cv2.GaussianBlur(lift,(0,0),1.05)
    ridge = np.zeros_like(src)
    for k in _line_kernels():
        np.maximum(ridge,abs(cv2.filter2D(src,-1,k)),out=ridge)
    guard = unit((np.clip(1.2*grain,4.,7.)+3.-ridge)/3.)
    guard *= unit((src-tone+11.)/6.) * unit((3.1-dots)/1.)
    fade = unit((depth+.8)/1.9)*np.sqrt(np.clip(active,0.,1.))
    if edge:
        fade *= unit((depth-1.2)/2.)
    if limit is not None:
        fade *= limit
    # 在可靠纸面上回补被高亮截断的灰度；保留小幅纸纹，单个像素提亮不超过 12 级。
    allowance = .45*np.clip(tone-src,0.,4.)*flat
    delta = np.minimum(np.maximum(target+.65-src,0.),np.minimum(lift+allowance,12.)*guard*fade)
    if not edge:
        extent = _rim(src,low,tone,depth,paper,inside,target,step,dots,ridge,limit)
        if extent is not None:
            y,x,amount = extent
            delta[y,x] = np.maximum(delta[y,x],amount)
    use = inside & (delta>0.)
    if not use.any():
        return base
    out = base.copy()
    out[use] = np.minimum(255.,base[use]+delta[use])
    change = np.rint(out[use])-np.rint(base[use])
    pixels = int(np.count_nonzero(change))
    if not pixels:
        return base
    report.update(white_pixels=pixels,white_mean_lift=round(float(change.sum()/pixels),3))
    return out
