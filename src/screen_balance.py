"""2.2 局部网纹测量和校准。只使用灰度信号、掩码和用户提供的选择范围。"""
import math
import cv2
import numpy as np
import adaptive_screen as spectral
import engine55 as classic


def compatible(grid, step):
    """检查两支谱峰沿两个坐标轴的整数位移误差，不能只比较标称周期。"""
    if not step or not grid:
        return False
    shift = np.asarray(grid.waves)*step
    return bool(np.all(abs(shift-np.rint(shift))<=.035) and
                np.all(abs(np.rint(shift))==1))


def _blur(a, sigma):
    return cv2.GaussianBlur(a, (0,0), sigma)


def _level(raw, dist, period, prior):
    """用掩码归一化的两侧均值估计透过率，避免取样时混入网点相位差。"""
    inside = dist > 2.15
    outside = dist < -2.15
    if inside.sum()<60 or outside.sum()<60:
        return prior, 0
    sigma = float(np.clip(period*1.12, 3.5, 7.))
    def side(keep):
        w = _blur(keep.astype('f'), sigma)
        return _blur(np.where(keep,raw,0).astype('f'),sigma)/np.maximum(w,1e-5), w
    core, ci = side(inside)
    ref, co = side(outside)
    valid = (abs(dist)<.85) & (ci>.13) & (co>.13) & (ref>95.)
    if valid.sum()<24:
        return prior, 0
    a = 1.-core[valid]/ref[valid]
    a = a[(a>.06)&(a<.95)&(abs(a-prior)<.065)]
    if len(a)<24:
        return prior, 0
    mid = np.median(a)
    scale = max(.0025, 1.4826*np.median(abs(a-mid)))
    stable = a[abs(a-mid)<min(2.4*scale, .022)]
    if len(stable)<max(20, .35*valid.sum()):
        return prior, 0
    # 同侧变化大或样本少时，保留原有的同页先验。
    strength = len(stable)/(len(stable)+10.)/(1.+(scale/.02)**2)
    delta = np.clip(stable.mean()-prior, -.025, .025)
    return float(np.clip(prior+delta*strength, .06, .95)), len(stable)


def _edge_model(raw, sides, win, alpha, grid):
    """用局部频率模型估计边缘附近的背景，只用来拟合边的位置与柔边宽度。"""
    dist = np.minimum.reduce(sides)
    estimate = np.minimum(raw/(1-alpha*win), 255.).astype('f')
    band = abs(dist)<2.05
    kernel = spectral._kernels(grid.waves)[0][-1]
    for _ in range(5):
        fitted = cv2.filter2D(estimate,-1,kernel)
        estimate[band] = np.clip(fitted[band],0.,255.)
    errors = _blur(np.where(band,0.,abs(fitted-estimate)),2.4)
    mask = np.ones_like(raw)
    offsets = []
    for idx, side in enumerate(sides):
        sites = (abs(side)<2.15)&(sides[idx-1]>3)&(sides[(idx+1)%4]>3)&(estimate>68)
        pos = side[sites]
        obs, ref = raw[sites], estimate[sites].astype(float)
        param = np.zeros(2)
        if len(obs)>=22:
            reliability = classic.unit((ref-60)/85)/(1.+(errors[sites]/14.)**2)
            # 在粗定位阶段放宽稳健核，随后收窄。正则项防止单点拉偏整条边。
            regular = np.diag((12500.,19000.))
            for cap in (48.,35.,26.,19.,16.,14.):
                width = classic.SIGMA+param[1]
                z = (pos-param[0])/width
                residual = obs-ref*(1.-alpha*classic.cdf(z))
                slope = ref*alpha*np.exp(-.5*z*z)/(math.sqrt(2.*math.pi)*width)
                jac = np.stack((slope,slope*z),axis=1)
                weighted = jac.T*(reliability/(1.+(residual/cap)**2))
                update = np.linalg.solve(weighted@jac+regular, weighted@residual-regular@param)
                param += np.clip(update,-.34,.34)
                param = np.clip(param,(-.95,-.23),(.95,.43))
        mask *= classic.cdf(np.clip((side-param[0])/(classic.SIGMA+param[1]),-5.,5.))
        offsets.append([round(float(param[0]),4),round(float(classic.SIGMA+param[1]),4)])
    return np.where(win>0,mask,0.),offsets


def solve(raw, bar, prior, manual, grid, report, *, edge_keep=None, edge_prior=None):
    sides, normals, win = classic.geometry(raw.shape,bar)
    dist = np.minimum.reduce(sides)
    if manual is not None:
        alpha = float(manual)
    else:
        old, _ = classic.exposure(raw,sides,normals,win,prior)
        alpha, count = _level(raw,dist,grid.period,float(old))
        report.update(level_samples=count, initial_opacity=round(float(old),6))
    if alpha<=0.:
        return raw.copy(),win,0.
    mask, offsets = _edge_model(raw,sides,win,alpha,grid)
    report['edge_fit_px'] = offsets
    inv = np.minimum(raw/(1.-alpha*mask),255.)
    if edge_keep is not None:
        from initial_edge import calibrate
        prior = inv
        from edge_bands import rectangle
        bands = rectangle(sides,bar,offsets,edge_keep,grid)
        inv = calibrate(raw,mask,inv,bands,alpha,grid,report)
        if edge_prior is not None and inv is not prior:
            pos = np.nonzero(inv!=prior)
            edge_prior.append((pos,prior[pos]))
    return np.where(win>0,inv,raw),win,alpha


def _stationary(src, mask, grid, report, inner, outer, tone, stable):
    """仅在同一种稳定纸纹内，用经独立区域验证的谐波估计剩余压缩噪声。"""
    iy,ix=np.nonzero(inner)
    oy,ox=np.nonzero(outer)
    if len(iy)<100 or len(oy)<240 or len(iy)>160000:
        return src
    a,b=np.asarray(grid.waves)
    freq=np.array([a,b,a+b,a-b,2*a,2*b,2*a+b,2*a-b,a+2*b,a-2*b,3*a,3*b])
    def design(y,x):
        phase=2*np.pi*(x[:,None]*freq[:,0]+y[:,None]*freq[:,1])
        return np.column_stack((np.ones(len(x)),np.cos(phase),np.sin(phase)))
    def robust_sd(x):
        return max(.6,float(np.median(abs(x-np.median(x))))*1.4826)
    # 以空间块留出验证区，避免把压缩残差当作网点形状。
    stride=max(1,len(ox)//3200)
    y,x=oy[::stride],ox[::stride]
    check=(x//8+2*(y//8))%4==0
    if check.sum()<42 or (~check).sum()<140:
        return src
    model=design(y,x)
    train=model[~check]
    values=src[y,x][~check]
    weights=np.ones_like(values)
    ridge=np.eye(model.shape[1])*len(values)*.00035
    ridge[0,0]=0
    for _ in range(3):
        lhs=train.T*weights
        coef=np.linalg.solve(lhs@train+ridge,lhs@values)
        differences=train@coef-values
        weights=1./(1.+(differences/(2.8*robust_sd(differences)+1.))**2)
    error=src[y,x][check]-model[check]@coef
    ref_sd=robust_sd(error)
    if ref_sd>max(4.,values.std()*.27) or abs(np.median(error))>4.:
        return src
    # 在框内再次验证，要求直流亮度、实际波形和相位均相符。
    stride=max(1,len(ix)//2200)
    y,x=iy[::stride],ix[::stride]
    obs=src[y,x]
    target=design(y,x)@coef
    residual=obs-target
    bias=np.median(residual)
    sd=robust_sd(residual)
    if sd<1.18*ref_sd or sd<1.4 or abs(bias)>8. or sd>max(5.,.46*obs.std()):
        return src
    strength=min(.88,1.-(ref_sd/sd)**2)
    y,x=np.nonzero((mask>0)&stable&(abs(tone-coef[0])<12.))
    out=src.copy()
    for start in range(0,len(y),4096):
        j,i=y[start:start+4096],x[start:start+4096]
        pix=src[j,i]
        shift=design(j,i)@coef+bias-pix
        weight=classic.unit((pix-18.)/40.)*classic.unit((255.-pix)/11.)
        weight/=1.+(shift/min(35.,3.3*sd))**4+((tone[j,i]-coef[0]-bias)/6.)**4
        out[j,i]+=strength*mask[j,i]*weight*np.clip(shift,-18.,18.)
    if report is not None:
        report['screen_stationary_pixels']=int(np.sum(np.rint(src)!=np.rint(out)))
    return out


def _amplitude(src, mask, grid, report, *, lite=False):
    """同相、相似灰度的背景可为减弱的网纹提供振幅参照。只调整已测得的基频。"""
    if report is not None:
        report.update(screen_gain=1.,screen_gain_pixels=0,screen_stationary_pixels=0)
    period = grid.period
    edge = max(3.,float(period))
    d_in = cv2.distanceTransform((mask>.98).astype('uint8'),cv2.DIST_L2,3)
    d_out = cv2.distanceTransform((mask<=0).astype('uint8'),cv2.DIST_L2,3)
    interior = d_in>edge
    exterior = (d_out>edge)&(d_out<edge+17)
    if min(interior.sum(),exterior.sum())<55:
        return src
    k,_ = spectral._kernels(grid.waves)
    data = np.asarray(src,dtype='f')
    a,b,c,d,pred = (cv2.filter2D(data,-1,t) for t in k)
    amp = np.sqrt((a*a+b*b+c*c+d*d)*.5)
    weak = np.minimum(a*a+b*b,c*c+d*d)
    tone = spectral._blur(data,period)
    resid = spectral._blur((data-pred)**2,period)
    stable = (weak>np.maximum(10.,resid))&(tone>65)&(tone<248)
    inner,outer = stable&interior,stable&exterior
    if min(inner.sum(),outer.sum())<48:
        return src
    center = np.median(tone[inner])
    inner &= abs(tone-center)<12.
    outer &= abs(tone-center)<12.
    if min(inner.sum(),outer.sum())<48:
        return src
    # 相位的一致性检查在共同的图像坐标系内进行，单向条纹和无关的区域不参与。
    def phases(keep):
        y,x = np.nonzero(keep)
        stride = max(1,len(x)//1536)
        y,x = y[::stride],x[::stride]
        values = []
        for (fx,fy),u,v in zip(grid.waves,(a,c),(b,d)):
            z = (u[y,x]-1j*v[y,x])*np.exp(-2j*np.pi*(x*fx+y*fy))
            values.append(np.mean(z/np.maximum(abs(z),1e-4)))
        return np.asarray(values)
    p,q = phases(inner),phases(outer)
    agreement = float(np.min((p*q.conj()).real))
    if agreement<.58:
        return src
    source,ref = np.median(amp[inner]), np.median(amp[outer])
    spread = max(np.median(abs(amp[inner]-source))/source,np.median(abs(amp[outer]-ref))/ref)
    if spread>.25 or not .75<ref/source<1.55:
        return src
    # 精简路径只在稳定、同相且确有衰减时补回部分振幅，不再拟合第二次波形。
    if lite and (agreement<.86 or spread>.16 or ref/source<=1.08):
        return src
    cap = .12 if lite else .34
    gain = float(min(cap,ref/source-1.)*min(1.,(agreement-.58)/.30)/(1.+(spread/.17)**2)) if ref/source>1.025 else 0.
    limit = np.clip((ref/np.maximum(amp,1.)-1.)+.04,0.,gain)
    weight = classic.unit((weak/(resid+1)-.8)/2.)*classic.unit((d_in-.2)/edge)
    weight *= classic.unit((data-25.)/42.)*classic.unit((254.-data)/12.)
    weight *= classic.unit((20.-abs(tone-center))/10.)/(1.+((amp-source)/(.35*source))**4)
    delta = mask*weight*limit*(a+c)
    out = np.clip(src+np.clip(delta,-18.,18.),0.,255.)
    if report is not None:
        report.update(screen_gain=round(1.+gain,4),screen_gain_pixels=int(np.sum(np.rint(src)!=np.rint(out))))
    if not lite and agreement>.86 and spread<.16:
        return _stationary(out,mask,grid,report,inner,outer,tone,stable)
    return out


def _ink(src, mask, grid, report):
    """只在连贯的深色笔画内部抑制压缩抖动。邻域限于同一墨色，避免把纸色带入线条。"""
    noise = report.get('screen_noise',0.)
    report['screen_ink_pixels']=0
    dark = src<56.
    active = dark & (mask>.05)
    if noise<2. or active.sum()<16:
        return src
    # 用局部结构张量排除各向同性的点和交叉处。尺度跟随网纹间距。
    guide = dark.astype('f')
    gx = cv2.Sobel(guide,-1,1,0)
    gy = cv2.Sobel(guide,-1,0,1)
    sigma = max(2.2, .84*grid.period)
    xx,xy,yy = (_blur(t,sigma) for t in (gx*gx,gx*gy,gy*gy))
    coherence = np.hypot(xx-yy,2.*xy)/(xx+yy+.16)
    active &= coherence>.55
    active[[0,-1],:]=False
    active[:,[0,-1]]=False
    y,x=np.nonzero(active)
    if not len(y):
        return src
    center = src[y,x]
    scale = min(22., 2.25*noise)
    diff = np.zeros_like(center)
    weight = np.zeros_like(center)
    for j,i in classic.OFFSETS:
        other = src[y+j,x+i]
        change = other-center
        w = (other<56.)/(1.+(change/scale)**4)
        diff += w*change
        weight += w
    trust = classic.unit((coherence[y,x]-.55)/.32)*classic.unit((weight-1.)/2.5)
    trust *= classic.unit((56.-center)/16.)*classic.unit((noise-2.)/3.)
    out = src.copy()
    out[y,x] += mask[y,x]*trust*np.clip(diff/(1.5+weight),-6.,6.)
    report['screen_ink_pixels']=int(np.sum(np.rint(center)!=np.rint(out[y,x])))
    return out


def ink_only(data,mask,grid,report):
    """精简版保留深色笔画的抖动修正，跳过整框频谱预降噪。"""
    report.update(screen_noise=0.,screen_reference_noise=None,screen_filtered_pixels=0,
                  screen_ink_pixels=0,screen_gain=1.,screen_gain_pixels=0,screen_stationary_pixels=0)
    if np.count_nonzero((data<56.) & (mask>.05))<16:
        return data
    spectral.measure_noise(data,mask,grid,report)
    return _ink(data,mask,grid,report)


def finish_contrast(src,mask,grid,report):
    return _amplitude(src,mask,grid,report,lite=True)


def filter_tone(data,mask,grid,report=None):
    if report is None:
        report = {}
    base = spectral.filter_tone(data,mask,grid,report)
    return _ink(_amplitude(base,mask,grid,report),mask,grid,report)
