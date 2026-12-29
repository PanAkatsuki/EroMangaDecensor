"""2.4 局部网点。保留 2.3 的边缘，只在有纹理证据的内部改变滤波强度。"""
import math
import cv2
import numpy as np
import adaptive_screen as spec


def unit(x):
    x=np.clip(x,0.,1.)
    return x*x*(3.-2.*x)


def _gap(a,b):
    # 频率向量允许交换次序和翻转共轭方向。
    a,b=np.asarray(a),np.asarray(b)
    delta=np.minimum(np.max(np.abs(a[:,None]-b),axis=2),np.max(np.abs(a[:,None]+b),axis=2))
    return min(max(delta[0,0],delta[1,1]),max(delta[0,1],delta[1,0]))


def _alternatives(src,interior,primary,weak_votes=None):
    """只在选区内布置采样中心，同一组波必须由不同位置反复检出。"""
    n=32
    if min(src.shape)<n or interior.sum()<160:return []
    x,y,w,h=cv2.boundingRect(interior.astype('uint8'))
    if max(w,h)<30 or min(w,h)<6:return []
    # 从内部像素中按矩形网格选取分散的采样点。倾斜窄条也保留一排中心。
    stride=max(10,int(math.ceil(math.sqrt(w*h/72.))))
    def centers(start,size):
        return np.linspace(start,start+size-1,max(2,min(18,math.ceil(size/stride)+1)),dtype=int)
    hp=src-cv2.GaussianBlur(src,(0,0),1.25)
    votes=[]
    for j in centers(y,h):
        for i in centers(x,w):
            if not interior[j,i]:continue
            t=min(max(0,j-n//2),len(src)-n)
            l=min(max(0,i-n//2),src.shape[1]-n)
            v=spec._vote(hp[t:t+n,l:l+n])
            if weak_votes is not None:
                weak_votes.add(l,t,n,v)
            if not v or v[1]<.01:continue
            if primary and _gap(v[0],primary.waves)<.55/n:continue
            votes.append((v[0],v[1],i,j))
    if len(votes)<2:return []
    groups=[]
    for waves,score,x,y in sorted(votes,key=lambda v:-v[1]):
        g=next((g for g in groups if _gap(g[0][0],waves)<.42/n),None)
        if g is None:
            if len(groups)>=8:continue
            g=[]
            groups.append(g)
        g.append((waves,score,x,y))
    fits=[]
    for g in sorted(groups,key=lambda g:-sum(v[1] for v in g)):
        if len(g)<2 or max(np.ptp([v[j] for v in g]) for j in (2,3))<9:continue
        # 选中位代表，避免共轭谱峰在跨轴时相互抵消。
        waves=g[0][0]
        close=[v[0] for v in g if np.max(abs(np.asarray(v[0])-waves))<.42/n]
        center=np.median(close,axis=0)
        fits.append(spec.Lattice(tuple(tuple(map(float,q)) for q in center),len(g),len(votes)))
        if len(fits)>=3-int(primary is not None):break
    return fits


def _box(x,r):
    return cv2.boxFilter(x,-1,(2*r+1,2*r+1),normalize=False,borderType=cv2.BORDER_CONSTANT)


def _measure(src,fit):
    """两支方向必须同时显著。低频明暗、方差和残差用同一尺度测量。"""
    p=fit.period
    kernel,factor=spec._kernels(fit.waves)
    a,b,c,d,pred=(cv2.filter2D(src,-1,k) for k in kernel)
    first,second=a*a+b*b,c*c+d*d
    weak=np.minimum(first,second)
    energy=.5*(first+second)
    diff=pred-src
    tone=spec._blur(src,p)
    power=np.maximum(1.,spec._blur(src*src,p)-tone*tone)
    err=spec._blur(diff*diff,p)
    quality=np.minimum(1.,weak/(power+6.))*np.minimum(1.,energy/(energy+err+1.))
    quality*=unit((tone-35.)/32.)*unit((253.-tone)/13.)
    return quality,np.sqrt(energy),tone,np.sqrt(err)/factor,diff


def _support(q,noise,expected,period):
    """新滤波必须在连续的同频区域内有证据。局部突变和孤立残差峰值不算噪声。"""
    radius=max(4,int(math.ceil(1.35*period)))
    area=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
    weakest=cv2.erode(q,area)
    low=cv2.erode(noise,area)
    # 窗口跨过线稿或另一种网纹时，一侧的残差会变大，但另一侧不会同步变大。
    match=unit((weakest-.25)/.32)
    excess=unit((low-1.13*expected-.35)/(.34*expected+.35))
    return match*excess


def _reference(tone,amp,noise,quality,external,period):
    """对符合当前网格的框外样本分尺度计算局部参考。没有可靠参考时不强制降噪。"""
    ref=np.zeros_like(noise)
    best=np.zeros_like(noise)
    reliable=external & (quality>.27) & (amp>3.)
    if reliable.sum()<30:return ref,best
    k=quality*reliable
    # 靠近描边、跨纹理窗口的拟合误差可能很大，降低其对参考噪声的影响。
    robust=k/(noise*noise+4.)
    for radius in (max(13,int(round(4.5*period))),32,66):
        count=_box(k,radius)
        den=np.maximum(count,1.e-5)
        dc=_box(k*tone,radius)/den
        contrast=_box(k*amp,radius)/den
        distance=abs(dc-tone)/20.+abs(contrast-amp)/(.50*amp+2.)
        strength=unit((count-6.)/25.)*unit((1.6-distance)/1.15)
        use=strength>best+.025
        if not use.any():continue
        level=_box(robust*noise,radius)/np.maximum(_box(robust,radius),1.e-7)
        ref[use]=level[use]
        best[use]=strength[use]
    return ref,best


def _process(src,base,inner,external,mask,fade,primary,alpha,report,phase_fits=None,detect_only=False,rejected=None,weak_votes=None):
    alt=_alternatives(src,inner,primary,weak_votes)
    if not primary and not alt:return base
    candidates=([primary] if primary else [])+alt
    if phase_fits is not None and primary is not None:
        phase_fits.append(primary)
    if detect_only:
        # 只收集局部网格。由同相位滤波统一选择每个像素的参考，不混合两次降噪结果。
        for fit in alt:
            q,amp,*_=_measure(src,fit)
            if np.count_nonzero(inner & (q>.42) & (amp>3.))>=35:
                phase_fits.append(fit)
            elif rejected is not None and fit.votes>=3:
                rejected.append(fit)
        report['screen_local_periods']=[round(float(f.period),4) for f in phase_fits]
        if not primary and phase_fits:
            report.update(surface_used=report['surface_requested'],period_fallback=False,screen_route='local')
        return base
    best=np.zeros_like(src)
    result=base.copy()
    selected=np.zeros(src.shape,np.uint8)
    protected=np.zeros(src.shape,bool)
    periods=[]
    # 8 位量化误差随反算放大，不能直接把它当作额外纹理噪声。
    precision=.289/max(1.-alpha,.06)
    for fit in candidates:
        q,amp,tone,noise,diff=_measure(src,fit)
        eligible=inner & (q>.22) & (amp>3.) & (q>best+.035)
        if eligible.sum()<22:continue
        if fit is not primary and (eligible & (q>.42)).sum()<35:continue
        if phase_fits is not None and fit is not primary:
            phase_fits.append(fit)
        ref,reliability=_reference(tone,amp,noise,q,external,fit.period)
        expected=np.sqrt(ref*ref+precision**2)
        # 残差包含网点本身的高次谐波。相近纸纹中已有的起伏应保留。
        preserve=unit((1.24*expected+.50-noise)/(.22*expected+.35))*reliability
        preserve=np.maximum(preserve,unit((1.8*precision+.4-noise)/(.55*precision+.2)))
        confidence=unit((q-.22)/.25)*fade*mask
        if fit is primary:
            weight=confidence*preserve
            value=base+weight*(src-base)
        else:
            # 新发现的局部网格仅调整与同类纸纹相比额外增加的残差。
            gain=np.maximum(0.,1.-(expected/np.maximum(noise,.01))**2)
            gain*=reliability*(1.-preserve)*_support(q,noise,expected,fit.period)
            gain*=unit((src-27.)/42.)*unit((253.-src)/15.)
            gain/=1.+(diff/(3.2*noise+1.))**6
            target=base+preserve*(src-base)+gain*np.clip(src+diff-base,-18.,18.)
            value=base+confidence*(target-base)
        chosen=eligible & (confidence>0)
        best[chosen]=q[chosen]
        result[chosen]=value[chosen]
        protected[chosen]=preserve[chosen]>.5
        periods.append(round(float(fit.period),4))
        selected[chosen]=len(periods)
    if periods:
        used=[p for j,p in enumerate(periods,1) if np.count_nonzero(selected==j)>=20]
        report['screen_local_periods']=used
        changed=np.rint(result)!=np.rint(base)
        report['screen_preserve_pixels']=int((protected&changed).sum())
        report['screen_local_pixels']=int(changed.sum())
        if not primary and used:
            report.update(surface_used=report['surface_requested'],period_fallback=False,screen_route='local')
    return result


def _depth(shape,bar):
    # 使用原始矩形的像素中心距离。分区算法的覆盖率包含边缘补偿，不能代替几何距离。
    x0,y0,angle,w,h=bar
    c,s=math.cos(math.radians(angle)),math.sin(math.radians(angle))
    x=np.arange(shape[1],dtype='f')[None,:]+(.5-x0)
    y=np.arange(shape[0],dtype='f')[:,None]+(.5-y0)
    return np.minimum(w*.5-abs(c*x+s*y-w*.5),h*.5-abs(c*y-s*x-h*.5))


def refine(data,base,mask,primary,alpha,report,bar,keep,interior_limit=None,anchor=None,phase_fits=None,*,detect_only=False,rejected=None,weak_votes=None):
    """基于同一张反算图估计局部调整。边缘、外部和前景锁定区完全沿用原值。"""
    report.update(screen_local_periods=[],screen_local_pixels=0,screen_preserve_pixels=0)
    if not alpha or min(data.shape)<20:return base
    depth=_depth(data.shape,bar)
    valid=np.zeros(data.shape,bool)
    valid[keep]=True
    fade=unit((depth-2.5)/1.35)*valid*(mask>.95)
    if anchor is not None:
        fade*=unit((depth-3.4)/1.6)*unit((anchor-32.)/36.)
        data=data+unit((depth-2.6)/1.2)*(anchor-data)*(mask>.95)
    if interior_limit is not None:fade*=interior_limit
    inner=(fade>0)
    if inner.sum()<35:return base
    external=valid&(depth< -3.3)&(depth> -27.)&(mask<=0.)
    return _process(np.ascontiguousarray(data,dtype='f'),base,inner,external,
                    mask.astype('f'),fade,primary,alpha,report,phase_fits,detect_only,rejected,weak_votes)
