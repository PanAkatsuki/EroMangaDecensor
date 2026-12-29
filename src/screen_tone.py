"""2.5 均匀透明网点。只在邻近网纹支持的区域补偿亮度和连续暗边。"""
import numpy as np
import cv2
import adaptive_screen as spec
from local_screen import unit, _box, _measure


def _smooth(x,s):
    return cv2.GaussianBlur(x,(0,0),s)


def _profile(shape,bar):
    x0,y0,angle,w,h=bar
    c,s=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    x=np.arange(shape[1],dtype='f')[None,:]+(.5-x0)
    y=np.arange(shape[0],dtype='f')[:,None]+(.5-y0)
    u=x*c+y*s
    v=y*c-x*s
    return (v,w-u,h-v,u)


def _weight(src):
    # 不改实黑和饱和白。靠近白点时限制增量，避免产生新的亮斑。
    return unit((src-35.)/42.)*unit((255.-src)/17.)


def _lift(src,raw,alpha,fit,dist,usable,allowed,quality,amp,tone,report):
    core=usable & (dist>2.75)
    if core.sum()<45:return src
    # 原始直方图的超限量只给出补偿上界，不能由此认定纸面本来有多亮。
    inv=raw.astype('f')/(1.-alpha)
    excess=np.clip(inv-255.,0.,60.)
    high=core&(excess>1.5)
    report['tone_clip_fraction']=round(float(high.sum()/core.sum()),5)
    if high.sum()<max(6,.012*core.sum()):return src
    sig=max(2.6,fit.period)
    density=_smooth(core.astype('f'),sig)
    def average(x):
        return _smooth(x*core,sig)/np.maximum(density,.001)
    lost=np.minimum(average(excess),average(np.clip(inv-src,-40.,60.)))
    # 跨边界同时匹配平均调子和双向振幅。小窗口优先，内侧较深时使用更宽的参考。
    ext=usable&(dist< -3.)&(dist> -23.)&(quality>.25)&(amp>4.)&(tone>72.)
    if ext.sum()<38:return src
    k=quality*ext
    ref=np.zeros_like(src)
    best=np.zeros_like(src)
    for radius in (max(15,round(5*fit.period)),36,68):
        count=_box(k,radius)
        den=np.maximum(count,.001)
        dc=_box(k*tone,radius)/den
        ac=_box(k*amp,radius)/den
        mismatch=abs(dc-tone)/25.+abs(ac-amp)/(.65*amp+4.)
        confidence=unit((count-9.)/34.)*unit((1.7-mismatch)/.86)
        choose=confidence>best+.035
        ref[choose]=dc[choose]
        best[choose]=confidence[choose]
    gap=ref-tone
    support=best*unit((quality-.17)/.32)*unit((amp-3.)/7.)
    support*=unit((density-.10)/.52)*unit((dist-1.5)/1.65)*allowed
    # 即使部分像素越界，只要整体灰度已接近邻区，就保持原样。
    check=core & (support>.45) & (lost>1.)
    if check.sum()<20:return src
    gap_confidence=unit((float(np.median(gap[check]))-.65)/1.65)
    if not gap_confidence:return src
    budget=np.clip(np.minimum(lost,gap+.5),0.,10.)
    budget*=gap_confidence*unit((lost-.50)/1.65)*unit((gap-.25)/2.15)
    # 将局部亮度缺口分配到同一网点内仍有余量的像素，不改变点的位置。
    weight=_weight(src)*np.clip((260.-src)/80.,.28,1.7)
    available=np.maximum(average(weight),.32)
    delta=np.minimum(18.,support*budget*weight/available)
    out=np.minimum(255.,src+delta)
    report['tone_clip_pixels']=int(np.count_nonzero(np.rint(src)!=np.rint(out)))
    return out


def _strip_error(src,fit):
    # 预测器同时通过明暗平面、基频和可分辨谐波。测量的残差不直接写回图像。
    kernel=spec._kernels(fit.waves)[0][-1]
    return cv2.filter2D(src,-1,kernel)-src


def _rim(src,fit,sides,usable,allowed,quality,report):
    error=_strip_error(src,fit)
    # 依次核对边缘和两侧同类网纹。遮罩透过率偏低会让亮点损失更多；
    # 若只有中暗调下沉，应优先保护原有的描线。
    depth=np.minimum.reduce([s-p[0] for s,p in zip(sides,report['edge_fit_px'])])
    good=usable&(quality>.23)&(src>42.)&(abs(error)<35.)
    sample=good&(depth>.05)&(depth<1.6)&(allowed>0.)
    ref=good&(abs(depth)>3.)&(abs(depth)<6.)
    if sample.sum()<60 or ref.sum()<120:return src
    phase=src+error-_smooth(src,max(2.,fit.period*.65))
    def trend(m):
        y,x=error[m],phase[m]
        return float(y.mean()),float(np.mean((y-y.mean())*x)/max(x.std(),1.))
    mid,tilt=trend(sample)
    floor,base_tilt=trend(ref)
    deficit=mid-floor
    report['tone_rim_deficit']=round(deficit,3)
    if deficit<1.25:return src
    overflow=unit((report['tone_clip_fraction']-.01)/.06) if report['tone_clip_pixels'] else 0.
    # 网纹内部有超限像素，仍不意味着沿框的原生阴影应当消失。大幅度的
    # 暗调下沉若伴随边缘拟合向外扩张，降低该条带的可信度。
    shift=np.median([p[0] for p in report['edge_fit_px']])
    shadow=unit((base_tilt-tilt-1.25)/1.55)*unit((deficit-3.25)/1.9)
    overflow*=1.-shadow*unit((.105-shift)/.08)
    evidence=unit((deficit-1.25)/1.65)*max(overflow,unit((tilt-base_tilt-.06)/.50))
    if not evidence:return src
    error=error-np.clip(floor,-2.5,2.5)
    points=[]
    # 以四边各自的亚像素位置建立剖面，略过交角、线稿和明显的纹理突变。
    for side,d in enumerate(sides):
        offset,_=report['edge_fit_px'][side]
        pos=d-offset
        along=sides[side-1]
        ok=(usable & (pos> -1.3) & (pos<3.3) & (along>4.) & (sides[(side+1)%4]>4.)
            & (sides[(side+2)%4]>4.) & (quality>.23) & (src>42.))
        y,x=np.nonzero(ok)
        if len(y)<74:continue
        t=pos[y,x]
        u=along[y,x]
        err=error[y,x]
        trust=unit((quality[y,x]-.20)/.34)
        # 窄带内必须有多个不同位置持续偏暗。以多段的一致性抵消单个交叉笔画。
        section=np.minimum(3,((u-u.min())*4./(np.ptp(u)+.01)).astype(int))
        centers=np.arange(-.5,2.76,.5)
        observations=[]
        for mid in centers:
            weight=trust*np.exp(-.5*((t-mid)/.46)**2)/(1.+(err/36.)**4)
            counts=np.bincount(section,weight,minlength=4)
            good=counts>2.6
            values=np.bincount(section,weight*err,minlength=4)/np.maximum(counts,.01)
            if good.sum()<3:
                observations.append(0.)
                continue
            value=np.median(values[good])
            spread=np.median(abs(values[good]-value))
            observations.append(value*unit((value-.45-.28*spread)/2.))
        curve=np.clip(observations,0.,14.)
        points.append((side,y,x,t,curve,trust))
    if len(points)<2:return src
    out=src.copy()
    weight=_weight(src)
    for side,y,x,t,curve,trust in points:
        other=np.max([p[4] for p in points if p[0]!=side],axis=0)
        strength=unit((np.maximum(other,np.maximum(np.r_[0,other[:-1]],np.r_[other[1:],0]))-.45)/2.25)
        estimate=np.interp(t,centers,curve*strength,left=0.,right=0.)
        # 只修正持续向下的亮度偏差，在本来就亮、或与模型明显不符的像素上衰减。
        residual=error[y,x]
        gain=trust*weight[y,x]*allowed[y,x]*unit((t+.48)/.75)*unit((2.75-t)/.85)
        gain*=unit((residual+6.)/9.)/(1.+(residual/45.)**4)
        delta=evidence*gain*np.minimum(18.,1.72*estimate)
        out[y,x]=np.minimum(255.,src[y,x]+delta)
    report['tone_rim_pixels']=int(np.count_nonzero(np.rint(src)!=np.rint(out)))
    return out


def refine(raw,base,win,bar,keep,alpha,grid,report,limit=None,modified=False):
    report.update(tone_clip_fraction=0.,tone_clip_pixels=0,tone_rim_pixels=0)
    if not .08<alpha<.92 or min(bar[-2:])<10 or 'edge_fit_px' not in report:return base
    src=np.ascontiguousarray(base,dtype='f')
    sides=_profile(src.shape,bar)
    dist=np.minimum.reduce(sides)
    valid=np.zeros(src.shape,bool)
    valid[keep]=True
    allowed=(valid & (win>0)).astype('f')
    if limit is not None:allowed*=limit
    if (allowed>0).sum()<100:return base
    q,amp,tone,_,_=_measure(src,grid)
    if np.count_nonzero((allowed>0)&(q>.25))<65:return base
    out=_lift(src,raw,alpha,grid,dist,valid,allowed,q,amp,tone,report)
    if not modified:out=_rim(out,grid,sides,valid,allowed,q,report)
    # 局部统计使用单精度，写回差值避免精度变换改变未处理区域的取整。
    if report['tone_clip_pixels'] or report['tone_rim_pixels']:
        return np.minimum(base+(out-src),255.)
    return base
