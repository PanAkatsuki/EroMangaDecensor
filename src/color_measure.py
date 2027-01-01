"""Page palette, standard and compact exposure samples and per-side aperture."""
from dataclasses import dataclass

import cv2
import numpy as np

import color_small
import color_transmission
import engine55
import pixel_trace as audit
from color_samples import blur, collect, luma


class Palette:
    def __init__(self,src):
        # 近似单色印刷的 WebP 常以较低分辨率存储色度。学习颜色时用相同尺度的亮度。
        self.y=luma(src.astype('f'))
        step=max(1,int(np.sqrt(self.y.size/130000.)))
        rgb=src[::step,::step].reshape(-1,3).astype('f')
        y=self.y[::step,::step].ravel()
        diff=rgb-y[:,None]
        length=np.linalg.norm(diff,axis=1)
        colored=length>18.
        direction=diff[colored]/length[colored,None]
        coherence=np.linalg.norm(direction.mean(axis=0)) if len(direction) else 0.
        self.toned=bool(coherence>.92 and colored.mean()>.035 and np.percentile(y,90)>198)
        low,high=np.percentile(y,[.25,12.])
        self.ink=np.zeros(3,dtype='f')
        self.floor=0.
        self.full_chroma=False
        if not self.toned:
            return
        levels=np.rint(y).astype(int)
        hist=np.bincount(levels,minlength=256)
        a,b=max(0,int(low)),min(225,int(high)+2)
        if b<=a:
            self.toned=False
            return
        peak=a+int(np.argmax(hist[a:b]))
        dark=(abs(y-peak)<2.)&colored
        if dark.sum()<20:
            self.toned=False
            return
        self.ink=np.median(rgb[dark],axis=0)
        self.floor=float(luma(self.ink))
        # RGB 未抽样且近似线性混墨的页面可以直接反算三个通道，避免细网点串色。
        plane=(255.-y[:,None])*(self.ink-self.floor)/max(20.,255.-self.floor)
        mid=(y>self.floor+5.)&(y<245.)
        self.full_chroma=bool(mid.sum()>=80 and np.percentile(np.abs(plane[mid]-diff[mid]),85)<2.)
        if self.full_chroma:return
        smooth=blur(self.y)[::step,::step].ravel()
        # 用按亮度分组的色差中位数建曲线。阶梯量化、局部异色和白点不会拉偏整页。
        bins=np.rint(smooth/3.).astype(int)
        order=np.argsort(bins)
        stops=np.searchsorted(bins[order],np.arange(87))
        points=[]
        for j,(s,e) in enumerate(zip(stops,stops[1:])):
            if e-s>=12:
                points.append((j*3.,*np.median(diff[order[s:e]],axis=0)))
        if len(points)<5:
            self.toned=False
            self.floor=0.
            # A rejected ink estimate must not leak into a small or manual
            # full-colour reading. Both use the palette's neutral fallback.
            self.ink=np.zeros(3,dtype='f')
            return
        pts=np.array(points)
        self.table=np.stack([np.interp(np.arange(256),pts[:,0],col) for col in pts[:,1:].T],axis=1)
        self.table=cv2.GaussianBlur(self.table,(1,9),1.8).astype('f')

    def chroma(self,y):
        i=np.clip(y,0.,254.999)
        k=i.astype(np.int32)
        return self.table[k]+(i-k)[...,None]*(self.table[k+1]-self.table[k])


def estimate(pairs,pal):
    if not pairs:return None
    outs=np.array([np.percentile(luma(a),[45,76,90]) for a,b in pairs])
    ins=np.array([np.percentile(luma(b),[45,76,90]) for a,b in pairs])
    outside=np.array([np.median(a,axis=0) for a,b in pairs])
    inside=np.array([np.median(b,axis=0) for a,b in pairs])
    valid=(outs[:,1]-ins[:,1]>12.)&(outs[:,1]>pal.floor+25.)
    if not np.any(valid):return None
    ink=pal.ink if pal.toned else np.zeros(3)
    if not pal.toned:
        # 多色页用不同局部底色拟合同一透射率，颜色不足时保守采用中性深色。
        bg,fg=outside[valid],inside[valid]
        if len(bg)>=5:
            a=bg-np.median(bg,axis=0)
            b=fg-np.median(fg,axis=0)
            usable=abs(a)>24.
            if usable.sum()>=8:
                trans=float(np.median(b[usable]/a[usable]))
                if .09<trans<.88:
                    tint=np.median((fg-trans*bg)/(1.-trans),axis=0)
                    err=abs((1-trans)*tint+trans*bg-fg)
                    if np.median(err)<7. and np.min(tint)>-12 and np.max(tint)<235:
                        ink=tint.clip(0,255)
    floor=float(luma(ink))
    sig=1.-(ins[valid]-floor)/np.maximum(10.,outs[valid]-floor)
    ratios=sig@np.array([.38,.36,.26])
    a=float(np.median(ratios))
    good=abs(ratios-a)<.1
    # Two incompatible groups can put the median in an empty gap. Without
    # even one supporting pair there is no automatic exposure to invert.
    if not good.any():
        return None
    a=.5*a+.5*float(np.mean(ratios[good]))
    if pal.toned:
        # 同色墨的分位数易受亮点剪切影响。与局部平均亮度给出的透射率交叉核对。
        avg=np.array([(luma(x).mean(),luma(y).mean()) for x,y in pairs])[valid]
        mean_alpha=1.-(avg[:,1]-floor)/np.maximum(15.,avg[:,0]-floor)
        consistent=(abs(mean_alpha-a)<.07)&(avg[:,0]>floor+28.)
        if consistent.sum()>=max(4,.5*len(avg)):
            a=.5*(a+float(np.median(mean_alpha[consistent])))
    if not .065<a<.956:return None
    return min(a,.92),ink,int(good.sum())


def fit_side(side,raw,alpha,floor):
    """拟合原图每条边上的亚像素位置和模糊宽度。网纹在切线方向汇总。"""
    d=side.d
    y=raw[side.y,side.x]-floor
    good=side.end>2.3
    inner=good&(d>2.1)
    outer=good&(d< -2.1)
    if min(inner.sum(),outer.sum())<15:return 0.,.51
    delta=np.median(y[outer])-np.median(y[inner])
    if delta<10:return 0.,.51
    base=.5*(np.mean(y[outer])+np.median(y[outer]))
    core=.5*(np.mean(y[inner])+np.median(y[inner]))
    if base<18 or abs(base*alpha-delta)>max(26,.65*base*alpha):return 0.,.51
    use=good&(abs(d)<1.85)
    if use.sum()<14:return 0.,.51
    z=d[use]
    obs=(base-y[use])/max(base-core,9.)
    # 轴对齐时只有少量独立采样层，允许单层像素表示部分覆盖率。
    idx=np.rint(z*4.).astype(int)+8
    num=np.bincount(idx)
    ok=num>1
    zz=np.bincount(idx,weights=z)[ok]/num[ok]
    avg=np.bincount(idx,weights=np.clip(obs,-.85,1.85))[ok]/num[ok]
    if len(zz)<2:return 0.,.51
    offset,sigma=np.meshgrid(np.linspace(-1.1,1.1,45),np.arange(.23,.93,.05))
    model=engine55.cdf((zz-offset[...,None])/sigma[...,None])
    diff=np.minimum(abs(model-avg),.46)
    loss=(diff**2)@num[ok]/num[ok].sum()+.002*offset**2+.024*(sigma-.47)**2
    i=np.argmin(loss)
    return float(offset.flat[i]),float(sigma.flat[i])


def profiles(y,contour,alpha,floor):
    return tuple(fit_side(side,y,alpha,floor) for side in contour.sides)


def coverage(raw,depth,contour,alpha,floor,report,*,fits=None):
    # 同一处只取最近的真实边，顶点回退到轮廓距离。
    if fits is None:
        fits=profiles(raw,contour,alpha,floor)
    mask=engine55.cdf(np.clip(depth/.49,-6.,6.))
    for side,(shift,sigma) in zip(contour.sides,fits):
        pos=side.y,side.x
        w=np.clip((side.end-1.25)/2.,0.,1.)
        estimate=engine55.cdf(np.clip((side.d-shift)/sigma,-6.,6.))
        mask[pos]+=w*(estimate-mask[pos])
    report['color_fits']=[[round(a,3),round(b,3)] for a,b in fits]
    mask[mask<.001]=0.
    return np.clip(mask,0.,1.)


@dataclass(frozen=True)
class Aperture:
    """Measured edge profiles stay at full precision until reporting."""
    alpha: float
    floor: float
    mask: np.ndarray
    fits: tuple[tuple[float,float],...]


@dataclass(frozen=True)
class Reading:
    measured: float
    ink: np.ndarray
    count: int
    small: color_small.Measurement | None
    needs_response: bool
    gradient: tuple[color_transmission.Segment,...]

    def prepare(self,y,depth,contour,coords,manual,report):
        alpha=self.measured if manual is None else float(manual)
        floor=float(luma(self.ink))
        report.update(color_ink=np.rint(self.ink).astype(int).tolist(),
                      color_samples=self.count,opacity_used=round(alpha,6))
        if self.small is not None:
            fits=color_small.profiles(y,contour,self.small)
            mask=color_small.coverage(y,depth,contour,coords,self.small,report,fits=fits)
        else:
            fits=profiles(y,contour,alpha,floor)
            mask=coverage(y,depth,contour,alpha,floor,report,fits=fits)
        audit.record('rgb_coverage')
        return Aperture(alpha,floor,mask,fits)

    def aperture(self,y,depth,contour,coords,manual,report):
        """Preserve the original three-value interface for scripts."""
        value=self.prepare(y,depth,contour,coords,manual,report)
        return value.alpha,value.floor,value.mask


def meter(raw,y,pal,depth,contour,manual,report):
    """One exposure decision shared by preview, export and the pixel inspector."""
    pairs=collect(raw,depth,contour)
    fit=estimate(pairs,pal)
    audit.record('rgb_meter')
    audit.facts(color_pairs=len(pairs))
    small=None
    if fit is None:
        small=color_small.measure(y,depth,contour,pal.floor)
        if small is not None:
            fit=(small.alpha,pal.ink,small.sides)

    # A nearly monochromatic page can still contain a full RGB patch. Only
    # allow that fallback if the channel model independently validates it.
    retry=fit is None and manual is None and pal.toned and not pal.full_chroma
    if retry:
        from types import SimpleNamespace
        fit=estimate(pairs,SimpleNamespace(toned=False,floor=0.))
    if fit is None:
        if manual is None:
            return
        return Reading(float(manual),pal.ink,0,None,False,())

    gradient=()
    if small is None and not retry and (not pal.toned or pal.full_chroma):
        audit.record('rgb_gradient')
        fit,gradient=color_transmission.measure(raw,contour,fit,report)
    return Reading(*fit,small,retry,tuple(gradient))


def grid_period(y,depth,floor):
    if min(y.shape)<22 or y.size>=450000:
        return 0.
    import adaptive_screen
    audit.record('rgb_grid')
    signal=np.clip((y-floor)*255./max(24.,255.-floor),0.,255.).astype('f')
    grid=adaptive_screen.detect(signal,depth)
    return round(float(grid.period),4) if grid is not None else 0.
