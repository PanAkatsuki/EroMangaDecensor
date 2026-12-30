"""逐页彩色恢复。用实际纸色和墨色测光。色度低频与明度网纹分别反算。"""
from dataclasses import replace

import cv2
import numpy as np
from PIL import Image

import engine55
import frame_edit
import inner_tone
import pixel_trace as audit
import polyshape as poly
from rim_geometry import Contour


def luma(a):
    return .299*a[...,0]+.587*a[...,1]+.114*a[...,2]


def blur(a,s=1.):
    return cv2.GaussianBlur(a,(0,0),s)


def proxy(im):
    """保留墨线对纸面的相对反差。优先采用有足够动态范围的绿色通道。"""
    src=np.asarray(im.convert('RGB'))
    sample=src[::3,::3].reshape(-1,3)
    lo,hi=np.percentile(sample,[2,90],axis=0)
    span=hi-lo
    idx=1 if span[1]>=.68*max(span) else int(span.argmax())
    if span[idx]<28:
        return im.convert('L').convert('RGB')
    signal=(src[:,:,idx].astype('f')-lo[idx])*(255./span[idx])
    return Image.fromarray(np.rint(signal).clip(0,255).astype('uint8')).convert('RGB')


def shape(r):
    q=inner_tone.simplified(frame_edit.inner(r))
    if sum(a*d-b*c for (a,b),(c,d) in poly.edges(q))<0:
        q=q[::-1]
    j=min(range(len(q)),key=lambda i:tuple(q[i]))
    return q[j:]+q[:j]


def scan(im,existing,scanner,api):
    view=proxy(im)
    boxes,held=api.scan_more(view,existing,scanner)
    # 两条平行白线围住的正常底色常被当成色块。分别检查远离白线的两侧。
    raw=np.asarray(view.convert('L'),dtype='f')
    def supported(r):
        q=shape(r)
        sl=poly.bounds(q,im.size,10)
        y,x=np.ogrid[sl]
        u,v=r.axes()
        ax=x+.5-r.x
        ay=y+.5-r.y
        pos=ax*u[0]+ay*u[1]
        z=ax*v[0]+ay*v[1]
        g=raw[sl]
        valid=abs(pos)<r.w*.5-2.
        drop=[]
        for d in (r.h*.5-z,r.h*.5+z):
            inner=g[valid&(d>=1.9)&(d<=min(7.,r.h*.7))]
            outer=g[valid&(d<=-2.4)&(d>=-7.)]
            if min(len(inner),len(outer))>=12:
                lo,hi=np.percentile(inner,60),np.percentile(outer,60)
                drop.append(float(hi-lo))
        return bool(drop and max(drop)>32. and np.mean(drop)>21.)
    return (tuple(replace(r,book_color=True) for r in boxes if supported(r)),
            tuple((replace(r,book_color=True),note) for r,note in held if supported(r)))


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
            return
        pts=np.array(points)
        self.table=np.stack([np.interp(np.arange(256),pts[:,0],col) for col in pts[:,1:].T],axis=1)
        self.table=cv2.GaussianBlur(self.table,(1,9),1.8).astype('f')

    def chroma(self,y):
        i=np.clip(y,0.,254.999)
        k=i.astype(np.int32)
        return self.table[k]+(i-k)[...,None]*(self.table[k+1]-self.table[k])


def collect(raw,depth,contour):
    """每条边按切线分组，内部与外部参照要落在同一段，避免跨过凹口。"""
    pairs=[]
    for edge in contour.sides:
        end,t,z=edge.end,edge.t,edge.d
        v=raw[edge.y,edge.x]
        groups=np.floor(t/10.).astype(int)
        if edge.length<7:
            continue
        for j in np.unique(groups):
            ok=(groups==j)&(end>2.)
            a=v[ok&(z< -2.15)]
            b=v[ok&(z>2.15)]
            if min(len(a),len(b))<7:
                continue
            pairs.append((a,b))
    return pairs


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
    if good.any():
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
    t=side.t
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

def coverage(raw,depth,contour,alpha,floor,report):
    # 同一处只取最近的真实边，顶点回退到轮廓距离。
    mask=engine55.cdf(np.clip(depth/.49,-6.,6.))
    fits=[]
    for side in contour.sides:
        shift,sigma=fit_side(side,raw,alpha,floor)
        fits.append([round(shift,3),round(sigma,3)])
        pos=side.y,side.x
        w=np.clip((side.end-1.25)/2.,0.,1.)
        estimate=engine55.cdf(np.clip((side.d-shift)/sigma,-6.,6.))
        mask[pos]+=w*(estimate-mask[pos])
    report['color_fits']=fits
    mask[mask<.001]=0.
    return np.clip(mask,0.,1.)


def tone_restore(y,depth,mask,alpha,floor,period):
    # 有色油墨本身具有亮度，仅对墨色上方的信号反算。避免将暗墨和压缩下冲变成黑斑。
    tr=1.-alpha*mask
    corrected=y+np.maximum(y-floor,0.)*(1./tr-1.)
    corrected=np.minimum(corrected,255.).astype('f')
    if not period:
        # 平滑区域的小幅去量化。高反差边缘、线稿和周期网纹不参与。
        avg=cv2.blur(corrected,(3,3))
        sd=np.sqrt(np.maximum(0.,cv2.blur(corrected*corrected,(3,3))-avg*avg))
        smooth=cv2.bilateralFilter(corrected,5,9.,1.15)
        mix=np.clip((16.-sd)/11.,0.,1.)*mask
        corrected+=.64*mix*(smooth-corrected)
    return corrected


def solve_page(src,pal,r):
    import adaptive_screen
    q=shape(r)
    sl=poly.bounds(q,src.shape[:2][::-1],20)
    raw=src[sl].astype('f')
    y=pal.y[sl]
    report=dict(algorithm='color',color_page=True,color_toned=pal.toned,period_px=0.,
                opacity_used=0.,surface_used='color',fine_pixels=0,block_type_used='color')
    audit.patch(sl,np.s_[:,:])
    audit.facts(toned=pal.toned,full_chroma=pal.full_chroma)
    if y.size==0 or r.override==0:
        return sl,raw,np.zeros_like(y),report
    if y.size>2400000:
        # 避免异常大选区占满内存。原像素保留，编辑器提示拆成小框。
        report['color_skip']='large'
        return sl,raw,np.zeros_like(y),report
    depth=inner_tone.geometry(q,sl)[0]
    coords=tuple((x-sl[1].start,z-sl[0].start) for x,z in q)
    contour=Contour(y.shape,np.s_[:,:],None,None,coords,depth)
    pairs=collect(raw,depth,contour)
    fit=estimate(pairs,pal)
    audit.record('rgb_meter')
    audit.facts(color_pairs=len(pairs))
    small=None
    if not pairs:
        import color_small
        small=color_small.measure(y,depth,contour,pal.floor)
        if small is not None:
            fit=(small.alpha,pal.ink,small.sides)
    # 画面几乎同色时可能把普通底色当作油墨。只有原路径无有效参照，
    # 并且当前框能独立验证色差和亮度衰减不一致时，才采用全彩估计。
    retry_rgb=fit is None and r.override is None and pal.toned and not pal.full_chroma
    if retry_rgb:
        from types import SimpleNamespace
        fit=estimate(pairs,SimpleNamespace(toned=False,floor=0.))
    if fit is None and r.override is None:
        report['color_skip']='reference'
        return sl,raw,np.zeros_like(y),report
    alpha,ink,count=fit if fit is not None else (r.override,pal.ink,0)
    measured=alpha
    if r.override is not None:alpha=float(r.override)
    floor=float(luma(ink))
    report.update(color_ink=np.rint(ink).astype(int).tolist(),color_samples=count,opacity_used=round(alpha,6))
    if small is not None:
        mask=color_small.coverage(y,depth,contour,coords,small,report)
    else:
        mask=coverage(y,depth,contour,alpha,floor,report)
    audit.record('rgb_coverage')
    grid=None
    if 22<=min(y.shape) and y.size<450000:
        audit.record('rgb_grid')
        signal=np.clip((y-floor)*255./max(24.,255.-floor),0.,255.).astype('f')
        grid=adaptive_screen.detect(signal,depth)
    if grid is not None:report['period_px']=round(float(grid.period),4)
    calibrated=None
    # A periodic texture does not imply that the three channels attenuate equally.
    if small is None and (not pal.toned or retry_rgb) and fit is not None:
        import color_response
        calibrated=color_response.restore(raw,depth,contour,mask,report,measured,r.override)
    if calibrated is not None:
        fixed,write=calibrated
        report['color_toned']=False
    elif retry_rgb:
        report.update(color_skip='reference',opacity_used=0.)
        return sl,raw,np.zeros_like(y),report
    elif pal.toned and not pal.full_chroma:
        restored=tone_restore(y,depth,mask,alpha,floor,grid is not None)
        if audit.active():audit.color_step('rgb_tone',raw+(restored-y)[...,None])
        if small is not None:
            restored=color_small.stabilize(restored,mask,small,floor,alpha)
            if audit.active():audit.color_step('rgb_small',raw+(restored-y)[...,None])
        # 局部色度按反算后的低频明度求值。保留部分原有色差细节以衔接网纹，
        # 跨边色度已参与编码，外框内的柔边也按低频覆盖率渐变。
        low=blur(y)
        new=blur(restored)
        detail=raw-y[...,None]-pal.chroma(low)
        spread=np.maximum(mask,blur(mask))
        amount=np.clip((spread-.005)*1.45,0.,1.)[...,None]
        residual=np.clip(detail,-9.,9.)
        if small is not None:
            amount=np.clip((spread-.005)*4.,0.,1.)[...,None]
            residual*=.4
        chroma=pal.chroma(new)+.55*residual
        fixed=restored[...,None]+(raw-y[...,None])*(1.-amount)+amount*chroma
        audit.color_step('rgb_chroma',fixed)
        write=spread
    else:
        tr=np.maximum(.05,1.-mask*alpha)
        fixed=ink+(raw-ink)/tr[...,None]
        if pal.toned:
            fixed=np.where((y>=floor)[...,None],fixed,raw)
        audit.color_step('rgb_direct',fixed)
        write=mask
    inside=poly.raster(r.outline(),sl)&(write>.001)
    return sl,np.clip(fixed,0.,255.),np.where(inside,write,0.),report


def restore(image,regions):
    src=np.asarray(image.convert('RGB'))
    result=src.copy()
    notes=[]
    if not regions:return Image.fromarray(result),notes
    palette=Palette(src)
    weights=np.zeros(src.shape[:2],dtype='f')
    for r in regions:
        notes.append(write_region(src,palette,r,result,weights))
    return Image.fromarray(result),notes


def write_region(src,palette,r,result,weights):
    # 混合页和全彩页使用同一套覆盖权重。始终从原图反算，不叠加前一个框的结果。
    sl,fixed,win,report=solve_page(src,palette,r)
    take=win>weights[sl]
    result[sl][take]=np.rint(fixed[take]).astype('uint8')
    weights[sl][take]=win[take]
    report['color_pixels']=int(take.sum())
    return report
