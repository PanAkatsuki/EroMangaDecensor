"""边缘与内部灰阶分离。重复的内侧暗带只在同边有足够证据时处理。"""
import numpy as np
from split_tone import fade,sample

def measure(paper,dark,t,values,z,axis,length,stable):
    # 同一距离的像素沿切线分布必须足够广。每侧都单独估计，不跨边借用数据。
    if length<11:return None
    ok=stable&(paper>129)&(abs(dark-t*paper)<max(17.,t*56.))&(dark>=8.)
    if np.sum(ok)<max(18.,.56*length):return None
    centers=np.arange(-2.2,4.81,.28)
    scale=np.maximum(1.,paper-dark)
    p=(paper-values)/scale
    median=np.zeros_like(centers)+np.nan
    groups=np.rint((z-centers[0])/.28).astype(int)
    for j in range(len(centers)):
        use=(groups==j)&ok
        if use.sum()<max(3,.027*length):continue
        if np.ptp(axis[use])<length*.22:continue
        median[j]=np.median(p[use])
    good=np.isfinite(median)
    if good.sum()<4:return None
    curve=np.interp(z,centers[good],median[good])
    expected=paper-curve*scale
    # 普通边缘在覆盖率约 1 时到达平台，重复过冲则是额外暗带。
    excess=dark-expected
    deep=(z>-.22)&(z<3.5)&(excess>np.maximum(8.,dark*.14))&ok
    if deep.sum()<max(6.,length*.14) or np.ptp(axis[deep])<length*.38:return None
    return expected,excess

def refine(g,im,t,dist,sides,normals,protected,report,prior,mask):
    d=np.minimum.reduce(sides)
    nearest=np.argmin(sides,axis=0)
    result=im.copy()
    accepted=[]
    for i,(side,(nx,ny)) in enumerate(zip(sides,normals)):
        width=side[0,0]+sides[i-2][0,0]
        length=sides[i-1][0,0]+sides[(i+1)%4][0,0]
        if width<8.3 or length<11:continue
        y,x=np.nonzero((nearest==i)&(d>-2.45)&(d<5.25)&~protected)
        if len(y)<20:continue
        z=dist[y,x]
        axis=sides[i-1][y,x]
        along=np.minimum(axis,length-axis)
        reach=min(6.45,width*.52)
        def read(depth,offset=0.):
            return sample(g,x+(depth-z)*nx-offset*ny,y+(depth-z)*ny+offset*nx)
        outer=np.stack([read(depth,off) for depth in (-3.85,-5.4,-6.55) for off in (-1.15,0.,1.15)])
        inner=np.stack([read(reach+dz,off) for dz in (-1.25,.05) for off in (-1.15,0.,1.15)])
        hi=np.median(outer,axis=0)
        lo=np.median(inner,axis=0)
        vo=np.median(abs(outer-hi),axis=0)
        vi=np.median(abs(inner-lo),axis=0)
        stable=(vo<11)&(vi<8)&(along>2.4)
        raw=g[y,x]
        # 对平涂和缓变背景，只有两侧与几何模型都同时吻合时才抑制残影。
        expected=hi*(1.-mask[y,x])+lo*mask[y,x]
        confidence=fade(hi,139.,194.)*fade(vo,9.,2.5)*fade(vi,7.5,2.)
        confidence*=fade(abs(t*hi-lo),max(9.,t*39.),max(3.,t*10.))
        confidence*=fade(along,1.1,3.)*fade(z,-2.35,-.65)*fade(z,4.2,2.35)
        continuity=np.maximum(hi-np.min(outer[1::3],axis=0),(lo-np.min(inner[1::3],axis=0))/t)
        confidence*=fade(continuity,43.,12.)*fade(raw-lo,-max(9.,t*32.),-3.)
        confidence*=fade(abs(raw-expected),48.,14.)*fade(raw,5.,10.)
        blend=fade(z,-1.9,reach)
        background=hi+np.clip(lo/t-hi,-17.,17.)*blend*fade(t,.07,.31)
        # 已经与底色吻合的位置不允许模型再次制造亮边或暗边。
        anchor=prior[y,x]
        value=result[y,x]
        keep=fade(abs(anchor-background),18.,5.)*fade(abs(value-background)-abs(anchor-background),0.,5.)
        keep*=fade(vo,16.,4.)*fade(vi,11.,4.)*fade(abs(t*hi-lo),max(18.,t*57.),max(8.,t*24.))
        value+=keep*(anchor-value)
        result[y,x]=value+.83*confidence*(background-value)
        model=measure(hi,lo,t,raw,z,axis,length,stable)
        if model is None:continue
        expected,_=model
        # 识别沟槽在切线方向上的占比，避免把一根很长的黑线当成重复边。
        probes=np.stack([read(pos) for pos in (.65,1.05,1.45,1.85,2.25,2.65,3.05)])
        ridge=probes.min(axis=0)
        valid=stable&(z>-.8)&(z<3.4)&(hi>140)&(lo>9)&(abs(lo-t*hi)<max(13.,t*49.))
        enough=valid&((lo-ridge)>np.maximum(8.,lo*.19))
        if valid.sum()<max(14,length*.34) or enough.sum()<max(10,.48*valid.sum()):continue
        # 检查多段证据，不能让巨大色差或极少数暗像素决定整个边。
        support=np.histogram(axis[enough],bins=7,range=(0.,length))[0]
        if np.count_nonzero(support>=2)<3:continue
        if np.median((lo-ridge)[valid])<max(7.,np.median(lo[valid])*.155):continue
        if np.median(probes[-1,valid]-ridge[valid])<1.75:continue
        # 两端平稳才使用逐像素衔接，孤立深色画线和高亮前景不参与。
        trust=fade(hi,111,174)*fade(vo,23.,5.)*fade(vi,13.,4.)
        trust*=fade(abs(lo-t*hi),max(21.,t*82.),max(7.,t*29.))
        trust*=fade(along,.8,3.8)*fade(z,-1.75,-.45)*fade(z,min(5.,reach-.2),min(3.,reach-1.5))
        trust*=fade(abs(raw-expected),65.,17.)
        crossing=np.maximum(hi-np.min(outer[1::3],axis=0),(lo-np.min(inner[1::3],axis=0))/t)
        trust*=fade(crossing,80.,23.)
        # 同一条边局部中断处，必须同时符合暗带轮廓和实测亮度变化。

        trust*=fade(lo-ridge,1.,max(6.,.19*np.median(lo)))
        w=fade(z,-1.4,reach)
        bg=hi+np.clip(lo/t-hi,-52.,38.)*w
        # 同一根线可能正好与框的一侧重合，即使它很长也不以单侧为依据。
        accepted.append((i,y,x,trust,bg,float(np.median(lo[valid]-ridge[valid]))))
    # Separate local background correction from multi-edge consensus in diagnostics.
    import pixel_trace as audit
    trace=audit.active()
    if trace is not None and trace.edged:
        trace.record('edge_halo',result)
        trace.facts['edge_candidates']=tuple(row[0] for row in accepted)
    before=result.copy()
    n=0
    for i,y,x,trust,bg,fall in accepted:
        opposite=any(abs(j-i)==2 for j,*_ in accepted)
        if len(accepted)<2 or (not opposite and len(accepted)==2 and fall<14.):continue
        if t<.108 and (len(accepted)<3 or fall<10.):continue
        n+=1
        result[y,x]+=trust*(bg-result[y,x])
    report.update(rim_profiles=n,rim_pixels=int(np.sum(abs(result-before)>.5)),halo_pixels=int(np.sum(abs(before-im)>.5)))
    return result

