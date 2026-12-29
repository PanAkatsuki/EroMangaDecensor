"""Clean 3.0 Beta 5.5 · 旋转矩形检测与亚像素边缘拟合。"""
import math
import numpy as np
from PIL import Image, ImageFilter, ImageDraw, ImageFont


def sample(a,x,y):
    x=np.clip(x-.5,0.,a.shape[1]-1.001)
    y=np.clip(y-.5,0.,a.shape[0]-1.001)
    i=x.astype(np.int32)
    j=y.astype(np.int32)
    u=x-i
    v=y-j
    return ((1-v)*((1-u)*a[j,i]+u*a[j,i+1])+
            v*((1-u)*a[j+1,i]+u*a[j+1,i+1]))

def outline(gray):
    """从亮到暗的局部阶跃。坐标以像素中心为准，法向量指向暗侧。"""
    img=Image.fromarray(gray).filter(ImageFilter.GaussianBlur(.84))
    g=np.asarray(img,np.float32)
    dx=np.roll(g,1,1)-np.roll(g,-1,1)
    dy=np.roll(g,1,0)-np.roll(g,-1,0)
    mag=np.hypot(dx,dy)
    mag[:4]=mag[-4:]=mag[:,:4]=mag[:,-4:]=0
    iy,ix=np.where(mag>28.)
    r=mag[iy,ix]
    nx,ny=dx[iy,ix]/r,dy[iy,ix]/r
    x=ix+.5
    y=iy+.5
    m0=sample(mag,x-nx,y-ny)
    m1=sample(mag,x+nx,y+ny)
    ok=(r>=m0)&(r>m1)
    offset=np.clip((m1-m0)/np.maximum(.1,2*(2*r-m0-m1)),-.5,.5)
    nx,ny=nx[ok],ny[ok]
    x,y=x[ok]+offset[ok]*nx,y[ok]+offset[ok]*ny
    a,b,c,d=[sample(g,x+t*nx,y+t*ny) for t in (-3.8,-1.9,1.9,3.8)]
    high=(a+b)/2
    low=(c+d)/2
    keep=(b>105)&(c>23)&(c<192)&(high-low>41)&(low/high.clip(min=1)>.14)&(low<.82*high)&(abs(d-c)<52)&(abs(b-a)<67)
    return np.column_stack((x[keep],y[keep],nx[keep],ny[keep],(low/high.clip(min=1))[keep]))

def _intervals(new_bin,gaps,gap,minimum):
    bounds=np.r_[0,np.flatnonzero(new_bin | (gaps>gap))+1,len(gaps)+1]
    valid=np.flatnonzero(np.diff(bounds)>=minimum)
    return list(zip(bounds[valid].tolist(),bounds[valid+1].tolist()))


def getlines(pts,short,*,fine=None):
    """受梯度方向约束的直线搜索，在多个角度、交错的距离桶上投票。"""
    x,y,nx,ny,transmission=pts.T
    lines=[]
    detailed=[]
    min_span=max(14.,short*.013)
    min_pts=max(10,int(min_span*.6))
    max_gap=max(9.,short*.024)
    # 每一条长边在相邻角度、相邻桶中会多次出现，随后做去重
    for theta in np.deg2rad(np.arange(0.,180.,2.)):
        c,s=math.cos(theta),math.sin(theta)
        dot=-s*nx+c*ny
        ids=np.flatnonzero(abs(dot)>.964)
        u=x[ids]*c+y[ids]*s
        v=-x[ids]*s+y[ids]*c
        sign=dot[ids]>0.
        for step in (0.,1.):
            bins=2*np.floor((v+step)/2).astype(int)+sign
            order=np.lexsort((u,bins))
            if len(order)<10:
                continue
            # 两套断点共享同一次排序。相同区间只拟合一次，分别保留各自的顺序和门槛。
            new_bin=np.diff(bins[order])!=0
            gaps=np.diff(u[order])
            main=_intervals(new_bin,gaps,max_gap,min_pts)
            sub=_intervals(new_bin,gaps,9.,10) if fine is not None else []
            fitted=dict.fromkeys(main+sub)
            for start,stop in fitted:
                loc=order[start:stop]
                pu,pv=u[loc],v[loc]
                span=pu[-1]-pu[0]+1.
                if span<14. or len(loc)/span<.39:
                    continue
                du=pu-pu.mean()
                slope=(du@pv)/max(1.,du@du)
                err=np.abs(pv-pv.mean()-slope*du)
                if np.mean(err)>.41:
                    continue
                ok=err<.75
                row=ids[loc[ok]]
                if len(row)<10: continue
                center=np.array([np.mean(x[row]),np.mean(y[row])])
                angle=theta+math.atan(slope)
                unit=np.array([math.cos(angle),math.sin(angle)])
                normal=np.array([-unit[1],unit[0]])*(1 if sign[loc[0]] else -1)
                ratio=np.median(transmission[row])
                quality=len(row)*(1.-np.mean(err))
                line=(quality,center,unit,normal,span,ratio)
                fitted[start,stop]=(line,len(row))
            for key in main:
                result=fitted[key]
                if result is not None and result[0][4]>=min_span and result[1]>=min_pts:
                    lines.append(result[0])
            for key in sub:
                if fitted[key] is not None:
                    detailed.append(fitted[key][0])
    if fine is not None:
        fine.extend(_unique_lines(detailed))
    return _unique_lines(lines)


def _unique_lines(lines):
    accepted=[]
    if not lines:return accepted
    lines.sort(key=lambda k:-k[0])
    centers=np.empty((len(lines),2))
    normals=np.empty_like(centers)
    lengths=np.empty(len(lines))
    for q,ctr,d,n,l,r in lines:
        k=len(accepted)
        delta=centers[:k]-ctr
        if np.any((normals[:k]@n>.993)&(abs(delta@n)<1.65)&(abs(delta@d)<.40*lengths[:k])):
            continue
        centers[k]=ctr
        normals[k]=n
        lengths[k]=l
        accepted.append((q,ctr,d,n,l,r))
    return accepted


def pairs(lines):
    if not lines: return []
    pairs=[]
    centers=np.array([e[1] for e in lines])
    normals=np.array([e[3] for e in lines])
    lengths=np.array([e[4] for e in lines])
    ratios=np.array([e[5] for e in lines])
    for i,(_,p,d,n,l,r) in enumerate(lines):
        delta=centers-p
        length=np.maximum(l,lengths)
        across=delta@n
        match=(np.arange(len(lines))>i)&(normals@n<-.996)&(across>6)&(across<1.7*length)
        # 两条短边有时比长边清晰，例如线条遮住了其中一条长边。
        cross=(np.arange(len(lines))>i)&(normals@n<-.999)&(across>=1.2*length)&(across<5.6*length)
        cross&=(abs(delta@d)<.50*length)&(abs(ratios-r)<.08)&(np.minimum(lengths,l)>.42*length)
        match|=cross
        match&=(abs(delta@d)<.61*(lengths+l))&(abs(ratios-r)<.185)
        for j in np.flatnonzero(match):
            q,pp,dd,nn,ll,rr=lines[j]
            v=n*l*l-nn*ll*ll
            v/=np.linalg.norm(v)
            u=np.array([v[1],-v[0]])
            gap=(pp-p)@v
            if gap<=5.:continue
            low=min(p@u-.5*l,pp@u-.5*ll)
            hi=max(p@u+.5*l,pp@u+.5*ll)
            origin=p@v*v+low*u
            if cross[j] and gap>1.10*(hi-low):
                pairs.append((origin+v*gap-u*.83,-v,u,gap,hi-low+1.66,.5*(r+rr),True))
            elif gap<hi-low:
                pairs.append((origin,u,v,hi-low,gap,.5*(r+rr)))
    return pairs


def edge_support(strip,ratio):
    """对称检测，末轴对应 [-3.4,-1.7,-0.68,0,+.68,+1.7,+3.4] 的法线采样。"""
    a,b,c,d,e,f,g=np.moveaxis(strip,-1,0)
    bright=(b*.70+a*.30)
    dark=(f*.70+g*.30)
    r=dark/np.maximum(bright,1)
    contrast=np.clip((bright-dark-10.)/34.,0,1)
    proximity=np.exp(-.5*((r-ratio)/.145)**2)
    slope=np.clip((c-e-6.)/np.maximum(20.,(bright-dark)*.46),0.,1.)
    center=1./(1.+((d-(b+f)*.5)/26.)**2)
    level=1./(1.+((g-f)**2+(b-a)**2)/2100.)
    return contrast*slope*proximity*center*level


CROSS=np.array([-3.4,-1.7,-.68,0.,.68,1.7,3.4])
def profiles(im,p,u,v,ts,zs):
    return sample(im,p[0]+ts*u[0]+zs*v[0],p[1]+ts*u[1]+zs*v[1])


def endcap(img,p,u,v,length,width,ratio,check=False):
    """短边验证。垂直穿过预估的短边，找沿边具有一致亮度突变的位置。"""
    back=min(.62*length, .70*width+11)
    front=min(.32*length, .50*width+6)
    shifts=np.arange(-back,front+.01,.5)
    across=np.linspace(1.2,width-1.2,min(55,max(7,int(width))))
    samples=profiles(img,p,u,v,shifts[:,None,None]+CROSS,across[None,:,None])
    support=edge_support(samples,ratio)
    scores=np.mean(support,axis=1)
    rank=scores-.055*np.minimum(2.,abs(shifts)/(.25*width+3.))
    # 短边被线稿穿过时，按灰度比找峰可能会吸到框外的笔画。
    # 在候选断面两侧各取 3 列，观察两条长边是否在同一位置结束。
    idx=np.argmax(rank)
    if check and scores[idx]<.40:
        cross=shifts[:,None,None]+np.array([-3.,-2.,-1.,1.,2.,3.])[:,None]
        top=edge_support(profiles(img,p,u,v,cross,CROSS),ratio)
        bottom=edge_support(profiles(img,p,u,v,cross,width-CROSS),ratio)
        top_change=np.mean(top[:,3:]-top[:,:3],axis=1)
        bottom_change=np.mean(bottom[:,3:]-bottom[:,:3],axis=1)
        delta=.5*(top_change+bottom_change)
        a,b,c,_,e,f,g=np.moveaxis(samples,-1,0)
        near=np.clip((c-e)/50.,-1.,1.)
        far=np.clip((.7*(b-f)+.3*(a-g))/95.,-1.,1.)
        step=np.mean(.45*near+.55*far,axis=1)
        plausible=(np.minimum(top_change,bottom_change)>.12)&(delta>.30)&(step>.34)&(scores>.05)
        if plausible.any():
            better=np.argmax(np.where(plausible,rank+.22*step+.13*delta,-np.inf))
            return shifts[better],scores[better]
    return shifts[idx],scores[idx]


def get_features(img,raw,box,check=False):
    p,u,v,l,w,r=box[:6]
    if len(box)>6:
        # 端点会在绘制轮廓的地方中断，单独搜索两条长边。
        offsets=np.arange(-4.,4.01,.25)
        along=np.linspace(1.3,l-1.3,min(70,int(l)))
        shifts=[]
        for sign,edge in ((1,0.),(-1,w)):
            samples=profiles(img,p,u,v,along[None,:,None],edge+sign*(CROSS+offsets[:,None,None]))
            values=np.mean(edge_support(samples,r),axis=1)
            best=np.argmax(values-.016*abs(offsets))
            shifts.append(offsets[best] if values[best]>.16 else 0.)
        p=p+v*shifts[0]
        w-=sum(shifts)
    if l<1.10*w or w<=6.:return
    shiftA,a=endcap(img,p,u,v,l,w,r,check)
    shiftB,b=endcap(img,p+l*u,-u,v,l,w,r,check)
    start=p+shiftA*u
    length=l-shiftA-shiftB
    if length<max(1.15*w,.57*l,17.) or length>2.35*l:return
    s=np.arange(1.4,length-1.,.84)
    samples=np.stack([profiles(img,start,u,v,s[:,None],CROSS),
                      profiles(img,start,u,v,s[:,None],w-CROSS)])
    support=edge_support(samples,r)
    long=np.mean(support,axis=1)
    ratio=samples[:,:,5]/np.maximum(samples[:,:,1],1.)
    strong=support>.24
    if strong.sum()<10:return
    ratio0=np.median(ratio[strong])
    scatter=np.median(abs(ratio[strong]-ratio0))
    interior=profiles(img,start,u,v,s[:,None],np.linspace(2,w-2,min(35,int(w))))
    lightfrac=np.mean(interior>ratio0*255.+19.)
    # 有效过渡的两侧反算后亮度不应有明显台阶。
    exterior=np.concatenate([samples[:,:,1].ravel(),samples[:,:,0].ravel()])
    inner=np.concatenate([samples[:,:,5].ravel(),samples[:,:,6].ravel()])
    ok=(exterior>110.)&(inner>25.)
    jump0=abs(exterior[ok]-inner[ok])
    jump1=abs(exterior[ok]-inner[ok]/max(.08,ratio0))
    gain=1.-np.median(jump1)/max(np.median(jump0),1.) if ok.any() else 0.
    texture=profiles(raw,start,u,v,s[:,None],np.linspace(2,w-2,min(35,int(w))))
    grain=max(np.percentile(abs(texture-interior),90),.21*np.std(interior))
    return start,u,v,length,w,ratio0,np.array([long.min(),long.max(),min(a,b),max(a,b),scatter,lightfrac,gain,grain])


def sides(p,u,v,l,w):
    return ((p,u,v,l),(p+l*u,v,-u,w),(p+l*u+w*v,-u,-v,l),(p+w*v,-v,u,w))


def refine(img,box):
    """沿四边拟合亮暗过渡中心，长边的斜率共同修正倾角。"""
    p,u,v,l,w,r=box[:6]
    for _ in range(3):
        correction=[]
        rot_num=0.
        rot_den=0.
        for start,tan,normal,size in sides(p,u,v,l,w):
            s=np.arange(1.75,size-1.25,.75)
            signal=profiles(img,start,tan,normal,s[:,None],CROSS)
            a,b,c,d,e,f,g=signal.T
            level=(a+2*b+2*f+g)/6.
            # 只在局部斜坡单调且亮度比稳定时取线性插值。
            offset=(d-level)*1.36/np.maximum(13.,c-e)
            wt=edge_support(signal,r)/(1+(offset/.57)**4)
            offset=offset.clip(-.62,.62)
            z=s-size*.5
            zm=(z@wt)/(wt.sum()+1.e-6)
            rot_num+=((z-zm)*wt)@offset
            rot_den+=((z-zm)**2)@wt
            correction.append((wt@offset)/(wt.sum()+3.))
        dl,dr,dh,dw=correction
        adjust=np.clip(rot_num/(rot_den+500.),-.012,.012)
        center=p+(.5*(l+dw-dr))*u+(.5*(w+dl-dh))*v
        l,w=l-dr-dw,w-dl-dh
        u,v=u*math.cos(adjust)+v*math.sin(adjust),v*math.cos(adjust)-u*math.sin(adjust)
        p=center-u*(.5*l)-v*(.5*w)
    if u[0]<-1.e-5 or (abs(u[0])<=1.e-5 and u[1]<0):
        p,u,v=p+l*u+w*v,-u,-v
    return p,u,v,l,w


def opacity(smoothed,geom,ratio):
    vals=[]
    for start,tan,normal,size in sides(*geom):
        s=np.arange(2.5,size-2.5,1.)
        a,b,c,d=profiles(smoothed,start,tan,normal,s[:,None],np.array([-4.4,-2.55,2.55,4.4])).T
        r=(c+d)/np.maximum(2.,a+b)
        stable=(np.abs(a-b)<18)&(np.abs(c-d)<16)&(b>105)&(abs(r-ratio)<.11)
        vals.extend(r[stable])
    return 1.-float(np.median(vals)) if len(vals)>9 else 1.-ratio


def rate(features, *, require_texture=True):
    """几何与灰度证据的启发式评分，不能解释为概率。"""
    lo,hi,a,b,scatter,leak,gain,texture=features
    long=(lo+hi)/2
    short=(a+b)/2
    clear_caps=(a>.44 and b>.70 and hi>.43 and gain>.72 and scatter<.052 and leak<.07)
    if (not clear_caps and (lo<.25 or long<.34)) or gain<.52 or scatter>.095 or leak>.12 or (require_texture and texture<1.0):
        return 0.
    if short<.27 and (long<.50 or short<.105 or a<.04):
        return 0.
    if clear_caps:
        long=max(long,.45)
    return float(.34*min(1.,long/.76)+.24*min(1.,short/.69)+.18*min(1.,gain/.915)+
                 .14*max(0.,1.-scatter/.135)+.1*max(0.,1.-leak/.15))


AUTO_THRESHOLD=.68


def parallel_neighbor(box,anchors):
    """长边方向接近，彼此分离且能沿长边对齐。同一矩形的重复候选不能相互作证。"""
    p,u,v,l,w,r=box[:6]
    center=p+.5*(l*u+w*v)
    for q,t,n,length,width,ratio,*_ in anchors:
        if abs(u@t)<.99 or abs(ratio-r)>.10: continue
        if min(l,length)<.6*max(l,length) or min(w,width)<.7*max(w,width): continue
        offset=center-(q+.5*(length*t+width*n))
        if abs(offset@t)<.55*min(l,length) and .55*(w+width)<abs(offset@n)<1.9*(w+width):
            return True
    return False


def magnified_fit(gray,box):
    """仅在局部放大后复测原始两条边，不递归扫图。使用偶数边长以精确映射 1.5 倍坐标。"""
    p,u,v,l,w,r=box[:6]
    center=p+.5*(l*u+w*v)
    margin=math.ceil(math.hypot(l,w)*.5+min(.62*l,.70*w+11)+8)
    xy=np.maximum(0,np.floor(center).astype(int)-margin)
    end=np.minimum(gray.shape[::-1],np.ceil(center).astype(int)+margin)
    size=(end-xy)//2*2
    if min(size)<12:return
    x,y=xy
    patch=Image.fromarray(gray[y:y+size[1],x:x+size[0]])
    zoom=patch.resize(tuple(size*3//2),Image.Resampling.BICUBIC)
    smooth=np.asarray(zoom.filter(ImageFilter.GaussianBlur(.62)),float)
    proposal=((p-xy)*1.5,u,v,l*1.5,w*1.5,r,*box[6:])
    alt=get_features(smooth,np.asarray(zoom),proposal,check=True)
    if alt is None:return
    q,t,n,length,width,ratio,evidence=alt
    center2=xy+(q+.5*(length*t+width*n))/1.5
    if np.linalg.norm(center-center2)>max(3.,.18*l):return
    return xy+q/1.5,t,n,length/1.5,width/1.5,ratio,evidence


def strong_corner(evidence):
    """一条长边与一个端面都很清晰时，允许另一长边部分被线稿截断。"""
    lo,hi,_,cap,scatter,leak,gain,_=evidence
    return (lo>=.15 and hi>=.62 and cap>=.80 and scatter<.045 and leak<.035 and gain>=.75)


def improved(original_score,alt):
    if alt is None:return False
    lo,_,_,_,scatter,leak,gain,_=alt[-1]
    stable=(lo>=.41 and gain>=.68 and scatter<.065 and leak<.05)
    partial=(lo>=.30 and strong_corner(alt[-1]))
    return (stable or partial) and rate(alt[-1])>original_score+.015


def complete_dark_end(img,gray,features):
    """一端缺乏封口证据时，在同一对长边上寻找被深色底割断的另一段。 """
    p,u,v,l,w,r,e=features
    lo,hi,weak,strong,scatter,leak,gain,_=e
    if (weak>.11 or strong<.42 or lo<.34 or hi<.55 or gain<.69 or
            scatter>.06 or leak>.04 or w<7.):return
    cross=np.linspace(1.3,w-1.3,min(55,max(8,int(w))))
    # 只搜索未封口的一端，另一端的定位保持独立。
    def cap(origin,axis):
        strip=profiles(img,origin,axis,v,CROSS,cross[:,None])
        return edge_support(strip,r).mean()
    left=cap(p,u)
    right=cap(p+l*u,-u)
    if min(left,right)>.16 or max(left,right)<.30:return
    at_start=left<right
    base,axis=(p,-u) if at_start else (p+l*u,u)
    reach=min(5.*w,1.45*l,256.)
    offsets=np.arange(0.,reach,.5)
    strips=profiles(img,base,axis,v,offsets[:,None,None]-CROSS,cross[None,:,None])
    scores=edge_support(strips,r).mean(1)
    # 亮区中断即停止，避免跨过一段正常背景吸到另一个黑块。
    core=strips[:,:,3]
    dark=np.mean(core<min(65.,255*r*.65),axis=1)
    bright=np.mean(core>255*r+20.,axis=1)
    broken=np.flatnonzero(bright>.36)
    limit=offsets[broken[0]]+1. if len(broken) else reach
    possible=(offsets>max(4.,.27*w))&(offsets<=limit)&(scores>.45)
    peaks=np.flatnonzero(possible & (scores>=np.roll(scores,1)) & (scores>np.roll(scores,-1)))
    for idx in peaks:
        extra=offsets[idx]
        if np.sum(dark[:idx]>.65)<max(5,idx*.12):continue
        # 两个角附近都要有可信的亮暗过渡，排除仅有一条墨线的情况。
        edge=edge_support(strips[idx],r)
        half=len(edge)//2
        if min(edge[:half].mean(),edge[half:].mean())<.24:continue
        q=base+axis*extra if at_start else p
        alt=get_features(img,gray,(q,u,v,l+extra,w,r))
        if alt is None or abs(alt[3]-l-extra)>2.:continue
        a,_,b,_,spread,spill,g,_=alt[-1]
        if a>.25 and b>.28 and spread<.065 and spill<.035 and g>.68 and rate(alt[-1])>=AUTO_THRESHOLD:
            return alt


def flat_seed(box, short):
    """仅检查原始两条长边直接配对、尺寸适中的矩形。"""
    return (len(box) == 6 and max(9., .009*short) <= box[4] <= .14*short
            and 1.5*box[4] <= box[3] <= 8.5*box[4])


def flat_score(features):
    """在保留原始纹理门槛的同时，独立收集因纹理不足落选的四边强候选。"""
    lo, hi, weak, strong, scatter, leak, gain, grain = features
    if (grain >= 1 or lo < .58 or weak < .52 or scatter > .04
            or leak > .025 or gain < .78):
        return 0.
    return rate(features, require_texture=False)


def flat_boxes(img, avg, candidates):
    out = []
    for score, f in sorted(candidates, key=lambda item: -item[0]):
        p,u,v,l,w,r,e = f
        center = p+.5*(u*l+v*w)
        if any(abs(u@t)>.98 and abs((center-c)@t)<.33*length
               and abs((center-c)@n)<.5*width for c,t,n,length,width,*_ in out):
            continue
        p,u,v,l,w = refine(img,f)
        opacity_value = opacity(avg,(p,u,v,l,w),r)
        out.append((p+.5*(u*l+v*w),u,v,l,w,score,opacity_value,e))
    return out


def quiet_core(img, box):
    """初始框中央须近似平涂。用稀疏网格避免遍历很大的内部区域。"""
    p,u,v,l,w,r = box
    samples = profiles(img,p,u,v,l*np.linspace(.15,.85,7)[:,None],w*np.linspace(.22,.78,3))
    return np.std(samples)<9. and np.median(samples) > 24.


def consider_flat(img, box, f, short, candidates):
    if f is None or not flat_seed(box, short):
        return
    score = flat_score(f[-1])
    if score >= .92 and 1.85*f[4] <= f[3] <= 8*f[4] and quiet_core(img,box):
        candidates.append((score, f))



def proposals(img,gray,rects,threshold,flat=None):
    # 先锁定高分框，再处理短边不清晰的候选，避免处理顺序影响结果或补检连锁触发。
    initial=[]
    for box in rects:
        f=get_features(img,gray,box)
        if flat is not None:
            consider_flat(img,box,f,min(gray.shape),flat)
        if f is not None:
            initial.append((rate(f[-1]),f,box))
    anchors=[f for score,f,_ in initial if score>=.80]
    candidates=[]
    for score,f,box in initial:
        lo,_,weak,_,scatter,leak,gain,_=f[-1]
        if (lo>=.32 or strong_corner(f[-1])) and weak<.40 and (score<AUTO_THRESHOLD or leak>.035):
            alt=get_features(img,gray,box,check=True)
            if improved(score,alt):
                score,f=rate(alt[-1]),alt
            # 尺寸较小且独立证据仍不足时，只为相邻的同类色块做第二尺度验证。
            if (score<AUTO_THRESHOLD and box[3]<120 and gain>=.60 and scatter<.08
                    and leak<.15 and parallel_neighbor(box,anchors)):
                alt=magnified_fit(gray,box)
                if improved(score,alt) and parallel_neighbor(alt,anchors):
                    score,f=rate(alt[-1]),alt
        if score>=threshold:
            extended=complete_dark_end(img,gray,f)
            if extended is not None and rate(extended[-1])>=threshold:
                score,f=rate(extended[-1]),extended
            candidates.append((score,f))
    return candidates


def scan(im,threshold=AUTO_THRESHOLD,flat=None,trace=None):
    gray=np.asarray(im.convert('L'))
    short=min(gray.shape)
    if short<48:return [],dict(edges=0,lines=0,pairs=0,candidates=0)
    pts=outline(gray)
    fine=[] if trace is not None else None
    lines=getlines(pts,short,fine=fine)
    rects=pairs(lines)
    img=np.asarray(Image.fromarray(gray).filter(ImageFilter.GaussianBlur(.62)),float)
    avg=np.asarray(Image.fromarray(gray).filter(ImageFilter.BoxBlur(1.)),float)
    if trace is not None:
        trace.update(plane=img,lines=fine)
    pool=[] if flat is not None else None
    candidates=proposals(img,gray,rects,threshold,pool)
    if pool:
        flat.extend(flat_boxes(img,avg,pool))
    out=[]
    for score,features in sorted(candidates,key=lambda z:-z[0]*z[1][3]**.45):
        p,u,v,l,w,r,evidence=features
        center=p+.5*(u*l+v*w)
        if any(abs((center-c)@tu)<.5*(tl+l)-.6*min(l,tl) and abs((center-c)@tv)<.46*max(tw,w) and
               abs(u@tu)>.96 for c,tu,tv,tl,tw,*_ in out):
            continue
        # 同一区域可能同时产生平行、垂直两种局部假设。抑制已经被更大框包含的片段。
        if any(2*abs((center-c)@tu)+abs(u@tu)*l+abs(v@tu)*w < tl+4.5 and
               2*abs((center-c)@tv)+abs(u@tv)*l+abs(v@tv)*w < tw+4.5
               for c,tu,tv,tl,tw,*_ in out):
            continue
        p,u,v,l,w=refine(img,features)
        alpha=opacity(avg,(p,u,v,l,w),r)
        out.append((p+.5*(u*l+v*w),u,v,l,w,score,alpha,evidence))
    return sorted(out,key=lambda q:(q[0][1],q[0][0])),dict(edges=len(pts),lines=len(lines),pairs=len(rects),candidates=len(candidates))


def summarize(box):
    c,u,v,w,h,score,alpha,ev=box
    p=c-.5*(u*w+v*h)
    return [*p,math.degrees(math.atan2(u[1],u[0])),w,h,score,alpha]


def search_scale(size):
    long=max(size)
    if long>1728:
        return 1536./long
    if 500<=long<1024:
        return min(1.8,1200./long)
    return 1.


def original_size(boxes,w,h,sw,sh):
    factor=np.array([w/sw,h/sh])
    out=[]
    for c,u,v,l,t,score,alpha,evidence in boxes:
        a=u*factor
        u=a/np.linalg.norm(a)
        length=l*np.linalg.norm(a)
        width=t*np.linalg.norm(v*factor)
        out.append((c*factor,u,np.array([-u[1],u[0]]),length,width,score,alpha,evidence))
    return out

def detect(im,threshold=AUTO_THRESHOLD,*,flat=None,trace=None):
    """传入独立列表可取得弱纹理候选，不参与原评分、相邻框补检或原框去重。"""
    im=im.convert('L')
    w,h=im.size
    long=max(im.size)
    if trace is not None:
        trace.clear()
        if long<500:trace=None
    scale=search_scale(im.size)
    if scale==1.:
        boxes,report=scan(im,threshold,flat if long>=500 else None,trace)
        if boxes or long>=500 or min(w,h)<48:
            return boxes,report
        scale=1.6
    sw,sh=max(1,round(w*scale)),max(1,round(h*scale))
    scaled=im.resize((sw,sh),Image.Resampling.LANCZOS if scale<1 else Image.Resampling.BICUBIC)
    pending=[] if flat is not None and long>=500 else None
    boxes,report=scan(scaled,threshold,pending,trace)
    if pending:
        flat.extend(original_size(pending,w,h,sw,sh))
    return original_size(boxes,w,h,sw,sh),report

def corners(box):
    c,u,v,l,w=box[:5]
    p=c-.5*(u*l+v*w)
    return np.stack([p,p+u*l,p+u*l+v*w,p+v*w])


def make_mask(size,boxes):
    """按像素中心判断覆盖。二值选区仅用于标注，不表示实际不透明度。"""
    mask=np.zeros((size[1],size[0]),np.uint8)
    for box in boxes:
        c,u,v,l,w=box[:5]
        poly=corners(box)
        x0,y0=np.maximum(np.floor(poly.min(0)).astype(int),0)
        x1,y1=np.minimum(np.ceil(poly.max(0)).astype(int),size)
        if x1<=x0 or y1<=y0: continue
        y,x=np.ogrid[y0:y1,x0:x1]
        dx,dy=x+.5-c[0],y+.5-c[1]
        inside=(abs(dx*u[0]+dy*u[1])<=l/2)&(abs(dx*v[0]+dy*v[1])<=w/2)
        mask[y0:y1,x0:x1][inside]=255
    return Image.fromarray(mask)


def preview(image,boxes,highlight=0,outlines=None):
    """直接在局部透明标注层画轮廓，保留底图分辨率。"""
    output=image.convert('RGB').copy()
    width,height=output.size
    size=int(np.clip(min(width,height)/48,13,52))
    thick=max(2,round(size/9))
    aa=3
    font=None
    for filename in ('arialbd.ttf','DejaVuSans-Bold.ttf','Arial Bold.ttf'):
        try:
            font=ImageFont.truetype(filename,int(.64*size*aa))
            break
        except OSError:
            pass
    if font is None:
        try: font=ImageFont.load_default(size=round(.64*size*aa))
        except TypeError: font=ImageFont.load_default()
    taken=[]
    for i,box in enumerate(boxes,1):
        c,u,v,l,w,score=box[:6]
        poly=corners(box) if outlines is None else np.asarray(outlines[i-1])
        style='#ffdb66' if highlight==i else ('#28f4cc' if score is None or score>=.80 else '#ffae42')
        ink='#0c1b27'
        # 标签伸出短边。优先选画布内、与其他标签间隔较大的一侧。
        options=[]
        for sign in (1,-1):
            for shift in (0.,1.3,-1.3):
                tip=c+u*l*.5*sign
                if outlines is not None:
                    tip=min(poly,key=lambda p:np.linalg.norm(p-tip))
                center=tip+u*size*1.35*sign+v*size*shift
                clipped=np.clip(center,[size*.9,size*.7],[width-size*.9,height-size*.7])
                cost=np.linalg.norm(center-clipped)+size*.25*abs(shift)
                for prev in taken:
                    cost+=max(0,2*size-np.linalg.norm(prev-clipped))*4
                for other in boxes:
                    delta=clipped-other[0]
                    if abs(delta@other[1])<other[3]/2+size*.7 and abs(delta@other[2])<other[4]/2+size*.55:
                        cost+=3*size
                options.append((cost,tip,clipped))
        _,tip,marker=min(options,key=lambda q:q[0])
        taken.append(marker)
        extent=np.vstack([poly,marker])
        origin=np.maximum(0,np.floor(extent.min(0)-size-5).astype(int))
        far=np.minimum(output.size,np.ceil(extent.max(0)+size+5).astype(int))
        zone=Image.new('RGBA',tuple((far-origin)*aa),(0,0,0,0))
        dr=ImageDraw.Draw(zone)
        xy=lambda p: tuple((np.array(p)-origin)*aa)
        vertices=[xy(a) for a in poly]
        for color,sw in ((ink,thick+2),(style,thick)):
            dr.line(vertices+[vertices[0]],fill=color,width=sw*aa,joint='curve')
            dr.line([xy(tip),xy(marker)],fill=color,width=sw*aa)
        mx,my=xy(marker)
        r=size*aa
        dr.rounded_rectangle((mx-r*.78,my-r*.55,mx+r*.78,my+r*.55),radius=r*.32,
                             fill=ink,outline=style,width=max(aa,int(.07*r)))
        dr.text((mx,my-.04*r),f'{i:02d}',fill=style,font=font,anchor='mm')
        zone=zone.resize(tuple(far-origin),Image.Resampling.LANCZOS)
        output.paste(zone,tuple(origin),zone)
    return output



