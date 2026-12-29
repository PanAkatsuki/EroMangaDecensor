"""局部透过率与柔边拟合。只用当前选区附近的亮度，不依赖页码、作者或全书统计。"""
from functools import lru_cache
from pathlib import Path
import numpy as np
from split_tone import sample,fade
import cv2

def curve(x):
    z=np.clip(x,-4.,4.)
    return .5+.5*np.tanh(.79788456*(z+.044715*z*z*z))

def weighted(v,w,default):
    if not len(w) or w.sum()<1.e-6:return default
    idx=np.argsort(v)
    return float(v[idx[np.searchsorted(np.cumsum(w[idx]),w.sum()*.50)]])

def calibrate(raw,sides,normals,prior,manual):
    d=np.minimum.reduce(sides)
    if raw.size>450000 or d.max()<2.1:return
    inside=raw[d>min(2.55,d.max()*.62)]
    if inside.size<20:return
    p50,p90=np.percentile(inside,[50,90])
    if p90<=9 or (p50<=6 and p90<20):return
    axes=[]
    for k,(dist,(nx,ny)) in enumerate(zip(sides,normals)):
        depth=float(dist[0,0]+sides[(k+2)%4][0,0])
        length=float(sides[k-1][0,0]+sides[(k+1)%4][0,0])
        if length<6.:continue
        reach=min(4.,depth*.45)
        # 采样间隔近似为 1 像素。外侧取局部亮底，以减少网点和墨线污染。
        y,x=np.nonzero((abs(dist)<.57)&(np.minimum(sides[k-1],sides[(k+1)%4])>1.7))
        if len(y)<3:continue
        t=dist[y,x]
        along=sides[k-1][y,x]-length/2
        def at(positions):
            q=np.asarray(positions)[:,None]-t
            return sample(raw,x+nx*q,y+ny*q)
        pr=at([-4.9,-3.8,-2.8,reach-.65,reach+.3,reach+.98])
        high=np.median(pr[:3],axis=0)
        low=np.median(pr[3:],axis=0)
        ratio=low/np.maximum(high,1.)
        w=fade(high,85,185)*fade(high-low,34,92)
        w*=(.22+.78/(1.+np.ptp(pr[:3],axis=0)/13.))/(1.+np.ptp(pr[3:],axis=0)/10.)
        w*=((ratio>.032)&(ratio<.84)&(low>6))
        axes.append((k,length,reach,along,high,low,ratio,w,x,y,t))
    if not axes:return
    vals=np.concatenate([a[6] for a in axes])
    weights=np.concatenate([a[7] for a in axes])
    support=weights.sum()
    center=weighted(vals,weights,1.-prior)
    width=max(.010,center*.085)
    for _ in range(3):
        keep=weights/(1.+((vals-center)/width)**2)
        if keep.sum()>.5:center=float(keep@vals/keep.sum())
    valid=int(((abs(vals-center)<width*1.55)&(weights>.07)).sum())
    strength=float(keep.sum()/max(.01,support))
    # 当边缘都落在网点内，参考内外两个亮度分布的上部。高亮前景不计入。
    outer=raw[(d< -2.5)&(d> -9.)]
    if len(outer)<12:return
    high=float(np.percentile(outer,88))
    if high<94:return
    if support>2.4 and valid>=5 and strength>.26:
        candidate=inside[inside<min(246,center*301+13)]
        if candidate.size>.54*inside.size and high>158:
            q=float(np.percentile(candidate,88))/high
            if abs(q-center)<width*1.6:
                center+=float(np.clip((1.-strength)*.52,0,.39))*(q-center)
    elif p90<184 and p90>=10 and high>162 and p90<.78*high:
        upper=p90/high
        if center<.11 or prior<=.49 or abs(upper+prior-1)<.074:
            center=upper
        else:center=1.-prior
    else:return
    if manual is None:
        if not .037<center<.83:return
        trans=float(np.clip(center,.05,.91))
    else:
        trans=1.-manual
        if trans>=.88:return
    # 在各边的明暗交点估计偏移、倾角误差和抗锯齿宽度，再用原像素收敛。
    offsets=np.zeros((4,3))
    offsets[:,2]=.53
    for k,length,reach,along,high,low,ratio,w,x,y,t in axes:
        nx,ny=normals[k]
        z=np.arange(-2.75,2.76,.25)[:,None]
        profile=sample(raw,x+nx*(z-t),y+ny*(z-t))
        norm=(high-profile)/np.maximum(1.,high-low)
        idx=np.maximum(1,np.argmax(norm>=.5,axis=0))
        col=np.arange(len(t))
        pos=z[idx-1,0]+.25*np.clip((.5-norm[idx-1,col])/np.maximum(.001,norm[idx,col]-norm[idx-1,col]),0,1)
        good=w/(1.+((ratio-trans)/max(.026,trans*.18))**2)
        good*=(np.max(norm,axis=0)>.74)&(norm[0]<.32)&(abs(pos)<2.35)
        if good.sum()<1.05:continue
        mid=weighted(pos,good,0.)
        u=along/max(1.,length*.5)
        p=np.array([mid,0.,.53])
        for cutoff in (.65,.29,.18):
            mat=np.stack([np.ones_like(u),u])
            weights=good/(1.+((pos-p[0]-p[1]*u)/cutoff)**2)
            wm=mat*weights
            p[:2]=np.linalg.solve(wm@mat.T+np.diag([.013,.30]),wm@pos)
        # 无插值的原始强度剖面，防止采样本身模糊边缘。
        dist=sides[k]
        yy,xx=np.nonzero((abs(dist)<3.5)&(np.minimum(sides[k-1],sides[(k+1)%4])>1.5))
        u=(sides[k-1][yy,xx]-length/2)/max(1.,length*.5)
        t=dist[yy,xx]
        pix=raw[yy,xx]
        local=[sample(raw,xx+nx*(a-t),yy+ny*(a-t)) for a in (-3.1,-4.3,reach,reach+.73)]
        paper=.5*(local[0]+local[1])
        shade=.5*(local[2]+local[3])
        weight=fade(paper,97,170)*fade(paper-shade,32,97)
        weight/=1.+((shade-trans*paper)/14.)**2+((local[0]-local[1])/28.)**2
        wt0=weight.sum()
        if wt0<2.:continue
        observed=(paper-pix)/np.maximum(1.,paper-shade)
        baseline=p.copy()
        for j in range(4):
            z=(t-p[0]-u*p[1])/p[2]
            der=np.exp(-.5*z*z)*.3989423/p[2]
            err=curve(z)-observed
            wt=weight/(1+(err/(.19 if j<2 else .092))**2)
            jac=np.stack([der,der*u,der*z])
            mat=jac*wt
            prior_w=np.array([.085,.19,.17])
            p+=np.linalg.solve(mat@jac.T+np.diag(prior_w),mat@err-prior_w*(p-baseline))
            p=np.clip(p,[-2.25,-1.5,.23],[2.25,1.5,1.35])
        offsets[k]=p
    result=np.ones_like(d)
    nearest=np.full_like(d,1.e6)
    for k,dist in enumerate(sides):
        off,slope,blur=offsets[k]
        length=sides[k-1][0,0]+sides[(k+1)%4][0,0]
        z=dist-off-slope*(2.*sides[k-1]/length-1.)
        nearest=np.minimum(nearest,z)
        result*=curve(z/blur)
    return trans,result,nearest,valid,strength,offsets


def maps(raw,trans,mask,dist,release=None):
    import foreground
    # 残差基准保留未剪裁的反算亮度作为一个独立特征。
    inv=raw/np.maximum(.045,1.-(1.-trans)*mask)
    protected=foreground.protected(raw,trans,dist)
    if release is not None:protected &= ~release
    anchor=np.where(protected,raw,np.minimum(255.,inv))
    return anchor.astype('f'),protected,inv.astype('f')

def describe(raw,trans,mask,dist,release=None):
    base,protect,inv=maps(raw,trans,mask,dist,release)
    def blur(a,s):return cv2.blur(a,(s,s))
    m=mask.astype('f')
    g=raw.astype('f')
    b=(base-178.)/83.
    channels=[b,(g-120.)/112.,m*2-1.,np.clip((inv-base)/56.,0.,3.)]
    extra=[np.clip(dist*.43,-1.5,1.5),np.full_like(b,(trans-.225)*5.),np.full_like(b,.14/trans-.95),
           np.clip((g-255.*trans)/28.,-2.,2.),protect.astype('f')]
    for s in (3,7,13):
        mu=blur(b,s)
        extra.extend([mu,np.sqrt(np.maximum(0.,blur(b*b,s)-mu*mu)),np.clip((b-mu)*3.,-3.,3.)])
    extra.extend([(cv2.dilate(base,np.ones((3,3),'uint8'))-base)/60.,
                  (base-cv2.erode(base,np.ones((3,3),'uint8')))/60.])
    return base,protect,[a.astype('f') for a in channels],np.stack(extra,axis=2).astype('f')

def features(channels,extra,y,x):
    parts=[]
    for a,w in zip(channels,(7,5,5,3)):
        mat=np.lib.stride_tricks.sliding_window_view(a,(w,w))
        parts.append(mat[y-w//2,x-w//2].reshape(len(y),-1))
    return np.concatenate(parts+[extra[y,x]],axis=1)

@lru_cache(maxsize=1)
def weights():
    with np.load(Path(__file__).with_name('residual.npz'),allow_pickle=False) as data:
        return tuple((data[f'w{i}'],data[f'b{i}']) for i in range(4))

def estimate(x):
    for i,(w,b) in enumerate(weights()):
        x=x@w+b
        if i<3:x=np.maximum(x,.08*x)
    return x.ravel()*44.


def apply(raw,baseline,window,profile,neural,level,step,report,sides,normals,detail_mode=False,lines=True,screen=True,release=None,*,observe=None):
    trans,mask,dist,count,strength,offset=profile
    if neural:
        base,protect,channels,extra=describe(raw,trans,mask,dist,release)
    else:
        base,protect,_=maps(raw,trans,mask,dist,release)
    # 先依据局部几何校正，再将可信原像素与原有的网点、平涂处理合并。
    core=fade(dist,.45,2.8)
    seam=1.-core
    structure=np.sqrt(np.maximum(0.,cv2.blur(base*base,(3,3))-cv2.blur(base,(3,3))**2))
    change=float(np.max(abs(offset[:,:2])))
    confidence=float(np.clip(strength*1.4,.18,1.)*np.clip(count/18.,.2,1.))
    value=base.copy()
    if neural:
        y,x=np.nonzero((dist> -2.55)&~protect)
        inside=(y>=3)&(x>=3)&(y<raw.shape[0]-3)&(x<raw.shape[1]-3)
        x,y=x[inside],y[inside]
        for j in range(0,len(x),8192):
            a,b=y[j:j+8192],x[j:j+8192]
            xx=features(channels,extra,a,b)
            dy=estimate(xx)
            cap=24.+seam[a,b]*74.+fade(.23-trans,0.,.17)*29.
            value[a,b]+=np.clip(dy,-cap,cap)*fade(structure[a,b],.15,2.5)
        # 高频网点中心尽量保留物理反算结果。压缩振铃主要集中在边界附近。
        detail=cv2.blur(fade(structure,10.,37.).astype('f'),(7,7))
        edge=fade(dist,4.9,1.05)
        preserve_ink=fade(base,182.,48.)*fade(structure,12.,37.)
        amount=np.maximum(edge,(1.-.88*detail)*(1.-.78*preserve_ink))
        amount*=1.-.62*preserve_ink*fade(dist,.65,2.45)
        value=base+amount*(value-base)
        report['neural_pixels']=int(np.sum(abs(value-base)>.5))
    else:
        # 平滑区只消除局部量化噪声。对高频网点和笔画保留反算值。
        smooth=cv2.bilateralFilter(base,5,float(np.clip(4./trans,7.,26.)),1.3)
        value+=.78*(smooth-base)*fade(structure,32,5)
    soft=fade(dist,-2.3,-.7)
    if neural:
        mix=.89*seam+(.42+.47*fade(structure,8.,42.))*core
    else:
        mix=seam*(.43+.37*fade(change,.11,.57)) + core*(.38+.33*fade(structure,10,58))
    mix=mix*(.65+.35*confidence)
    if step:mix=np.maximum(mix,.74*core)
    mix=np.maximum(mix,.92*core*fade(structure,23.,65.))
    # 只允许抗锯齿范围内的外侧像素参与；高亮前景直接从输入读取。
    corrected=baseline+mix*(value.clip(0,255)-baseline)
    corrected=raw+soft*(corrected-raw)
    obvious=(dist>.90)&(raw>255.*trans+25.)&(cv2.blur((raw>255.*trans+20.).astype('f'),(3,3))>.35)
    if observe:observe('edge_mix',corrected)
    protected=protect|obvious
    corrected=np.where(protected,raw,corrected)
    if observe:
        observe('edge_protect',corrected)
    corrected=transition(raw,corrected,mask,dist,trans,sides,normals,protected,structure,report)
    if observe:observe('edge_transition',corrected)
    if detail_mode and level>0:
        from texture import detail
        previous=corrected
        corrected=detail(raw,corrected,profile,protected,report,neural,lines,screen,release,observe=observe)
        if sides is not None:
            from edge_profile import refine
            corrected=refine(raw,corrected,trans,dist,sides,normals,protected,report,previous,mask)
            if observe:observe('edge_profile',corrected)
    result=baseline+level*(corrected-baseline)
    if observe and level!=1.:observe('edge_amount',result)
    report.update(profile_count=int(count),profile_confidence=round(confidence,3),profile_shift=round(change,3),
                  foreground_kept=int(protected.sum()),adaptive_pixels=int(np.sum(abs(result-baseline)>.5)))
    return np.clip(result,0,255),np.where(soft>0,np.maximum(window,mask),window)


def transition(raw,fixed,mask,dist,trans,sides,normals,protect,structure,report):
    """只在同一条平缓底色贯穿内、外两侧时，用两端灰度修正窄边压缩残影。"""
    y,x=np.nonzero((dist> -2.35)&(dist<4.25)&~protect)
    if not len(x):return fixed
    z=dist[y,x]
    if sides is None:
        # 内框为多边形时分别检查法线的两端，避免沟槽和对边串色。
        nx,ny=normals[0][y,x],normals[1][y,x]
        depth=4.25
        inward=sample(dist,x+(depth-z)*nx,y+(depth-z)*ny)
        outward=sample(dist,x-(z+3.5)*nx,y-(z+3.5)*ny)
        width=2.*np.maximum(0.,inward)
        along=np.maximum(0.,-outward)
    else:
        k=np.argmin(np.array([a[y,x] for a in sides]),axis=0)
        nx,ny=np.asarray(normals)[k].T
        width=np.array([a[0,0]+sides[(j+2)%4][0,0] for j,a in enumerate(sides)])[k]
        along=np.array([np.minimum(sides[j-1][y,x],sides[(j+1)%4][y,x]) for j in range(4)])[k,np.arange(len(x))]
        depth=np.minimum(4.7,.48*width)
    def read(t,s):
        return sample(raw,x+(t-z)*nx-s*ny,y+(t-z)*ny+s*nx)
    outer=np.stack([read(t,s) for t in (-3.15,-4.55,-5.75) for s in (-1.,0.,1.)])
    inner=np.stack([read(depth+t,s) for t in (-.7,.6) for s in (-1.,0.,1.)])
    high=np.median(outer,axis=0)
    low=np.median(inner,axis=0)
    g=raw[y,x]
    trust=fade(high,118,182)*fade(width,5.,8.)*fade(along,.0,2.7)
    trust*=fade(np.median(abs(outer-high),axis=0),13.,2.6)
    trust*=fade(np.median(abs(inner-low),axis=0),10.,2.5)
    trust*=fade(abs(low-trans*high),max(11.,trans*37),max(3.4,trans*9))
    err=g-(high+mask[y,x]*(low-high))
    trust*=fade(abs(err),67.,21.)
    # 两侧存在深色笔画，或像素比内部平台还暗，优先保留笔画。
    continuity=np.minimum(high-np.min(outer[1::3],axis=0),(low-np.min(inner[1::3],axis=0))/trans)
    trust*=1.-fade(continuity,14.,52.)
    trust*=fade(g-low,-max(11.,trans*52.),-max(4.,trans*19.))*fade(g,3,10)
    trust*=fade(z,-2.35,-1.05)*fade(z,4.25,2.05)
    trust*=1.-fade(structure[y,x],37.,89.)*fade(abs(err),16.,48.)
    weight=np.clip((z+2.8)/(depth+2.8),0.,1.)
    target=high+weight*np.clip(low/trans-high,-16.,16.)*fade(trans,.065,.29)
    result=fixed.copy()
    result[y,x]+=.89*trust*(target-fixed[y,x])
    report['seam_pixels']=int(np.sum(abs(result[y,x]-fixed[y,x])>.5))
    return result

