"""平涂底色与线稿分离。使用原图灰阶限制校正，计算过程不改写源像素。"""
import numpy as np
from split_tone import fade, sample
from polyshape import MAX_RIM


def mean(a,k=1):
    n=k*2+1
    t=np.pad(a,k,mode='edge')
    s=np.pad(t.cumsum(0,dtype=np.float64).cumsum(1),((1,0),(1,0)))
    return (s[n:,n:]+s[:-n,:-n]-s[n:,:-n]-s[:-n,n:])/(n*n)


def reduce_sum(a):
    h,w=a.shape
    t=np.pad(a,((0,h%2),(0,w%2)))
    return t[0::2,0::2]+t[1::2,0::2]+t[0::2,1::2]+t[1::2,1::2]


def diffuse(value,confidence,depth=0):
    # 从粗网格向细网格求解带权平滑方程。只拟合底灰，笔画不加入扩散。
    h,w=confidence.shape
    if min(h,w)<=6 or depth>=5:
        out=np.full((h,w),value.sum()/max(confidence.sum(),1.e-8))
    else:
        coarse=diffuse(reduce_sum(value),reduce_sum(confidence),depth+1)
        y,x=np.ogrid[:h,:w]
        out=sample(coarse,x*.5-.25,y*.5-.25)
    denom=1./(4.+confidence)
    for _ in range(12):
        a=np.pad(out,1,mode='edge')
        out=(a[1:-1,:-2]+a[1:-1,2:]+a[2:,1:-1]+a[:-2,1:-1]+value)*denom
    return out


def background(restored,d):
    # 对原画平坦区域赋高权重。压缩后再反算的内部亮度仅作为弱约束。
    mu=mean(restored)
    var=np.maximum(0.,mean(restored**2)-mu*mu)
    flat=1./(1.+(var/54.)**1.45)
    outer=fade(-d,4.85,6.70)*fade(-d,23.,14.)*fade(mu,138.,190.)*flat
    core=fade(d,2.2,5.)*fade(mu,145.,195.)*flat
    if outer.sum()<13. or core.sum()<4.:return None
    # 比较框内主灰阶与框外平涂。纯白遮挡和高光不能把浅灰底色整体拉亮。
    known=mu[(d>=3.)&(mu>175.)&(var<46.)]
    if len(known)>40:
        shade=float(np.median(known))
        similar=fade(abs(mu-shade),25.,14.)
        if np.sum(outer*similar)>.16*outer.sum() and shade<237.:
            outer*=similar
    anchor=outer*1.95+core*.00034
    return diffuse(anchor*mu,anchor)


def tilted(raw,sides,normals,idx,transmission):
    # 在一条边上独立定位半高点。只有多处交点都支持同一种偏移趋势时才修整残线。
    width=sides[(idx+1)%4][0,0]+sides[(idx+3)%4][0,0]
    if width<14:return False
    normal=np.asarray(normals[idx])
    tangent=np.asarray(normals[(idx+3)%4])
    pos=-normal[:,None]*sides[idx][0,0]
    t=np.arange(2.,width-1.,max(1.,width/400.))
    pos=pos+tangent[:,None]*(t-sides[(idx+3)%4][0,0])
    d=np.arange(-3.75,3.8,.25)[:,None]
    x,y=pos[:,None,:]+normal[:,None,None]*d
    profiles=sample(raw,x,y)
    a,b=np.median(profiles[:6],axis=0),np.median(profiles[-6:],axis=0)
    ok=(a>160.)&(b>32.)&(abs(b-a*transmission)<17.)
    mid=(a+b)*.5
    i=np.maximum(1,(profiles<mid).argmax(0))
    j=np.arange(len(t))
    z=d[i-1,0]+.25*(profiles[i-1,j]-mid)/np.maximum(.01,profiles[i-1,j]-profiles[i,j])
    ok &= abs(z)<1.55
    for radius in (.43,.24):
        if ok.sum()<max(10,.42*len(t)):return False
        u,v=t[ok],z[ok]
        slope=((u-u.mean())@v)/max(1.,np.sum((u-u.mean())**2))
        offset=np.median(v-slope*u)
        ok &= abs(z-slope*t-offset)<radius
    return ok.sum()>.4*len(t) and np.ptp(t[ok])*abs(slope)>.64 and abs(slope)<.1


def along(raw,old,bg,dist,sides,normals,alpha):
    # 跨边界寻找仍然连续的笔画。沿边只有孤立残点时，允许延续两侧的底色。
    y,x=np.nonzero((dist>=-1.67)&(dist<4.3))
    k=np.argmin(np.stack([d[y,x] for d in sides]),axis=0)
    nx,ny=np.asarray(normals)[k].T
    z=dist[y,x]
    def at(t,field):
        return sample(field,x+(t-z)*nx,y+(t-z)*ny)
    outer=np.stack([at(t,old)-at(t,bg) for t in (-4.25,-3.1,-2.35)])
    inner=np.stack([at(t,old)-at(t,bg) for t in (2.9,3.8,4.85)])
    a=np.median(outer,axis=0)
    b=np.median(inner,axis=0)
    smooth=fade(abs(a),28.,6.)*fade(abs(b),36.,10.)
    ink=np.minimum(outer.min(0),inner.min(0))
    smooth*=fade(ink,-70.,-17.)
    g=raw[y,x]
    smooth*=fade(g-(1-alpha)*bg[y,x],-36.,-12.)*fade(z,4.2,2.4)
    smooth*=fade(at(-2.3,raw)-at(2.6,raw),25.,97.)
    outside=at(-1.9,raw)
    inside=at(2.25,raw)
    ref=bg[y,x]
    consistent=fade(outside-ref,-53.,-20.)*fade(abs(inside-(1-alpha)*ref),30.,12.)
    consistent*=fade(outside-inside,42.,86.)*fade(g-(1-alpha)*ref,-34.,-16.)
    consistent*=fade(abs(z),1.92,1.25)
    # 真实笔画穿过边界时，沿切线偏移一两像素往往比原点明显亮。
    # 同一条边平移或倾斜时则有一整段切向相似的亮度剖面。
    tangents=np.stack([sample(raw,x+t*ny,y-t*nx) for t in (-2.2,-1.3,1.3,2.2)])
    mismatch=np.median(tangents,axis=0)-g
    skew=np.array([tilted(raw,sides,normals,i,1.-alpha) for i in range(4)])
    reliable=skew[k]
    consistent*=np.where(reliable,fade(mismatch,82.,30.),0.)
    smooth*=np.where(reliable,1.,fade(abs(old[y,x]-ref),34.,12.))
    support=np.zeros_like(raw)
    support[y,x]=smooth
    crossing=np.zeros_like(raw)
    crossing[y,x]=consistent
    return support,crossing


def neighbors(a):
    for i,j in ((0,1),(1,0),(1,1),(1,-1)):
        yield np.roll(a,(i,j),(0,1)),np.roll(a,(-i,-j),(0,1))


def finish(raw,old,win,sides,normals,alpha,report):
    if min(raw.shape)<14 or raw.size>540000 or alpha<.3:
        report['detail_skipped']=True
        return old
    d=np.minimum.reduce(sides)
    inside=win>0
    fg=(d>.7)&(raw>255.*(1.-alpha)+26.)
    g=np.where(inside,old,raw)
    if 'original_opacity' in report:
        return narrow(raw,g,d,win,alpha,report)
    bg=background(g,d)
    if bg is None:
        report["detail_skipped"]=True
        return old
    err=g-bg
    seam,crossing=along(raw,g,bg,d,sides,normals,alpha)
    # 与附近同底色的像素一起还原，不允许暗线周围的亮点在反算时变成光圈。
    bright=fade(err,10.,24.)
    cluster=mean(bright)
    glint=fade(cluster,.24,.71)*fade(mean(bright,2),.11,.52)
    neighbors_dark=np.maximum.reduce([np.minimum(-p,-q) for p,q in neighbors(err)])
    ink=fade(-err,11.,34.)*fade(neighbors_dark,3.,17.)
    retain=np.where(err>=0.,bright*(.1+.9*glint),fade(-err,11.,35.))
    retain=np.maximum(retain,ink)
    # 拉回偏离两侧参考色的孤立像素，保留沿同一方向延伸的线。
    retain*=1.-seam*(1.-ink)*fade(err,-110.,-40.)
    value=bg+err*retain
    # 局部参考不同于周围底色时，只去掉量化台阶，避免涂平原有明暗交界。
    w=fade(g,135.,205.)*fade(abs(err),35.,16.)
    mass=mean(w,3)
    near=mean(w*g,3)/np.maximum(mass,.001)
    trust=1.-fade(abs(near-bg),6.,13.)*fade(mass,.35,.78)
    local_tone=np.where(abs(g-near)<16.,near,g)
    value=value*trust+(1.-trust)*(.38*local_tone+.62*g)
    confidence=fade(bg,155.,198.)
    # 在调子突变或线条密集处保守混合，减少真笔画损失。
    local=mean((abs(err)<13.).astype(float),2)
    confidence*=.13+.87*fade(local,.42,.81)
    confidence*=fade(abs(mean(err,1)),24.,11.)
    confidence*=np.where(err>0,fade(err,24.,12.),1.)
    confidence*=fade(abs(err),25.,12.)
    confidence*=fade(mean(np.minimum(abs(err),25.),1),17.,6.)
    enhanced=g+(value-g)*confidence
    # 大片平坦底灰会有成片的灰阶台阶，先检查同一底色能否在更大的邻域里延续。
    # 要求画纸和内侧都有充分证据，且不影响真实大片白色和连续高光。
    span=min(sides[k][0,0]+sides[k+2][0,0] for k in (0,1))
    coherent=fade(mean((abs(err)<17.).astype(float),5),.60,.91)
    coherent*=fade(mean((abs(err)<14.).astype(float),6),.18,.62)
    coherent*=fade(mean((g>=253.).astype(float),4),.72,.25)
    coherent*=fade(err,-22.,-9.)*fade(err,54.,24.)*(1.-glint*fade(err,15.,24.))
    coherent*=fade(bg,172.,207.)
    coherent*=fade(span,14.,30.)
    enhanced+=coherent*(bg-enhanced)
    # 周围确为同一灰阶的漫画平涂时，消除小框内部残余的整片偏亮。
    ring=(d<-4.85)&(d>-12.)
    mu=mean(g)
    quiet=ring&(mu>160.)&(mean(g*g)-mu*mu<22.)
    if quiet.sum()>.68*ring.sum() and quiet.sum()>24:
        lo,level,hi=np.percentile(mu[quiet],[5.,50.,95.])
        if hi-lo<3.6:
            delta=g-level
            confidence=fade(delta,-17.,-4.)*fade(delta,28.,16.)
            confidence*=1.-fade(mean((delta>15.).astype(float),1),.4,.82)
            confidence*=fade(mean((delta<-38.).astype(float),1),.65,.12)
            enhanced+=confidence*(level-enhanced)
    enhanced+=crossing*(bg-enhanced)
    # 让跨边的成片高光连续。禁止把一侧高光插值成平涂而留下斜向截口。
    spec=fade(g-bg,12.,23.)*fade(g,227.,245.)
    preserve=fade(mean(spec),.25,.65)*fade(mean(spec,3),.12,.45)
    enhanced+=preserve*(g-enhanced)
    use=inside&(~fg|(crossing>.56))&(raw>7)
    report['blend_pixels']=int((use&(abs(enhanced-old)>.5)).sum())
    # 部分 WebP 振铃落在旧柔边之外。只在可见选区内微调平坦的画纸。
    outer=(~inside)&(d>-MAX_RIM)
    strength=fade(abs(g-bg),22.,10.)*fade(-d,MAX_RIM,4.0)*fade(bg,154.,200.)
    stability=mean((abs(g-bg)<17.).astype(float))
    strength*=fade(stability,.5,.85)*fade(mean((abs(g-bg)<15.).astype(float),2),.48,.83)
    strength*=fade(abs(mean(err)),11.,4.)*trust
    strength*=1.-preserve
    halo=outer&(strength>.04)
    enhanced[halo]=g[halo]+(bg[halo]-g[halo])*strength[halo]
    report['rim_candidates']=int((halo&(abs(enhanced-g)>.5)).sum())
    return np.where(use|halo,enhanced.clip(0,255),old)



def narrow(raw,g,d,win,alpha,report):
    # 笔画占据大半宽度时，沿局部主方向做短距离平滑，保留跨笔画的反差。
    y,x=np.nonzero((win>0)&(d>-.85))
    if not len(y):return g
    gy,gx=np.gradient(g)
    a,b,c=[mean(p,2)[y,x] for p in (gx*gx,gy*gy,gx*gy)]
    angle=.5*np.arctan2(2.*c,a-b)
    nx,ny=np.cos(angle),np.sin(angle)
    reliability=np.hypot(a-b,2.*c)/(a+b+50.)
    v=g[y,x]
    aligned=np.stack([sample(g,x+t*ny,y-t*nx) for t in (-1.85,-1.,1.,1.85)])
    across=.5*(sample(g,x+nx,y+ny)+sample(g,x-nx,y-ny))
    target=.5*aligned.mean(0)+.5*np.median(aligned,axis=0)
    shift=np.clip((target-v)*.45,-24.,24.)+np.clip((v-across)*.22,-16.,16.)
    strength=fade(d[y,x],-.85,.40)*fade(reliability,.09,.69)
    strength*=fade(np.ptp(aligned,axis=0),141.,43.)*fade(v,10.,38.)*fade(v,254.,208.)
    strength*=raw[y,x]<(255.*(1-alpha)+25.)
    out=g.copy()
    out[y,x]=np.clip(v+shift*strength,0,255)
    report['blend_pixels']=int((abs(out-g)>.5).sum())
    report['line_guided']=True
    return out
