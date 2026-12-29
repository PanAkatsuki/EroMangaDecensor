"""半透明条检测器，输出原图坐标的旋转矩形和每条边的测量值。"""
import numpy as np
import cv2
cv2.setNumThreads(1)


def blobs(gray):
    # 多档亮度分割，保留短边不明显或两侧被截断的候选。
    H,W=gray.shape
    blur=cv2.GaussianBlur(gray,(5,5),.72)
    kernel=np.ones((3,3),np.uint8)
    regions={}
    for lo,hi,gap in [(18,143,5),(14,114,5),(14,87,3),(30,163,4),(40,113,2),(42,140,2)]:
        m=cv2.inRange(blur,lo,hi)
        m=cv2.morphologyEx(m,cv2.MORPH_OPEN,kernel)
        m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((gap,gap),np.uint8),anchor=(gap//2,gap//2))
        ct,_=cv2.findContours(m,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        for curve in ct:
            area=cv2.contourArea(curve)
            if area<36 or area>.42*H*W:continue
            (x,y),(w,h),a=cv2.minAreaRect(curve)
            if h>w:w,h,a=h,w,a+90
            if h<2.4 or w<8.5 or w>23*h+10 or area<.39*h*w:continue
            shift=.5-float(gap%2==0)
            row=(x+shift,y+shift,w+2.2,h+2.2,a%180)
            regions.setdefault(tuple(round(t) for t in row),row)
    return list(regions.values())


def read(im,xy):
    shape=xy.shape[:-1]
    coords=np.ascontiguousarray(xy.reshape(-1,2).astype(np.float32)-.5)
    size=len(coords)
    if not size:return np.empty(shape,dtype='f')
    r=cv2.remap(im,np.pad(coords,((0,-size%256),(0,0))).reshape(-1,256,2),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return r.ravel()[:size].reshape(shape).astype('f')


def axes(boxes):
    a=np.deg2rad(boxes[:,4])
    t=np.stack((np.cos(a),np.sin(a)),1)
    v=np.stack((-t[:,1],t[:,0]),1)
    return np.stack((t,v,-t,-v),1),boxes[:,[3,2,3,2]],boxes[:,[2,3,2,3]]


def clip01(x):return np.clip(x,0.,1.)


def quick(gray,boxes):
    axes4,span,depth=axes(boxes)
    c=boxes[:,:2]
    x=axes4[:,0,None,None,:]
    y=axes4[:,1,None,None,:]
    coords=c[:,None,None,:]+x*np.linspace(-.39,.39,11,dtype='f')[None,None,:,None]*boxes[:,None,None,2:3]+y*np.linspace(-.36,.36,7,dtype='f')[None,:,None,None]*boxes[:,None,None,3:4]
    data=read(gray,coords).reshape(len(c),-1)
    good=(data>16)&(data<180)
    inside=(good.mean(1)>.52)&((data>189).mean(1)<.35)
    if not inside.any():return boxes[:0]
    boxes=boxes[inside]
    axes4,span,depth=axes4[inside],span[inside],depth[inside]
    mid=boxes[:,None,None,:2]+axes4[:,:,None,:]*depth[:,:,None,None]*.5
    pos=mid+np.roll(axes4,-1,axis=1)[:,:,None,:]*np.linspace(-.39,.39,13,dtype='f')[None,None,:,None]*span[:,:,None,None]
    jump=read(gray,pos+axes4[:,:,None,:]*2.5)-read(gray,pos-axes4[:,:,None,:]*2.)
    votes=(jump>39).mean(2)
    return boxes[(votes.max(1)>.35)&(votes.sum(1)>.90)]


def profile(gray,boxes,count=25,refining=False):
    ax,span,depth=axes(boxes)
    c=boxes[:,:2]
    along=np.roll(ax,-1,axis=1)
    t=np.linspace(-.48,.48,count,dtype='f')[None,None,:]*np.maximum(1.,span[:,:,None]-2.)
    center=c[:,None,:]+.5*ax*depth[:,:,None]
    points=center[:,:,None,:]+along[:,:,None,:]*t[:,:,:,None]
    z=np.arange(-5.,5.1,.5,dtype='f')
    q=read(gray,points[:,:,:,None,:]+ax[:,:,None,None,:]*z[None,None,None,:,None])
    # 为各边统一估计阶跃中心，再对同组长边联合拟合倾角。
    a,b,m,f,g=q[...,:-12],q[...,3:-9],q[...,6:-6],q[...,9:-3],q[...,12:]
    lo=b*.67+a*.33
    hi=f*.67+g*.33
    gap=hi-lo
    slope=q[...,8:-4]-q[...,4:-8]
    ratio=lo/np.maximum(hi,1.)
    valid=clip01((hi-92.)/42.)*clip01((lo-8.)/25.)*clip01((183.-lo)/27.)*clip01((gap-23.)/36.)
    stable=1./(1.+((a-b)**2+(f-g)**2)/1400.)
    offset=np.abs(m-.5*(lo+hi))/(.12*abs(gap)+11.)
    support=valid*stable*clip01((slope-7.)/(.50*abs(gap)+1.))/(1.+offset**2)
    scale=z[6:-6]
    pooled=support.mean(2)
    j=np.argmax(pooled-.021*abs(scale),axis=2)
    sample_at=lambda field:np.take_along_axis(field,j[:,:,None,None],axis=-1)[...,0]
    w=sample_at(support)
    mid=sample_at(m)
    err=(.5*sample_at(hi+lo)-mid)/np.maximum(sample_at(slope),16.)*1.5
    offset=scale[j,None]+np.clip(err,-.75,.75)
    frac=w.mean(2)
    if refining:
        # 长边共享方向，短边参照较弱时保留原端点。
        weight=w**1.5
        mass=weight.sum(2)
        delta=(offset*weight).sum(2)/np.maximum(mass,.01)
        delta=np.where(frac>.09,delta,0.)
        mu=(t*weight).sum(2)/(mass+1e-6)
        dt=t-mu[:,:,None]
        den=np.sum((dt**2)*weight,axis=(1,2))
        turn=-np.sum(dt*offset*weight,axis=(1,2))/(den+24.)
        turn=np.clip(turn,-.048,.048)
        delta+=mu*turn[:,None]*(frac>.09)
        out=boxes.copy()
        out[:,:2]+=.5*(ax*delta[:,:,None]).sum(1)
        out[:,2:4]+=delta[:,:2]+delta[:,2:]
        out[:,4]+=np.rad2deg(turn)
        return out
    return w,frac,sample_at(ratio),sample_at(lo),sample_at(hi),scale[j]


def assess(gray,boxes,src):
    w,f,ratio,lo,hi,offset=profile(gray,boxes,37)
    ax,span,depth=axes(boxes)
    x=ax[:,0,None,None,:]
    y=ax[:,1,None,None,:]
    coords=boxes[:,None,None,:2]+x*np.linspace(-.455,.455,23,dtype='f')[None,None,:,None]*boxes[:,None,None,2:3]+y*np.linspace(-.41,.41,13,dtype='f')[None,:,None,None]*boxes[:,None,None,3:4]
    data=read(gray,coords).reshape(len(boxes),-1)
    med=np.sum(ratio*w**2,axis=(1,2))/(1.e-5+np.sum(w**2,axis=(1,2)))
    consist=np.mean(w/(1+((ratio-med[:,None,None])/.085)**2),axis=2)
    leak=(data>med[:,None]*255+18).mean(1)
    low=(data<15).mean(1)
    quality=np.sort(consist,axis=1)
    good=(quality[:,1]*.23+quality[:,2]*.32+quality[:,0]*.12+quality[:,3]*.33)
    scores=good-.46*leak-.24*low-.022*abs(offset).mean(1)
    # 在未模糊的原始灰度下验证内部是否近似为统一的乘性叠层。
    px=read(src,coords).reshape(len(boxes),-1)
    percentiles=np.percentile(px,[2,10,50,85,95,99],axis=1).T
    white=percentiles[:,4:5]
    peak=(abs(px-white)<5.).mean(1)
    flat=(abs(px-percentiles[:,2:3])<4.).mean(1)
    clips=(px>med[:,None]*255+11).mean(1)
    edges=boxes[:,None,None,:2]+ax[:,:,None,:]*.5*depth[:,:,None,None]+np.roll(ax,-1,axis=1)[:,:,None,:]*np.linspace(-.45,.45,33,dtype='f')[None,None,:,None]*span[:,:,None,None]
    side=read(src,edges[:,:,:,None,:]+ax[:,:,None,None,:]*np.array([-3.,-1.75,-1.,1.,1.75,3.,5.],dtype='f')[None,None,None,:,None])
    aa,bb,cc,dd,ee,ff,gg=side.transpose(3,0,1,2)
    rr=med[:,None,None]-.022
    steep=clip01((dd-cc-22.)/48.)
    even=1./(1.+((bb-ee*rr)/16.)**2+((aa-ff*rr)/24.)**2)
    on=steep*even
    outer=(gg<175.).mean(2)
    align=on.mean(2)
    return np.column_stack((boxes,scores,med,leak,low,consist,f,percentiles,peak,flat,clips,align,outer))


def proposals(gray):
    plane=cv2.GaussianBlur(gray,(5,5),.8)
    raw=list(pair_list(plane))+blobs(gray)
    if not len(raw):return np.zeros((0,34))
    boxes=np.asarray(raw,dtype=np.float32)
    blocks=[]
    for i in range(0,len(boxes),400):
        q=quick(plane,boxes[i:i+400])
        if not len(q):continue
        for j in range(0,len(q),96):
            items=q[j:j+96]
            for _ in range(2):items=profile(plane,items,21,True)
            items=items[(items[:,2]>9)&(items[:,3]>3.7)]
            if len(items):blocks.append(assess(plane,items,gray))
    if not blocks:return np.zeros((0,34))
    full=np.vstack(blocks)
    return full[np.argsort(-full[:,5])]


def nms(rows,threshold):
    chosen=[]
    for z in rows:
        if z[5]<threshold:break
        x,y,l,h,a=z[:5]
        test=((x,y),(l,h),a)
        for row in chosen:
            X,Y,L,H,A=row[:5]
            if abs(x-X)+abs(y-Y)>l+L+h+H:continue
            _,pts=cv2.rotatedRectangleIntersection(test,((X,Y),(L,H),A))
            if pts is not None and cv2.contourArea(pts)>.47*min(l*h,L*H):break
        else:chosen.append(z)
    return chosen


def lines(g):
    q=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD,.8,.6,2.,22.5,0.,.65,1024).detect(g)[0]
    if q is None:return (np.empty((0,2)),)*3+(np.empty(0),)*2
    q=q.reshape(-1,2,2)
    q+=.5
    d=q[:,1]-q[:,0]
    le=np.linalg.norm(d,axis=1)
    good=le>8.5
    c=q[good].mean(1);l=le[good];t=d[good]/l[:,None]
    n=np.stack((-t[:,1],t[:,0]),1)
    p=c[:,None,:]+t[:,None,:]*(l[:,None,None]*np.linspace(-.4,.4,10,dtype='f')[None,:,None])
    vals=read(g,p[:,:,None,:]+n[:,None,None,:]*np.array([-3,-1.6,1.6,3],dtype='f')[None,None,:,None])
    a,b,f,h=vals.transpose(2,0,1)
    v=(b*.7+a*.3);u=f*.7+h*.3
    ratio=u/np.maximum(v,1.)
    valid=(v>95)&(u>17)&(u<178)&(v-u>37)&(ratio>.14)&(ratio<.76)&(abs(a-b)<50)&(abs(f-h)<47)
    weighted=np.sum(valid,axis=1)
    r=np.sum(ratio*valid,axis=1)/np.maximum(1,weighted)
    err=np.sum(abs(ratio-r[:,None])*valid,axis=1)/np.maximum(1,weighted)
    keep=(weighted>=4)&(err<.108)&(r>.21)&(r<.71)
    return c[keep],t[keep],n[keep],l[keep],r[keep]

def pair_list(g):
    c,t,n,l,r=lines(g)
    # 按角度寻找法线相向、灰度衰减相近的平行边。
    angle=np.arctan2(t[:,1],t[:,0])
    keys=np.floor((angle+np.pi)*36/np.pi).astype(int)%72
    buckets=[np.flatnonzero(keys==i) for i in range(72)]
    pairs=[]
    for no,idx in enumerate(buckets):
        if not len(idx):continue
        jdx=np.concatenate([buckets[(no+k)%72] for k in (35,36,37)])
        if not len(jdx):continue
        delta=c[jdx][None,:,:]-c[idx][:,None,:]
        gap=(delta*n[idx,None,:]).sum(2)
        along=abs((delta*t[idx,None,:]).sum(2))
        lengths=l[idx,None]+l[jdx]
        limit=np.minimum(.095,1.1/np.maximum(12,l[idx,None]) + 1.1/np.maximum(12,l[jdx]))
        ok=(idx[:,None]<jdx)&(gap>=4)&(gap<np.maximum(20,lengths*2.2))&(along<lengths*.96+gap*.60)
        ok&=(abs(r[idx,None]-r[jdx])<.14)&((n[idx]@n[jdx].T)<-np.cos(limit))
        i,j=np.where(ok)
        if len(i):pairs.append((idx[i],jdx[j]))
    if not pairs:return []
    i,j=np.concatenate(pairs,axis=1)
    tt=t[i]*l[i,None]**2-t[j]*l[j,None]**2
    tt/=np.linalg.norm(tt,axis=1)[:,None]
    nn=np.stack((-tt[:,1],tt[:,0]),1)
    gap=((c[j]-c[i])*nn).sum(1)
    along=((c[j]-c[i])*tt).sum(1)
    lo=np.minimum(-.5*l[i],along-.5*l[j])
    hi=np.maximum(.5*l[i],along+.5*l[j])
    w=hi-lo
    mid=c[i]+.5*((lo+hi)[:,None]*tt+gap[:,None]*nn)
    ratio=(r[i]+r[j])*.5
    a=np.degrees(np.arctan2(tt[:,1],tt[:,0]))
    raw=[]
    # 短边也可能给出完整的框。
    across=(gap>w*.92)&(abs(along)<.42*(l[i]+l[j]))&(np.minimum(l[i],l[j])>.45*np.maximum(l[i],l[j]))
    if across.any():
        raw.append(np.column_stack((mid,gap,w+1.5,a+90))[across])
    keep=(gap<w*1.65)&(w>11)&(w<23*gap)&(gap>4.)
    idx=np.flatnonzero(keep)
    if len(idx)>2500:
        idx=idx[np.argsort(-(l[i[idx]]+l[j[idx]]))[:2500]]
    for start in range(0,len(idx),96):
        q=idx[start:start+96]
        cand=grow(g,mid[q],tt[q],nn[q],w[q],gap[q],ratio[q],a[q])
        if len(cand):raw.append(cand)
    return np.concatenate(raw) if raw else []


def grow(g,c,t,n,w,h,ratio,a):
    # 沿整条带状区搜索，允许短暂被遮挡。遇到长段越界或亮色则终止。
    extent=np.minimum(560.,np.maximum(w*.93+17.,h*3.3+w*.48))
    step=np.maximum(.9,extent/107.)
    pos=np.arange(-108,109,dtype='f')[None,:]*step[:,None]
    xy=c[:,None,:]+pos[:,:,None]*t[:,None,:]
    offs=np.stack((-.5*h-2.45,-.5*h-1.27,-.5*h+1.42,-.5*h+2.38,
                   .5*h+2.45,.5*h+1.27,.5*h-1.42,.5*h-2.38,-.23*h,.23*h,h*0),1)
    samples=read(g,xy[:,:,None,:]+n[:,None,None,:]*offs[:,None,:,None])
    out,ext,ins,deep=[samples[:,:,q:8:4] for q in range(4)]
    bright=.65*ext+.35*out
    dark=.65*ins+.35*deep
    diff=dark-ratio[:,None,None]*bright
    power=clip01((bright-dark-23)/47)*clip01((dark-12)/22)/(1.+(diff/26.)**2)
    power*=clip01((ext-ins-5)/40)
    inside=samples[:,:,8:]
    quality=((inside>18)&(inside<ratio[:,None,None]*255+17)).mean(2)
    over=(inside>ratio[:,None,None]*255+22).mean(2)
    valid=np.all((xy>=.5)&(xy<np.array(g.shape[::-1])-.5),axis=2)
    score=power.sum(2)*.72+.29*quality-.46*over-.39
    score=np.where(valid,score,-2.)
    score=np.where(abs(pos)<w[:,None]*.45,score+.095,score-.045)
    s=np.pad(score.cumsum(1),((0,0),(1,0)))
    end=np.argmax(s-np.minimum.accumulate(s,axis=1),axis=1)
    start=np.argmin(np.where(np.arange(s.shape[1])[None,:]<=end[:,None],s,np.inf),axis=1)
    width=(end-start)*step
    shift=(end+start-217)*.5*step
    center=c+shift[:,None]*t
    take=(width>=h*.97)&(width>11)&(abs(shift)<w*.55+width*.44)&(width>np.minimum(.42*w,24.))
    return np.column_stack((center,width,h,a))[take]


