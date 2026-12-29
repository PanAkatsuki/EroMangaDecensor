"""1.4 的局部修正。只根据亮度、采样位置和已有纹理预测有界亮度残差。"""
from functools import lru_cache
from pathlib import Path
import numpy as np
import cv2
from split_tone import fade, sample

def blur(g,n):
    return cv2.blur(g,(n,n))

def spread(g,n):
    return np.sqrt(np.maximum(0.,blur(g*g,n)-blur(g,n)**2))

def view(g,y,x,n):
    return np.lib.stride_tricks.sliding_window_view(g,(n,n))[y-n//2,x-n//2].reshape(len(y),-1)

def prepare(raw,t,m,d,release=None):
    import recovery
    base,protected,exposure=recovery.maps(raw,t,m,d,release)
    b=(base-190.)/80.
    low=(raw.astype('f')-126.)/115.
    mask=m.astype('f')
    clip=np.clip((exposure-base)/50.,0.,3.)
    # 区分缓慢变化、成片网点和单根笔画。曲率判断局部是否沿某个方向连续。
    edge=spread(b,3)
    smooth=blur(b,5)
    change=b-smooth
    hot=blur((abs(change)>.19).astype('f'),7)
    planes=[b,low,mask*2.-1,clip]
    extra=[np.clip(d/2.7,-2.,2.),np.clip(2.*d,-1.,1.),np.full_like(b,(t-.21)*5),
           np.full_like(b,.12/t-.7),np.clip((raw-255.*t)/22.,-2.,2.),protected,hot,
           edge,smooth,spread(b,7),blur(b,11),blur(hot,11),blur(edge,5),
           np.clip((base-243.)/15.,-2.,1.),np.clip((base-18.)/20.,-1.,2.)]
    for size in (3,7):
        k=np.ones((size,size),'uint8')
        extra.extend([cv2.dilate(b,k)-b,b-cv2.erode(b,k)])
    # 在相同的边距上测量量化噪声，不从另一侧掺入亮底。
    h=cv2.Laplacian(low,cv2.CV_32F)
    reliable=fade(d.astype('f'),1.5,3.5).astype('f')
    err=blur(np.minimum(abs(h),.17)*reliable,9)/np.maximum(.01,blur(reliable,9))
    extra.extend([np.minimum(2.,err*18.),np.minimum(2.,abs(h)*14.)])
    return base,protected,planes,np.stack(extra,axis=-1).astype('f')

def predictors(planes,extra,y,x):
    b,low,mask,clip=planes
    patch=view(b,y,x,7)
    # 四个相对方向，比较沿笔画两侧的延续与折返。
    path=patch[:,[23,17,16,18,25,31,32,30]].reshape(-1,2,4)
    a,c=path[:,0],path[:,1]
    delta=(a+c)*.5-b[y,x,None]
    score=abs(a-c)+abs(delta)*.65
    best=score.argmin(1)
    ii=np.arange(len(x))
    stats=np.column_stack((delta,abs(a-c),score[ii,best],delta[ii,best],np.median(patch,1)-b[y,x]))
    return np.concatenate([patch,view(low,y,x,5),view(mask,y,x,5),view(clip,y,x,3),extra[y,x],stats],axis=1)

@lru_cache(maxsize=1)
def load():
    with np.load(Path(__file__).with_name('texture.npz'),allow_pickle=False) as data:
        return tuple((data['w'+str(i)],data['b'+str(i)]) for i in range(4))

def infer(X):
    for i,(w,b) in enumerate(load()):
        X=X@w+b
        if i<3:X=np.maximum(X,.08*X)
    return X.ravel()*36.


def offsets(g,d):
    # 仅从未覆盖、未被边缘振铃污染的区域学习整数位移。相同相位需在多处重复。
    y,x=np.nonzero((d< -4.2)&(d> -20.)&(spread(g,5)>10))
    safe=(y>=9)&(x>=9)&(x<g.shape[1]-9)&(y<g.shape[0]-9)
    x,y=x[safe],y[safe]
    if len(y)<100:return []
    idx=np.linspace(0,len(x)-1,min(2100,len(x)),dtype=int)
    y,x=y[idx],x[idx]
    hp=(g-blur(g,5)).clip(-68.,68.)
    first=hp[y,x]
    matches=[]
    for j in range(0,10):
        for i in range(-9,10):
            if (j==0 and i<=0) or not 4<=i*i+j*j<=92:continue
            z=d[y+j,x+i]<-3.8
            if z.sum()<max(75,len(x)*.43):continue
            b=hp[y+j,x+i]
            dot=np.sum(first*b*z)
            norm=np.sum((first**2+b*b)*z)
            corr=2.*dot/(norm+.01)
            if corr>.52:matches.append((float(corr),int(j),int(i)))
    # 单条长线沿着自身也会有高相关性，必须能找到两个不共线的重复向量。
    keep=[]
    for corr,j,i in sorted(matches,reverse=True):
        if not any((j-jj)**2+(i-ii)**2<4 or (j+jj)**2+(i+ii)**2<4 for q,jj,ii in keep):
            keep.append((corr,j,i))
        if len(keep)>=5:break
    if not keep or not any(abs(keep[0][1]*i-keep[0][2]*j)>=4 for q,j,i in keep[1:]):return []
    return keep

def phase(known,raw,dist,protect,t,report):
    matches=offsets(raw.astype('f'),dist)
    if not matches:return known
    g=known.astype('f')
    hp=g-blur(g,5)
    var=blur(hp**2,5)
    total=np.zeros_like(g)
    weight=np.zeros_like(g)
    directions=np.zeros_like(g)
    base=blur(g,5)
    for q,j,i in matches:
        both=np.zeros_like(g)
        for sign in (-1,1):
            shift=(sign*j,sign*i)
            def move(a):return np.roll(a,shift,axis=(0,1))
            p=move(hp)
            h=move(g)
            depth=move(dist)
            corr=2.*blur(hp*p,5)/(var+move(var)+12.)
            # 处于网点相位相同的位置，同时检查局部纸色、墨量和邻近像素。
            conf=fade(corr,.46,.89)*fade(q,.52,.82)
            conf*=fade(abs(base-move(base)),34.,8.)*fade(abs(g-h),46.+2.4/t,9.+.9/t)
            conf*=fade(abs(depth),.65,3.)*(~move(protect))
            conf*=np.where(depth<0,1.5,.9)
            total+=conf*(h-g)
            weight+=conf
            both+=conf
        directions+=(both>.22)
    scale=fade(weight,.54,2.7)*fade(np.sqrt(var),6.,18.)*fade(dist,-.85,.65)
    scale*=np.where(directions>=2,1.,.29)*np.where(dist<2.,.84,.54)
    scale[protect]=0.
    adjust=total*scale/np.maximum(weight,.01)
    report['phase_support']=len(matches)
    report['phase_pixels']=int(np.sum(abs(adjust)>.5))
    return known+adjust

def detail(raw,previous,profile,protected,report,neural,lines=True,screen=True,release=None,*,observe=None):
    t,m,d,count,strength,p=profile
    base,_,planes,extra=prepare(raw,t,m,d,release)
    inside=(d> -2.55)&~protected
    inside[:3]=False
    inside[-3:]=False
    inside[:,:3]=False
    inside[:,-3:]=False
    y,x=np.nonzero(inside)
    if not len(x):return previous
    g=base
    # 低透光率时量化和振铃会被放大。无噪的内部则需保持反算出的真实对比度。
    sd=spread(g,3)
    dense=blur(fade(sd,13.,37.).astype('f'),7)
    center=fade(d,1.1,3.6)
    edge=1.-center
    confidence=float(np.clip(strength*2.,.28,1.)*np.clip(count/15.,.4,1.))
    target=previous.copy()
    if neural:
        correction=np.zeros_like(g)
        for start in range(0,len(y),4096):
            a,b=y[start:start+4096],x[start:start+4096]
            desc=predictors(planes,extra,a,b)
            correction[a,b]=infer(desc)
        cap=23.+76.*edge+29.*fade(.22-t,0,.16)
        gain=fade(sd,.45,3.4)*(.94-.34*dense*center)
        pred=g+gain*np.clip(correction,-cap,cap)
        # 线稿上只接受局部有依据的修正。线稿增强关闭时保留初始亮度。
        ink=fade(g,169.,47.)*fade(sd,12.,37.)
        trust=.74*edge+center*(.37+.27*fade(sd,5.,18.))
        trust*=.62+.38*confidence
        # 墨线核心一旦被抬亮难以恢复，限制网络对原本很暗像素的正向修正。
        trust*=1.-.70*center*ink
        trust*=1.-.92*fade(g,83.,7.)*fade(pred-previous,0.,12.)*fade(d,-.1,.9)
        trust*=1.-.66*fade(g,50.,3.)*fade(previous,64.,10.)*fade(pred-previous,0.,8.)
        trust*=1.-.64*fade(t,.21,.43)*center*dense
        if not lines:trust*=1.-ink
        trust*=fade(d,-2.5,-.84)
        target+=trust*(pred.clip(0.,255.)-target)
        report['detail_pixels']=int(np.sum(abs(target-previous)>.5))
        if observe:observe('detail_model',target,inside)
    if lines:
        # 同向笔画中两端均比预测中心暗时，限制噪声模型对墨线造成的亮断点。
        b=base.astype('f')
        mid=target.astype('f')
        center=np.minimum(b,mid)
        support=np.full_like(b,255.)
        for v in ((0,1),(1,0),(1,1),(1,-1)):
            opposite=(-v[0],-v[1])
            a,c=np.roll(center,v,(0,1)),np.roll(center,opposite,(0,1))
            near=np.maximum(a,c)
            support=np.minimum(support,near)
        coherence=fade(support,145.,46.)*fade(b,139.,45.)*fade(target-b,2.,18.)
        coherence*=fade(sd,12.,38.)*(1.-.78*dense)*fade(d,-.03,.75)
        target-=.60*coherence*np.maximum(target-np.maximum(support,b),0.)
    target=np.where(protected,raw,target)
    if screen and (dense[d>0].mean() if np.any(d>0) else 0.)>.086:
        target=phase(target,raw,d,protected,t,report)
    if observe and (lines or screen):observe('detail_lines',target,inside)
    # 反算后的稳定高频细节可能比学习模型的预测更可靠。由内部实际超出透光上限
    # 的比例估计量化和有损压缩的影响，不依赖文件后缀。
    ceiling=round(255.*t)
    sample=raw[(d>2.75)&(raw<ceiling+12.)]
    if len(sample)>=44:
        bright=sample[sample>np.percentile(sample,86)-max(8.,t*29.)]
        reliability=float(fade(float(np.mean(bright>ceiling+.4)),.073,.006))
        reliability*=float(fade(float(np.percentile(sample,92))/ceiling,.74,.96))
        reliability*=float(fade(t,.056,.138))*(.48+.52*confidence)
        weight=reliability*fade(d,1.44,3.4)*fade(sd,3.,22.)*(~protected)
        if report.get('phase_pixels',0)>24:weight*=.32
        target+=weight*(g-target)
        report['signal_pixels']=int(np.sum(weight>.40))
    out=np.where(inside,target.clip(0,255),previous)
    if observe and len(sample)>=44:observe('detail_signal',out)
    return out

