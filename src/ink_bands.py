"""半透明条补检。局部灰度平台和边界阶跃独立验证，跳过近纯黑不透明块。"""
import cv2
import numpy as np
from barscan import axes, read, clip01, nms


def components(gray):
    h,w=gray.shape
    scale=max(.7,min(2.4,h/1500.,w/1030.))
    plane=cv2.GaussianBlur(gray,(3,3),.58)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    small=np.ones((3,3),np.uint8)
    output={}
    # 从黑墨到半透明灰层分别分割。高亮方向的形态学闭运算跨过网点。
    layers=[(plane,0,26),(plane,0,58),(plane,0,109),(plane,4,41),
            (plane,6,79),(plane,9,121),(plane,19,181),
            (gray,3,33),(gray,6,57),(gray,13,90)]
    for img,floor,ceil in layers:
        ink=cv2.inRange(img,floor,ceil)
        ink=cv2.morphologyEx(ink,cv2.MORPH_OPEN,kernel if not floor else small)
        ink=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,kernel if img is gray else small)
        contours,_=cv2.findContours(ink,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        for ct in contours:
            area=cv2.contourArea(ct)
            if area<50*scale*scale or area>.32*h*w:continue
            (x,y),(length,thick),a=cv2.minAreaRect(ct)
            if thick>length:thick,length,a=length,thick,a+90
            if thick<3.35*scale or length<11*scale or not 1.08<length/thick<19:continue
            fill=area/(length*thick)
            if fill<.63:continue
            z=(x+.5,y+.5,length+1.7,thick+1.7,(a+90)%180-90,fill)
            key=tuple(round(c) for c in z[:5])
            if key not in output or output[key][5]<fill:output[key]=z
    # 用较大结构元素切断粘在条带上的发丝和排线，按腐蚀半径补回尺寸。
    radius=int(np.clip(round(3.4*scale),3,6))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
    for threshold in (39,69,106,154):
        core=cv2.erode(cv2.inRange(plane,0,threshold),kernel)
        for ct in cv2.findContours(core,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
            area=cv2.contourArea(ct)
            if area<14*scale*scale or area>.24*h*w:continue
            (x,y),(length,thick),a=cv2.minAreaRect(ct)
            if thick>length:thick,length,a=length,thick,a+90
            if thick<.9 or length<9*scale or length>19*(thick+2*radius):continue
            fill=area/(length*thick)
            if fill<.55:continue
            z=(x+.5,y+.5,length+2*radius+1.4,thick+2*radius+1.4,(a+90)%180-90,min(.995,.27+.72*fill))
            key=tuple(round(c) for c in z[:5])
            if key not in output or output[key][5]<z[5]:output[key]=z
    return np.asarray(list(output.values()),dtype='f').reshape(-1,6)


def measure(g,boxes):
    ax,span,depth=axes(boxes)
    x,y,L,H,A,fill=boxes.T
    ctr=boxes[:,:2]
    # 使用最内侧的稳健分位数确定每个框的暗部色阶。
    a,b=np.meshgrid(np.linspace(-.44,.44,21,dtype='f'),np.linspace(-.36,.36,9,dtype='f'))
    pts=ctr[:,None,:]+ax[:,0,None,:]*L[:,None,None]*a.reshape(1,-1,1)+ax[:,1,None,:]*H[:,None,None]*b.reshape(1,-1,1)
    patch=read(g,pts)
    low,p10,med,hi,peak=np.percentile(patch,[3,12,50,92,98],axis=1)
    # 在每条边的多个位置验证跳变和两边亮度比。避免只凭相同颜色选中大块阴影。
    base=ctr[:,None,:]+ax*depth[:,:,None]*.5
    t=np.linspace(-.43,.43,27,dtype='f')
    probe=base[:,:,None,:]+np.roll(ax,-1,axis=1)[:,:,None,:]*span[:,:,None,None]*t[None,None,:,None]
    offsets=np.array([-3.1,-1.75,-.75,.75,1.8,3.2],dtype='f')
    values=read(g,probe[:,:,:,None,:]+ax[:,:,None,None,:]*offsets[None,None,None,:,None])
    inner,edge,near,far,ext,outer=values.transpose(3,0,1,2)
    floor=hi[:,None,None]
    jump=np.maximum(26.,(240.-floor)*.26)
    support=(ext-edge>jump)&(outer-inner>jump*.74)&(ext>102)&(edge<floor+30.)
    sharp=support&(far-near>jump*.65)
    density=.68*support.mean(2)+.32*sharp.mean(2)
    e1,s1,e2,s2=density.T
    long=np.minimum(s1,s2)
    short=np.minimum(e1,e2)
    pair=(s1+s2)*.5
    corner=np.maximum(e1,e2)
    # 近纯黑或完全没有灰度变化的内区跳过，不提供候选。
    black=(hi<=9.)|(med<=6.)|((low==hi)&(peak==med))
    bright=(hi>120)
    ratio=L/H
    quiet=clip01((fill-.62)/.31)
    confidence=.29*long+.25*pair+.12*short+.10*corner+.19*quiet+.05*clip01((L-12.)/35.)
    confidence-=.22*clip01((peak-hi-13.)/40.)+.14*clip01((ratio-9)/6)
    confidence-=.13*clip01((1.75-ratio)/.60)+.10*clip01((9.-H)/4.)
    confidence-=.13*clip01((hi-med-18.)/40.)
    # 压缩边缘可能出现亮色噪声。候选来自原图局部，阈值随色阶和纹理变化。
    stable=(hi<=179.)&(peak<hi+45.)&(med>.47*hi)&(low<hi-.25)&(hi-med<np.maximum(14.,hi*.46))
    valid=stable&(long>.29)&(pair>.44)&(H>=4.7)&(L>=13.)&(ratio<14.)
    take=valid&(~black)&(confidence>.41)
    # 记录边界特征供相邻条带相互佐证。
    return np.column_stack((boxes[:,:5],confidence,med,hi,black,fill,long,short,corner,pair,peak,low,p10))[take]


def refine(gray,boxes):
    """在初始四边的法线方向重新测量边缘。仅接受有足够共同阶跃的偏移。"""
    ax,span,depth=axes(boxes)
    center=boxes[:,None,:2]+ax*depth[:,:,None]*.5
    t=np.linspace(-.4,.4,15,dtype='f')
    p=center[:,:,None,:]+np.roll(ax,-1,axis=1)[:,:,None,:]*span[:,:,None,None]*t[None,None,:,None]
    offsets=np.arange(-6,7,dtype='f')
    vals=read(gray,p[:,:,:,None,:]+ax[:,:,None,None,:]*offsets[None,None,None,:,None])
    inner=vals[...,:-4]*.35+vals[...,1:-3]*.65
    outer=vals[...,4:]*.35+vals[...,3:-1]*.65
    weights=clip01((outer-inner-40.)/100.)*clip01((outer-82.)/82.)*clip01((184.-inner)/37.)
    weights*=clip01((vals[...,3:-1]-vals[...,1:-3]-25.)/85.)
    vote=weights.mean(2)
    lut=offsets[2:-2]
    best=np.argmax(vote-.037*abs(lut),axis=2)
    step=np.where(vote.max(2)>.29,lut[best],0.)
    step=np.clip(step,-depth*.24,depth*.24)
    adj=boxes.copy()
    adj[:,:2]+=.5*(step[:,:,None]*ax).sum(1)
    adj[:,2:4]+=step[:,:2]+step[:,2:]
    return adj


def obtain(gray):
    raw=components(gray)
    if not len(raw):return np.empty((0,17))
    groups=[]
    for i in range(0,len(raw),128):
        cur=raw[i:i+128]
        groups.append(measure(gray,cur))
        viable=cur[(cur[:,2]>19)&(cur[:,3]>6.4)&(cur[:,5]>.68)]
        if not len(viable):continue
        adj=refine(gray,viable)
        moved=(np.abs(adj[:,:4]-viable[:,:4]).max(1)>.45)&(adj[:,2]>1.1*adj[:,3])
        if moved.any():groups.append(measure(gray,adj[moved]))
    v=np.concatenate(groups)
    return np.asarray(nms(v[np.argsort(-v[:,5])],.40)).reshape(-1,17)


def decide(rows,colorful=False):
    if not len(rows):return []
    x,y,w,h,a,q,med,hi,black,fill,long,short,corner,pair,peak,low,p10=rows.T
    bonus=np.zeros(len(rows))
    for begin in range(0,len(rows),128):
        u=slice(begin,begin+128)
        t=np.deg2rad(a[u,None])
        dx=x-x[u,None]
        dy=y-y[u,None]
        across=np.abs(dy*np.cos(t)-dx*np.sin(t))
        along=np.abs(dx*np.cos(t)+dy*np.sin(t))
        agree=(np.abs((a[u,None]-a+90)%180-90)<5.)&(np.abs(hi-hi[u,None])<np.maximum(8.,.18*hi))
        agree&=(np.abs(np.log(h/h[u,None]))<.37)&(along<.51*(w+w[u,None]))&(across>h*.85)&(across<h*5.6)
        bonus[u]=np.max(agree*clip01((q-.39)/.29),axis=1)
    # 轮廓两端的阶跃也较强时，中心穿过墨线仍可保留。
    end_bonus=.10*clip01((short-.48)/.26)*clip01((fill-.75)/.11)*clip01((h-7)/6.)
    # 有效像素不足或角落弱的极细框，不能只依赖局部直线。
    thin=.085*clip01((9.-h)/3.)*(1.-bonus)
    strong=(q+end_bonus-thin+.135*bonus>.647+.07*colorful+.10*clip01((hi-102)/36))
    # 矩形端点可能压在墨线上，允许长边特别稳定的并排条只露出一对长边。
    reliable=(short>.11)|(corner>.32)|(bonus>.35)|((long>.85)&(fill>.87)&(hi<110)&(w/h>2.1))
    # 网点碎片及字框内部往往高度散乱。
    flat_dark=(hi<70)&(med>.50*hi)&(fill>.73)&(long>.46)&(pair>.60)
    clear=flat_dark&((corner>.60)|(bonus>.50))&(h>7)&(w>18)&(q>.591)
    cross=(short>.52)&(corner>.61)&(long>.47)&(pair>.59)&(fill>.68)&(h>7.3)&(w>21.)&(q>.54)&(hi<115)&(hi-med<.33*hi)
    mask=((strong&reliable)|clear|cross)&(black==0)&(hi>=8.)&(med>=6.)
    return list(rows[mask])


def opaque(gray,region):
    # 内缩 15%，在内部采样，不让外侧白底、描边和抗锯齿冒充透底信息。
    u,v=region.axes()
    a=np.linspace(-.35,.35,23,dtype=np.float32)
    b=np.linspace(-.35,.35,11,dtype=np.float32)
    xy=region.center()+u*region.w*a[None,:,None]+v*region.h*b[:,None,None]
    ix,iy=xy.astype(int).reshape(-1,2).T
    h,w=gray.shape
    ok=(ix>=0)&(ix<w)&(iy>=0)&(iy<h)
    if not ok.any():return True
    data=gray[iy[ok],ix[ok]]
    med,bright=np.percentile(data,[50,90])
    return bright<=9 or (med<=6 and bright<=19) or (data<=5).mean()>.76

def likely_stroke(region):
    # 灰色铅笔线和分格线通常只有几像素宽，长宽比异常。
    width=min(region.w,region.h)
    aspect=max(region.w,region.h)/max(1.,width)
    return (width<7.5 and aspect>16.) or (width<10 and aspect>28.)

