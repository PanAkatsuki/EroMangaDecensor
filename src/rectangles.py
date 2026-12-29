"""从可见轮廓拟合旋转矩形。所有坐标在候选的局部原图中。"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Rect:
    u: np.ndarray
    v: np.ndarray
    bounds: tuple
    support: tuple
    fill: float

    def distance(self, shape, origin=(0,0)):
        a,b,c,d=self.bounds
        y,x=np.ogrid[:shape[0],:shape[1]]
        x,y=x-origin[0],y-origin[1]
        s=self.u[0]*x+self.u[1]*y
        t=self.v[0]*x+self.v[1]*y
        return np.minimum(np.minimum(s-a,b-s),np.minimum(t-c,d-t))

    def clear(self):
        left,right,top,bottom=self.support
        return (min(left,right,top,bottom)>.56 and min(top,bottom)>.77
                and self.fill>.87)


def fit(g,mask):
    # 比较 0 至 90 度的投影面积。略过少量外伸墨线，减小粘连对方向的影响。
    from clean_flat import sample
    edge=mask.copy()
    edge[1:-1,1:-1] &= ~(mask[:-2,1:-1]&mask[2:,1:-1]&mask[1:-1,:-2]&mask[1:-1,2:])
    y,x=np.nonzero(edge)
    if len(x)<12:
        return
    step=max(1,len(x)//650)
    x,y=x[::step],y[::step]
    n=len(x)
    k=int(n*.014)
    def search(degrees):
        theta=np.deg2rad(degrees)[:,None]
        co,si=np.cos(theta),np.sin(theta)
        def ends(data):
            if not k:
                return data.min(1)-.5,data.max(1)+.5
            v=np.partition(data,(k,n-k-1),axis=1)
            return v[:,k]-.5,v[:,n-k-1]+.5
        lo,hi=ends(co*x+si*y)
        low,high=ends(co*y-si*x)
        index=np.argmin((hi-lo)*(high-low))
        return (degrees[index],lo[index],hi[index],low[index],high[index])
    theta=search(np.arange(0,90,3.))[0]
    angle,a,b,c,d=search(theta+np.arange(-15,16)*.2)
    co,si=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    u,v=np.array([co,si]),np.array([-si,co])
    if d-c>b-a:
        u,v,a,b,c,d=v,u,c,d,a,b
    fill=float(mask.sum()/max(1.,(b-a)*(d-c)))
    if d-c<3.7 or b-a<10 or not .48<fill<1.15:
        return
    # 四条边分别计票。被挡住的位置没有跨边亮度差，不会强迫它们进入选区。
    def vote(normal,pos,tangent,l,r):
        z=np.linspace(l+1,r-1,min(160,max(4,round(r-l)-2)))
        x,y=normal[:,None]*pos+tangent[:,None]*z
        dx,dy=normal*1.65
        inside=sample(g,y-dy,x-dx)
        outside=sample(g,y+dy,x+dx)
        valid=(x+dx>=0)&(y+dy>=0)&(x+dx<g.shape[1])&(y+dy<g.shape[0])
        return float((valid & (outside>inside+np.maximum(28.,outside*.20))).mean())
    support=(vote(-u,-a,v,c,d),vote(u,b,v,c,d),vote(-v,-c,u,a,b),vote(v,d,u,a,b))
    left,right,top,bottom=support
    if min(top,bottom)<.38 or max(top,bottom)<.66 or max(left,right)<.39:
        return
    if sum(support)<2.28:
        return
    return Rect(u,v,(a,b,c,d),support,fill)

def around(g,point):
    """点击中断处时直接找穿过点击位置两侧的平行边，不要求内部灰度连通。"""
    from clean_flat import sample
    from PIL import Image, ImageFilter
    if min(g.shape)<14:
        return
    small=np.asarray(Image.fromarray(g).filter(ImageFilter.GaussianBlur(.72)),np.float32)
    dy,dx=np.gradient(small)
    mag=np.hypot(dy,dx)
    y,x=np.where(mag>6.)
    ok=(x>=4)&(x<g.shape[1]-4)&(y>=4)&(y<g.shape[0]-4)
    y,x=y[ok],x[ok]
    r=mag[y,x]
    nx,ny=dx[y,x]/r,dy[y,x]/r
    before,after=(sample(mag,y+t*ny,x+t*nx) for t in (-1,1))
    peak=(r>before)&(r>=after)
    offset=np.clip((after-before)/np.maximum(.1,2*(2*r-before-after)),-.5,.5)
    x,y=x+offset*nx,y+offset*ny
    dark,light=(sample(small,y+t*ny,x+t*nx) for t in (-2.1,2.1))
    ratio=dark/np.maximum(1.,light)
    good=peak&(dark>=7)&(ratio>.18)&(ratio<.84)&(light-dark>16)&(r>.274*(light-dark))
    if good.sum()<30:
        return
    normals=np.array([nx[good],ny[good]])
    pts=np.array([x[good]-point[0],y[good]-point[1]])
    ratio=ratio[good]
    limit=int(np.hypot(*g.shape))+3
    def peaks(axis):
        # 法向必须朝外，投影正负两侧各取一条边。
        s=axis@pts
        keep=((axis@normals)*np.sign(s)>.965)&(abs(s)>1.4)
        idx=np.rint(s[keep]).astype(int)+limit
        bins=np.bincount(idx,minlength=2*limit)
        weight=bins+.58*(np.roll(bins,-1)+np.roll(bins,1))
        a=np.argmax(weight[:limit])
        b=np.argmax(weight[limit:])+limit
        return min(weight[a],weight[b]),a-limit,b-limit
    def try_angle(deg):
        theta=np.deg2rad(deg)
        u=np.array([np.cos(theta),np.sin(theta)])
        v=np.array([-u[1],u[0]])
        p,a,b=peaks(u)
        q,c,d=peaks(v)
        if min(p,q)<3.9 or min(b-a,d-c)<6:
            return
        if d-c>b-a:
            u,v,a,b,c,d=v,u,c,d,a,b
        if (b-a)>16*(d-c):
            return
        s,t=u@pts,v@pts
        sides=[(s,t,u,a,-1,c,d),(s,t,u,b,1,c,d),
               (t,s,v,c,-1,a,b),(t,s,v,d,1,a,b)]
        bounds,coverage,levels=[],[],[]
        for x,y,axis,k,sign,lo,hi in sides:
            hit=(abs(x-k)<1.4)&(y>=lo-1)&(y<=hi+1)&((axis@normals)*sign>.946)
            if hit.sum()<5:
                return
            pos=x[hit]
            center=np.median(pos)
            support=np.sum(np.maximum(0.,1-abs(pos-center)*.65))/(hi-lo)
            if support<.055:
                return
            bounds.append(center)
            coverage.append(min(1.,support))
            levels.append(np.median(ratio[hit]))
        if min(coverage[:2])<.29 or sum(coverage)<1.33 or np.ptp(levels)>.18:
            return
        score=sum(coverage)+min(coverage)-2*np.ptp(levels)
        return score,deg,Rect(u,v,tuple(bounds),tuple(coverage),1.),float(np.median(levels))
    trials=[r for a in range(0,90,2) if (r:=try_angle(a))]
    if not trials:
        # 两个短边都被遮挡时，要求两条长边的起止点分别一致，并且中间确有中断。
        def broken(deg):
            a=np.deg2rad(deg)
            u=np.array([np.cos(a),np.sin(a)])
            v=np.array([-u[1],u[0]])
            h,c,d=peaks(v)
            width=d-c
            if width<7 or h<max(10,.48*width):
                return
            s,t=u@pts,v@pts
            lo,hi,offsets,values,weights=[],[],[],[],[]
            for k,sign in ((c,-1),(d,1)):
                match=(abs(t-k)<1.25)&((v@normals)*sign>.955)
                along=s[match]
                r=ratio[match]
                if len(along)<10:
                    return
                ok=abs(r-np.median(r))<.125
                along=np.sort(along[ok])
                if len(along)<10 or not (along[0]<-3 and along[-1]>3):
                    return
                if not (np.diff(along)>4).any() or np.max(np.diff(along))>width*2.2:
                    return
                lo.append(along[0])
                hi.append(along[-1])
                offsets.append(np.median(t[match][ok]))
                values.append(np.median(r[ok]))
                weights.append(len(along)*(1-min(.75,np.std(t[match][ok]))))
            length=np.mean(hi)-np.mean(lo)
            if not 1.6*width<length<12*width or min(weights)<.20*length:
                return
            if np.ptp(values)>.09 or max(np.ptp(lo),np.ptp(hi))>.48*width:
                return
            bounds=(np.mean(lo)-1,np.mean(hi)+1,*offsets)
            return min(weights),deg,Rect(u,v,bounds,(0,0,1,1),1.),float(np.mean(values))
        try_angle=broken
        trials=[r for a in range(0,180,1) if (r:=broken(a))]
        if not trials:
            return
    best=max(trials,key=lambda t:t[0])
    for angle in best[1]+np.arange(-9,10)*.2:
        test=try_angle(angle)
        if test and test[0]>best[0]:
            best=test
    if best[0]<1.37:
        return
    return best[2:]
