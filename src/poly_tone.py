"""扩展选区用原矩形估算的透光率；内凹裁剪不动留下的笔画。"""
import numpy as np
import polyshape as poly
from split_tone import sample,fade


def extended(r):
    # 独立外框是写回上限，向外拖动不能触发额外反算。旧多边形仍沿用原逻辑。
    if getattr(r,'independent',False) or not getattr(r,'vertices',()):return False
    uv=(np.asarray(r.vertices)-r.center())@np.asarray(r.axes()).T
    return bool((abs(uv)>np.asarray([r.w,r.h])*.5+r.margin+1.e-6).any())


def nearest(q,x,y):
    # 到真实线段的最短距离，不能把凹角的边当作无限长直线。
    best=np.full(len(x),np.inf)
    index=np.zeros(len(x),int)
    normals=[]
    winding=1 if sum(a*d-b*c for (a,b),(c,d) in poly.edges(q))>0 else -1
    for i,((a,b),(c,d)) in enumerate(poly.edges(q)):
        dx,dy=c-a,d-b
        length=np.hypot(dx,dy)
        nx,ny=-dy/length,dx/length
        normals.append((nx*winding,ny*winding))
        along=np.clip(((x-a)*dx+(y-b)*dy)/(length*length),0,1)
        d2=(x-a-along*dx)**2+(y-b-along*dy)**2
        closer=d2<best
        best[closer]=d2[closer]
        index[closer]=i
    return np.sqrt(best),*np.asarray(normals)[index].T


def boundary(gray,x,y,d,nx,ny,transmission,base):
    # 只接受边两侧稳定且和原估计相符的样本；遇到高光或贯穿笔画时保留它们。
    def read(offset,k):
        return sample(gray,x+nx*(offset-d)-k*ny,y+ny*(offset-d)+k*nx)
    def median(at):
        a=np.stack([read(t,k) for t in at for k in (-1.,0.,1.)])
        m=np.median(a,axis=0)
        return m,np.median(abs(a-m),axis=0)
    paper,mo=median((-3.5,-2.5))
    dark,mi=median((4.,5.))
    g=gray[y,x].astype(float)
    trust=fade(paper,95,146)*fade(mo,21,5)*fade(mi,14,4)
    trust*=fade(abs(dark-paper*transmission),29,12)*fade(d,5.5,3.)
    trust*=fade(g-dark,-23,-6)*fade(g,8.,22.)*fade(g-paper,28.,10.)
    ink=np.minimum(paper-read(-3.,0.),(dark-read(4.,0.))/max(.1,transmission))
    trust*=1.-fade(ink,13.,48.)
    target=paper+np.clip((d+3.)/7.5,0.,1.)*np.clip(dark/transmission-paper,-32.,32.)
    return base+trust*(target-base)


def extend(src,gray,result,weights,r,alpha,strength,base_alpha):
    if not extended(r) or not max(alpha,base_alpha):return 0
    q=r.vertices
    u,v=r.axes()
    count=0
    for sl in poly.tiles(q,gray.shape[::-1]):
        j,i=np.nonzero(poly.raster(q,sl))
        y,x=j+sl[0].start,i+sl[1].start
        a,b=x+.5-r.x,y+.5-r.y
        prev=np.minimum(r.w*.5-abs(a*u[0]+b*u[1]),r.h*.5-abs(a*v[0]+b*v[1]))
        ids=np.flatnonzero(prev<3.85)
        if not len(ids):continue
        y,x,prev=y[ids],x[ids],prev[ids]
        d,nx,ny=nearest(q,x+.5,y+.5)
        keep=d-r.margin>prev+.05
        # 原边上尚未移开的部分继续使用原有估计。重叠选区按覆盖程度取一次。
        keep &= weights[y,x]<1.
        if not keep.any():continue
        x,y,d,nx,ny=x[keep],y[keep],d[keep],nx[keep],ny[keep]
        g=gray[y,x].astype(float)
        fixed=np.minimum(255.,g/max(.05,1.-base_alpha))
        if strength:
            trans=max(.05,1.-alpha)
            clean=np.where((g>255.*trans+26.)|(g<=7.),g,np.minimum(g/trans,255.))
            band=d<5.5
            if band.any() and min(gray.shape)>1:
                clean[band]=boundary(gray,x[band],y[band],d[band],nx[band],ny[band],trans,clean[band])
            fixed+=(clean-fixed)*(strength/100.)
        result[y,x]=np.clip(src[y,x]+(np.rint(fixed)-g)[:,None],0,255).astype(np.uint8)
        weights[y,x]=1.
        count+=len(g)
    return count
