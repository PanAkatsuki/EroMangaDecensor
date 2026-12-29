"""点击才执行的局部区域定位。页面加载不做任何目标搜索。"""
import numpy as np
from PIL import Image, ImageFilter
import clean_flat as cf
from guided import guided_patch, axes


def stripe(gray, point, exterior=None):
    x,y=point
    radius=245
    while True:
        x0,y0=max(0,x-radius),max(0,y-radius)
        g=gray[y0:y+radius+1,x0:x+radius+1]
        seed=Image.fromarray(((g>=18)&(g<96)).astype('uint8')*255)
        core=np.asarray(seed.filter(ImageFilter.BoxBlur(1)))>145
        parts=list(cf.components(core,150,core.size*.80,(x-x0,y-y0),3))
        if not parts:
            return
        def closeness(p):
            i,j=np.where(p[2])
            return np.min((i+p[1]+y0-y)**2+(j+p[0]+x0-x)**2)
        a,b,m=min(parts,key=closeness)
        h,w=m.shape
        if min(w,h)<8 or max(w,h)<24 or m.mean()<.18:
            return
        cut=((a==0 and x0>0) or (b==0 and y0>0) or
             (a+w==g.shape[1] and x0+a+w<gray.shape[1]) or
             (b+h==g.shape[0] and y0+b+h<gray.shape[0]))
        if not cut or radius>=980:
            break
        radius*=2
    a,b=a+x0,b+y0
    sx,sy=max(0,a-14),max(0,b-14)
    roi=np.s_[sy:b+h+14,sx:a+w+14]
    raw=gray[roi].astype(float)
    if exterior is not None:
        # 只替换已证实受亮边影响的外侧参考。定位与拟合所用的暗部不变。
        if exterior.shape != raw.shape:
            return
        raw += exterior
    selection=np.zeros(raw.shape,bool)
    selection[b-sy:b-sy+h,a-sx:a-sx+w]=m
    if h>w:
        raw,selection=raw.T,selection.T
    flip=selection[0].sum()>selection[-1].sum()
    if flip:
        raw,selection=raw[::-1],selection[::-1]
    sides=cf.fit_edge(raw,selection,1),cf.fit_edge(raw,selection,-1)
    item=cf.solve(raw,selection,True,sides)
    kind='strip'
    if item is None:
        item=cf.solve_partial(raw,selection,True,sides)
        kind='partial'
    if not item:
        return
    lum,mask,dist,ratios=item
    slope=(sides[0] or sides[1])[0]
    delta=np.rint(np.clip(lum,0,255))-raw
    if np.max(dist[mask],initial=0.)<8:
        mask &= dist>=-.85
        delta=np.maximum(delta,-3)
    if flip:
        slope=-slope
        delta,mask,dist=delta[::-1],mask[::-1],dist[::-1]
    if h>w:
        delta,mask,dist=delta.T,mask.T,dist.T
    axis=(slope,1.) if h>w else (1.,slope)
    p=cf.Patch(point,roi,mask.copy(),dist.astype('float32'),delta.astype('int16'),
               (a,b,w,h,*ratios),kind,axis)
    if p.hit(x,y,2):
        return p


def corners(patch):
    # 顶点采用图像边界坐标，像素中心为 (x+0.5, y+0.5)。
    d=patch.dist
    core=patch.mask&(d>=-.65)
    if not core.any():
        core=patch.mask
    y,x=np.where(core)
    pts=np.column_stack((x+patch.roi[1].start+.5,y+patch.roi[0].start+.5))
    u=patch.axis
    if u is None:
        info=axes(core)
        u=info[2] if info else (1.,0.)
    u=np.array(u,dtype=float)/np.linalg.norm(u)
    v=np.array([-u[1],u[0]])
    s,t=pts@u,pts@v
    l,r=s.min()-.5,s.max()+.5
    a,b=t.min()-.5,t.max()+.5
    return tuple(tuple(float(z) for z in u*i+v*j) for i,j in ((l,a),(r,a),(r,b),(l,b)))


def locate(image,gray,point):
    x,y=point
    if not (0<=x<image.width and 0<=y<image.height):
        return
    if gray[y,x]>203:
        return
    p=stripe(gray,point)
    if p is None:
        p=guided_patch(image,point)
    if p is not None and p.mask.any():
        return p,corners(p)
