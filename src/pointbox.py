"""点选局部定位，以原始像素复核矩形的四边。"""
import math
import numpy as np
from locate import locate
from refit import evidence,refine,nearby,allow_rim


def candidate(im,gray,point,region):
    found=locate(im,gray,point)
    if not found:return None
    p,q=found
    a,b,_,c=np.asarray(q)
    u,v=(b-a)/np.linalg.norm(b-a),(c-a)/np.linalg.norm(c-a)
    d=p.edge_dist if p.edge_dist is not None else p.dist
    pixels=gray[p.roi]
    # 对透明度较低的灰条使用局部平台值，不以固定灰度截断整个区域。
    level=float(np.median(pixels[p.mask]))
    dark=p.mask & (pixels<np.clip(level+24.,105.,185.))
    y,x=np.where(dark)
    if len(x)<12 or min(d.shape)<3:return None
    coords=np.column_stack((x+p.roi[1].start+.5,y+p.roi[0].start+.5))
    ny,nx=np.gradient(d.astype(float))
    z=d[y,x]
    def limits(axis,lo,hi):
        proj=coords@axis
        normal=nx[y,x]*axis[0]+ny[y,x]*axis[1]
        i,j=normal>.86,normal<-.86
        if i.sum()>=5:lo=np.median(proj[i]-z[i])
        if j.sum()>=5:hi=np.median(proj[j]+z[j])
        return float(lo),float(hi)
    s,t=limits(u,a@u,b@u)
    l,h=limits(v,a@v,c@v)
    if min(t-s,h-l)<3 or max(t-s,h-l)>math.hypot(*im.size)+1:return None
    mid=.5*((s+t)*u+(l+h)*v)
    mid=np.clip(mid,(0.,0.),im.size)
    r=region(float(mid[0]),float(mid[1]),t-s,h-l,math.degrees(math.atan2(u[1],u[0])),origin='snapped')
    if not r.inside(np.asarray(point),2.) or not evidence(gray,r):return
    return refine(gray,r)


def at_click(im,point,region):
    gray=np.asarray(im.convert('L'))
    x,y=point
    if not (0<=x<im.width and 0<=y<im.height) or min(im.size)<4:return
    if gray[y,x]>203:return
    first=candidate(im,gray,point,region)
    target=np.asarray(point)+.5
    if first and first.inside(target):return allow_rim(first)
    tried=[point]
    for seed in nearby(gray,point):
        if any(math.dist(seed,other)<3. for other in tried):continue
        tried.append(seed)
        r=candidate(im,gray,seed,region)
        if r and r.inside(target):return allow_rim(r)
        if len(tried)>=4:break
    return None
