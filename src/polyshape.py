"""几何坐标以原图像素为单位，界面、导出和修复共用同一条轮廓。"""
import math
import numpy as np
from PIL import Image

# 5.5 的柔边高斯在覆盖率 0.001 处截断。把它计入可见的选择范围。
MARGIN = 1.66
MAX_RIM = 5.8


def edges(q):
    return zip(q, q[1:]+q[:1])


def project(p,a,b):
    dx,dy=b[0]-a[0],b[1]-a[1]
    t=((p[0]-a[0])*dx+(p[1]-a[1])*dy)/max(1.e-12,dx*dx+dy*dy)
    t=min(1.,max(0.,t))
    return a[0]+t*dx,a[1]+t*dy


def contains(q,x,y):
    return sum((ay>y)!=(by>y) and x<ax+(y-ay)*(bx-ax)/(by-ay)
               for (ax,ay),(bx,by) in edges(q))%2==1


def valid(q):
    if len(q)<3 or abs(sum(a*d-b*c for (a,b),(c,d) in edges(q)))<4:
        return False
    def side(a,b,c):
        det=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        return int(det>1.e-7)-int(det< -1.e-7)
    def disjoint(x1,x2,y1,y2):
        return max(x1,x2)<min(y1,y2) or max(y1,y2)<min(x1,x2)
    pairs=list(edges(q))
    for i,(a,b) in enumerate(pairs):
        if math.dist(a,b)<.38:
            return False
        c=q[i-1]
        if not side(c,a,b) and sum((c[k]-a[k])*(b[k]-a[k]) for k in (0,1))>0:
            return False
        for j in range(i+2,len(q)):
            if i==0 and j==len(q)-1:
                continue
            c,d=pairs[j]
            if any(disjoint(a[k],b[k],c[k],d[k]) for k in (0,1)):
                continue
            if side(a,b,c)*side(a,b,d)<=0 and side(c,d,a)*side(c,d,b)<=0:
                return False
    return True


def bounds(q,size,pad=0):
    x,y=zip(*q)
    l,t=max(0,math.floor(min(x))-pad),max(0,math.floor(min(y))-pad)
    r,b=min(size[0],math.ceil(max(x))+pad),min(size[1],math.ceil(max(y))+pad)
    return np.s_[t:max(t,b),l:max(l,r)]


def raster(q,sl):
    # 像素中心的奇偶填充，支持凹多边形，水平边不重复计数。
    row,col=sl
    y=np.arange(row.start,row.stop)[:,None]+.5
    x=np.arange(col.start,col.stop)+.5
    result=np.zeros((len(y),len(x)),bool)
    for (ax,ay),(bx,by) in edges(q):
        if ay==by:
            continue
        ids=np.flatnonzero((ay>y)!=(by>y))
        if len(ids):
            result[ids]^=x<ax+(y[ids]-ay)*(bx-ax)/(by-ay)
    return result



def tiles(q,size):
    rows,cols=bounds(q,size)
    for t in range(rows.start,rows.stop,128):
        yield slice(t,min(t+128,rows.stop)),cols


def usable(q,size):
    return valid(q) and any(raster(q,sl).any() for sl in tiles(q,size))


def mask(size,regions):
    out=np.zeros(size[::-1],np.uint8)
    for r in regions:
        q=r.outline()
        for sl in tiles(q,size):
            out[sl][raster(q,sl)]=255
    return Image.fromarray(out)
