"""独立几何回归。只使用程序生成的线条、网点及旋转矩形。"""
from pathlib import Path
import sys,io
import numpy as np
from PIL import Image
import cv2
from auto_select import scan
from clean_beta import Region

def fixture(n):
    rng=np.random.default_rng(1750+n)
    size=880
    g=np.full((size,size),245,np.uint8)
    yy,xx=np.indices(g.shape)
    for grid in range(4):
        for off in (0,1):
            s=200*grid+30+off*180
            cv2.line(g,(20,s),(850,s),28,int(rng.integers(1,5)))
    ref=[]
    for i in range(6):
        x,y=(i%2)*420+228,(i//2)*280+165
        angle=float(rng.uniform(-90.,90.))
        w=float(rng.uniform(42,168))
        h=float(w/rng.uniform(2,6))
        if n%2:
            zone=(np.abs(xx-x)<158)&(np.abs(yy-y)<118)
            g[zone&(((xx+yy)%5==0)&((xx-yy)%5<2))]=32
        for j in range(5):
            a,b=rng.integers(-82,82,2)
            cv2.line(g,(x+a,y-98),(x+b,y+105),int(rng.integers(5,110)),int(rng.choice([1,1,2])))
        ref.append(((float(x),float(y)),(w,h),angle))
        co,si=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
        mask=(np.abs((xx-x)*co+(yy-y)*si)<w/2)&(np.abs((yy-y)*co-(xx-x)*si)<h/2)
        g[mask]=np.uint8(g[mask]*rng.uniform(.30,.59))
    buf=io.BytesIO()
    Image.fromarray(g).save(buf,'WEBP',quality=int(rng.integers(62,94)))
    buf.seek(0)
    return Image.open(buf).convert('RGB'),ref

def iou(a,b):
    _,p=cv2.rotatedRectangleIntersection(a,b)
    if p is None:return 0.
    area=cv2.contourArea(p)
    return area/(np.prod(a[1])+np.prod(b[1])-area)

def run(n):
    im,ref=fixture(n)
    boxes=scan(im,(),Region)[0]
    pred=[((r.x-.5,r.y-.5),(r.w,r.h),r.angle) for r in boxes]
    pairs=sorted(((iou(a,b),i,j) for i,a in enumerate(ref) for j,b in enumerate(pred)),reverse=True)
    left=set();right=set()
    for sc,i,j in pairs:
        if sc<.5:break
        if i in left or j in right:continue
        left.add(i);right.add(j)
    return (len(ref),len(left),len(pred)-len(left))
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=np.array(list(pool.map(run,range(48))))
    print('total / matched / extra',data.sum(0),'plain',data[::2].sum(0),'dots',data[1::2].sum(0))

