"""确定性几何压力测试。所有图案均为程序生成的灰阶线条、网点和色块。"""
import io
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from PIL import Image
from auto_select import scan
from clean_beta import Region
from test_geometry import iou
cv2.setNumThreads(1)


def fixture(page):
    rng=np.random.default_rng(93217+page)
    side=940
    data=np.full((side,side),250,np.uint8)
    targets=[]
    controls=[]
    light=np.array([15,24,31,43,53,66,76,90,102,115,130,145])
    rng.shuffle(light)
    for n in range(16):
        cx,cy=116+235*(n%4),116+235*(n//4)
        dx,dy=np.meshgrid(np.arange(-108,108),np.arange(-108,108))
        tile=np.full(dx.shape,int(rng.integers(205,255)),np.uint8)
        if (page+n)%3==1:
            tile[((dx+dy)%6==0)&((dy-dx)%6<3)]=35
        if (page+n)%3==2:
            tile[dx-2*dy>5]=175
        for _ in range(5):
            a,b=rng.integers(30,180,2)
            cv2.line(tile,(a,22),(b,194),int(rng.integers(0,85)),int(rng.choice([1,1,2,3])),cv2.LINE_AA)
        angle=float(rng.uniform(-89.,89.)) if n%3 else float(rng.choice([0,90]))
        rad=np.radians(angle)
        length=float(rng.integers(30,155))
        width=max(7.,length/float(rng.uniform(1.9,6.7)))
        mask=(np.abs(dx*np.cos(rad)+dy*np.sin(rad))<=length*.5)&(np.abs(dy*np.cos(rad)-dx*np.sin(rad))<=width*.5)
        box=((cx,cy),(length,width),angle)
        if n<12:
            tile[mask]=(tile[mask].astype('f')*(light[n]/245.)).astype('uint8')
            targets.append((box,int(light[n])))
        else:
            tile[mask]=(0,1,3,5)[n-12]
            controls.append(box)
        data[cy-108:cy+108,cx-108:cx+108]=tile
    out=io.BytesIO()
    Image.fromarray(data).save(out,['WEBP','JPEG','PNG'][page%3],quality=80+page%11)
    out.seek(0)
    return Image.open(out).convert('RGB'),targets,controls


def trial(page):
    image,refs,controls=fixture(page)
    boxes=scan(image,(),Region)[0]
    out=[((r.x-.5,r.y-.5),(r.w,r.h),r.angle) for r in boxes]
    candidates=sorted(((iou(r,z),i,j) for i,(r,_) in enumerate(refs) for j,z in enumerate(out)),reverse=True)
    used=set()
    hits=set()
    for score,i,j in candidates:
        if score<.5:break
        if i in hits or j in used:continue
        hits.add(i)
        used.add(j)
    opaque=sum(any(iou(r,z)>=.5 for z in out) for r in controls)
    dark=sum(refs[i][1]<=53 for i in hits)
    return len(refs),len(hits),len(out)-len(hits),len(controls),opaque,dark


if __name__=='__main__':
    import sys
    start=60 if '--holdout' in sys.argv else 0
    with ProcessPoolExecutor(max_workers=2) as pool:
        data=np.array(list(pool.map(trial,range(start,start+60))))
    print('目标数、命中数、多余框、近黑对照数、近黑误选、深灰命中')
    print('全部',data.sum(0))
    for j,name in enumerate(['WebP','JPEG','PNG']):
        print(name,data[j::3].sum(0))

