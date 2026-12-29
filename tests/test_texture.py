"""固定种子的独立几何回归，无需漫画、网络或外部数据。"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,io,math
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np, cv2
from PIL import Image
import repair
from clean_beta import Region
from refit import allow_rim
cv2.setNumThreads(1)

def pattern(i):
    rng=np.random.default_rng(621775+i)
    u=rng.uniform
    n=128
    scale=3
    y,x=np.mgrid[:scale*n,:scale*n].astype('f')/scale+.5/scale-n/2
    a=u(-1.5,1.5)
    X,Y=x*np.cos(a)+y*np.sin(a),y*np.cos(a)-x*np.sin(a)
    bg=float(rng.choice([255.,235.,219.,196.]))
    paper=(bg+X*u(-.20,.20)).clip(0,255)
    kind=(i//3)%5
    freq=None
    if kind==0:
        dark=np.zeros_like(X)
        for j in range(5):
            s=(j-2)*u(6.5,11.)
            curve=X+u(-.012,.012)*Y**2+u(-.17,.17)*Y-s
            dark=np.maximum(dark,(abs(curve)<u(.35,1.25))*u(.58,.99))
    elif kind==1:
        period=u(2.8,6.8)
        threshold=u(.88,1.56)
        phase=u(0,2*np.pi)
        dark=((np.cos(X*2*np.pi/period+phase)+np.cos(Y*2*np.pi/period))>threshold)*u(.52,1.)
    elif kind==2:
        period=u(2.6,6.)
        dark=(np.cos(X*2*np.pi/period)>.58)*u(.37,.86)
        if i%2:dark=np.maximum(dark,(np.cos((Y-.08*X)*2*np.pi/(period*1.1))>.72)*u(.3,.6))
    else:
        dark=(np.hypot(X*.87+36,Y-7)<21)*.095
    blank=paper*(1.-dark)
    angle=float(rng.choice([u(-90,90),0.,90.,u(-75,75)]))
    c,s=np.cos(np.radians(angle)),np.sin(np.radians(angle))
    r=Region(64.+u(-1,1),64.+u(-1,1),u(56.,98.),u(9.,31.),angle)
    alpha=u(.53,.94)
    qx,qy=x-r.x+64,y-r.y+64
    d=np.minimum(r.w*.5-abs(c*qx+s*qy),r.h*.5-abs(c*qy-s*qx))
    layer=(d>0.).astype('f')
    blur=u(.11,.74)*scale
    if kind==4:
        # 内缘独立加深，留出少量底图信号。轮廓宽度、透光率和抗锯齿均变化。
        rim=(d>0.)&(d<u(.98,2.8))
        layer[rim]=max(alpha,u(.895,.997))/alpha
    layer=cv2.GaussianBlur(layer,(13,13),blur)
    def shrink(g):
        low=cv2.GaussianBlur(g.astype('f'),(7,7),.84)
        return np.rint(cv2.resize(low,(n,n),interpolation=cv2.INTER_AREA)).clip(0,255).astype('uint8')
    ref=shrink(blank)
    raw=shrink(blank*(1.-alpha*layer))
    if i%3:
        buf=io.BytesIO()
        Image.fromarray(raw).save(buf,('JPEG' if i%3==1 else 'WEBP'),quality=int(u(70,97)),method=2)
        buf.seek(0)
        with Image.open(buf) as im:raw=np.array(im.convert('L'))
    dist=np.minimum.reduce(repair.geometry(ref.shape,r.rect())[0])
    fitted=allow_rim(replace(r,x=r.x+rng.normal(0,.32),y=r.y+rng.normal(0,.32),w=r.w+u(-1,1),h=r.h+u(-.8,.8),angle=r.angle+rng.normal(0,.21)))
    return ref,raw,dist,fitted,kind
def pair(i):
    ref,raw,d,r,kind=pattern(i)
    im=Image.fromarray(raw)
    output=[]
    ref=ref.astype('f')
    interior=d>2.75
    edge=abs(d)<1.85
    ink=(ref<140)&(d>-.5)
    lap=ref-cv2.blur(ref,(5,5))
    for method in ('v13','local'):
        fx,rep=repair.restore(im,[replace(r,method=method)])
        z=np.asarray(fx.convert('L'),dtype='f')
        err=abs(z-ref)
        delta=(z-cv2.blur(z,(5,5)))-lap
        output.append((err[d>-.65].mean(),err[edge].mean(),err[interior].mean(),abs(delta[interior]).mean(),
                      err[ink].mean() if ink.any() else np.nan,
                      float((z[ink]>183).mean()) if ink.any() else np.nan))
    return kind,np.array(output)
def run(start=1000,n=300):
    with ProcessPoolExecutor(max_workers=4) as pool:rows=list(pool.map(pair,range(start,start+n),chunksize=3))
    for k,t in enumerate(('细线','网点','排线','底色','深色内缘')):
        v=np.stack([z for i,z in rows if i==k])
        print(t,len(v),'总误差 / 边缘 / 内部 / 高频误差 / 暗线 / 变浅比例')
        for tag,m in zip(('1.3','1.4'),v.transpose(1,0,2)):
            print(tag,*[round(float(np.nanmean(a)),4) if np.isfinite(a).any() else '—' for a in m.T])
    return rows
if __name__=='__main__':run()

