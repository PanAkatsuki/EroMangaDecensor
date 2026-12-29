"""仅用程序化灰阶几何图案训练小型残差回归器。python training/residual_fit.py 新目录"""
from pathlib import Path
import os,sys,io,time,math
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/'src'))
import numpy as np
from PIL import Image
import cv2
from concurrent.futures import ProcessPoolExecutor
import recovery as rc,repair as rp
cv2.setNumThreads(1)
def synthetic(i):
    rng=np.random.default_rng(321374+i)
    u=rng.uniform
    size=96
    y,x=np.mgrid[0:size,0:size].astype('f')+.5
    def uv(a):
        c,s=np.cos(a),np.sin(a)
        return ((x-48)*c+(y-48)*s,(y-48)*c-(x-48)*s)
    a,b=uv(u(-3,3))
    mode=i%8
    base=rng.choice([255.,255.,u(196,241),u(154,243)])
    g=base+u(-.53,.53)*a if u()<.36 else np.full_like(x,base)
    if u()<.68:
        g+=u(-98,58)*rc.curve((b+u(-28,28)-a*a*u(-.02,.02))/u(.3,4))
    if mode in (1,2,3):
        period=u(2.45,6.7)
        a,b=uv(rng.choice([0.,np.pi/4,u(-3,3)]))
        h=(np.cos(2*np.pi*a/period)+np.cos(2*np.pi*b/period))
        g-=u(35,206)*rc.curve((h-u(.28,1.45))/u(.12,.91))
    n=rng.choice([0,1,2,2,4]) if mode!=4 else 7
    for j in range(n):
        a,b=uv(u(-3,3))
        edge=b+u(-24,24)+a*a*u(-.016,.016)
        length=int(rng.choice([1,1,1,2,5,8,13]))
        width=u(.17,1.2) if length>1 or u()<.83 else u(1.3,4.5)
        stroke=rng.choice([0,0,9,35,255,u(20,116)])
        delta=u(2.,5.5)
        for off in range(length):
            alpha=rc.curve((width-abs(edge+off*delta))/u(.24,.67))
            if u()<.64:alpha*=rc.curve((u(4,37)-abs(a+u(-26,26)))/1.1)
            g+=alpha*(stroke-g)
    g=cv2.GaussianBlur(g,(5,5),u(.21,.65))
    ref=np.rint(g).clip(0,255)
    angle=float(rng.choice([u(-90,90),u(-90,90),u(-90,90),90,0]))
    L=u(32,75)
    h=u(6.2,31)
    def rect(x,y,deg,l,h):
        c,s=np.cos(np.radians(deg)),np.sin(np.radians(deg))
        return x-.5*(c*l-s*h),y-.5*(s*l+c*h),deg,l,h
    true=rect(48.,48.,angle,L,h)
    d=np.minimum.reduce(rp.geometry(ref.shape,true)[0])
    alpha=float(rng.choice([u(.35,.70),u(.63,.83),u(.80,.91),u(.90,.951)]))
    mask=rc.curve(d/u(.21,1.06))
    if u()<.39:mask+=np.sign(d)*u(0.,.093)*np.exp(-((abs(d)-u(.77,1.45))/.56)**2)
    raw=ref*(1.-alpha*mask)
    if u()<.22:
        fg=np.hypot(x-48+u(-19,19),y-48+u(-11,11))
        sel=rc.curve((u(5,12)-fg)/.37)
        raw+=(ref-raw)*sel
    raw=np.rint(raw).clip(0,255).astype('uint8')
    if u()<.85:
        f=io.BytesIO()
        Image.fromarray(raw).save(f,'JPEG' if u()<.43 else 'WEBP',quality=int(u(60,100)),method=1)
        f.seek(0)
        with Image.open(f) as im:raw=np.array(im.convert('L'))
    sd=u(.018,.79)
    fit=rect(48+rng.normal(0,sd),48+rng.normal(0,sd),angle+rng.normal(0,sd*.84),L+rng.normal(0,sd*1.65),h+rng.normal(0,sd))
    sides,normals,_=rp.geometry(raw.shape,fit)
    raw=raw.astype(float)
    result=rc.calibrate(raw,sides,normals,alpha,None)
    if result is None or abs(result[0]+alpha-1)>.039:return
    t,m,dist=result[:3]
    base,protect,ch,ext=rc.describe(raw,t,m,dist)
    w=(dist> -2.5)&(x>4)&(y>4)&(x<size-4)&(y<size-4)&~protect
    importance=w*(1.+1.45*(abs(dist)<1.65)+1.15*(abs(ref-cv2.blur(ref,(3,3)))>9))
    indices=rng.choice(w.size,184,p=importance.ravel()/importance.sum())
    yy,xx=np.unravel_index(indices,raw.shape)
    return rc.features(ch,ext,yy,xx),((ref[yy,xx]-base[yy,xx])/44.).astype('f')[:,None]
def train(dest,count=3500,epochs=23):
    start=time.perf_counter()
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'residual.npz').exists():raise FileExistsError('权重已存在，另选目录。')
    with ProcessPoolExecutor(max_workers=5) as pool:
        pairs=[p for p in pool.map(synthetic,range(count),chunksize=24) if p is not None]
    x,y=[np.concatenate(items) for items in zip(*pairs)]
    del pairs
    n=len(x)//13
    vx,vy=x[-n:],y[-n:]
    x,y=x[:-n],y[:-n]
    print('train',x.shape,'validation',vy.shape, 'baseline',float(abs(vy).mean()*44),round(time.perf_counter()-start,2),flush=True)
    rng=np.random.default_rng(8482)
    dims=[x.shape[1],80,56,32,1]
    params={}
    for i,(a,b) in enumerate(zip(dims,dims[1:])):
        params['w%d'%i]=(rng.normal(size=(a,b))*math.sqrt((1.6 if b>1 else .012)/a)).astype('f')
        params['b%d'%i]=np.zeros(b,'f')
    first={k:np.zeros_like(v) for k,v in params.items()}
    var={k:np.zeros_like(v) for k,v in params.items()}
    def predict(inp):
        z=[inp]
        for i in range(4):
            a=z[-1]@params['w%d'%i]+params['b%d'%i]
            z.append(np.maximum(a,a*.08) if i<3 else a)
        return z
    it=0
    best=100.
    for e in range(epochs):
        order=rng.permutation(len(x))
        for start_idx in range(0,len(order),1024):
            idx=order[start_idx:start_idx+1024]
            z=predict(x[idx])
            delta=z[-1]-y[idx]
            up=(delta/np.sqrt(.009+delta**2)+.26*delta)/len(idx)
            it+=1
            progress=(e+start_idx/len(x))/epochs
            rate=.000105+.0023*min(1.,.05+it/290)*(.5+.5*math.cos(math.pi*progress))
            for i in range(3,-1,-1):
                kw,kb='w%d'%i,'b%d'%i
                if i<3:up*=.08+.92*(z[i+1]>0.)
                dw=z[i].T@up
                db=up.sum(0)
                if i:up=up@params[kw].T
                for k,g in ((kw,dw),(kb,db)):
                    first[k]=.9*first[k]+.1*g
                    var[k]=.997*var[k]+.003*g*g
                    params[k]-=rate*(math.sqrt(1-.997**it)/(1.-.9**it)*first[k]/(np.sqrt(var[k])+1e-7)+.002*params[k])
        score=float(abs(predict(vx)[-1]-vy).mean()*44)
        if score<best:
            best=score
            np.savez(dest/'residual.npz',**params)
        if e%3==0 or e==epochs-1:print(e+1,round(score,3),round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':train(Path(sys.argv[1]))

