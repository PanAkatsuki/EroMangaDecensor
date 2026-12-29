"""仅用程序化灰阶几何图案训练小型残差回归器。python training/texture_fit.py 新目录"""
from pathlib import Path
import os,sys,io,time,math
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/'src'))
import numpy as np
from PIL import Image
import cv2
from concurrent.futures import ProcessPoolExecutor
import recovery as rc,repair as rp,texture as tex
cv2.setNumThreads(1)
def synthetic(i):
    rng=np.random.default_rng(872341+i)
    u=rng.uniform
    size=96
    y,x=np.mgrid[0:size,0:size].astype('f')+.5
    def uv(a):
        c,s=np.cos(a),np.sin(a)
        return ((x-48)*c+(y-48)*s,(y-48)*c-(x-48)*s)
    a,b=uv(u(-3,3))
    mode=i%11
    base=rng.choice([255.,255.,255.,254.,u(205,242),u(162,235)])
    g=base+u(-.53,.53)*a if u()<.36 else np.full_like(x,base)
    if u()<.68:
        g+=u(-98,58)*rc.curve((b+u(-28,28)-a*a*u(-.02,.02))/u(.3,4))
    if mode in (1,2,3,8,9):
        period=u(2.45,6.7)
        a,b=uv(rng.choice([0.,np.pi/4,u(-3,3)]))
        h=(np.cos(2*np.pi*a/period)+np.cos(2*np.pi*b/period))
        g-=u(35,206)*rc.curve((h-u(.28,1.45))/u(.12,.91))
    if mode==8:
        # 排线和线宽变化，含锯齿和不同的采样相位。
        g=base-u(85,230)*rc.curve((np.cos(2*np.pi*a/period)-u(.12,.89))/u(.08,.45))
    n=rng.choice([0,1,1,2,2,3]) if mode!=4 else 6
    for j in range(n):
        a,b=uv(u(-3,3))
        edge=b+u(-24,24)+a*a*u(-.016,.016)
        length=int(rng.choice([1,1,1,2,5,8,13]))
        width=u(.24,1.08) if length>1 or u()<.83 else u(1.3,4.5)
        stroke=rng.choice([0,0,9,35,255,u(20,116)])
        delta=u(2.,5.5)
        for off in range(length):
            alpha=rc.curve((width-abs(edge+off*delta))/u(.24,.67))
            if u()<.64:alpha*=rc.curve((u(4,37)-abs(a+u(-26,26)))/1.1)
            g+=alpha*(stroke-g)
    g=cv2.GaussianBlur(g,(5,5),u(.22,.71))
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
    if u()<.17:
        # 附加轻微的单侧边缘色差，模拟复印、二次缩放。
        mask+=u(-.044,.045)*np.exp(-((d-u(.55,2.7))/.81)**2)
    raw=ref*(1.-alpha*mask)
    if i%6==0:
        # 信息在图像缩小前被混合，内部和边界经历相同的低通。
        w=u(.30,.60)
        raw=cv2.GaussianBlur(raw,(5,5),w)
        ref=cv2.GaussianBlur(ref,(5,5),w)
    if u()<.22:
        fg=np.hypot(x-48+u(-19,19),y-48+u(-11,11))
        sel=rc.curve((u(5,12)-fg)/.37)
        raw+=(ref-raw)*sel
    raw=np.rint(raw).clip(0,255).astype('uint8')
    if u()<.72:
        f=io.BytesIO()
        Image.fromarray(raw).save(f,'JPEG' if u()<.43 else 'WEBP',quality=int(u(68,99)),method=1)
        f.seek(0)
        with Image.open(f) as im:raw=np.array(im.convert('L'))
    sd=u(.018,.79)
    fit=rect(48+rng.normal(0,sd),48+rng.normal(0,sd),angle+rng.normal(0,sd*.84),L+rng.normal(0,sd*1.65),h+rng.normal(0,sd))
    sides,normals,_=rp.geometry(raw.shape,fit)
    raw=raw.astype(float)
    result=rc.calibrate(raw,sides,normals,alpha,None)
    if result is None or abs(result[0]+alpha-1)>.039:return
    t,m,dist=result[:3]
    base,protect,ch,ext=tex.prepare(raw,t,m,dist)
    w=(dist> -2.5)&(x>4)&(y>4)&(x<size-4)&(y<size-4)&~protect
    # 适当增加穿越边缘的墨线、暗网点和抗锯齿像素的比重。
    detail=(abs(ref-cv2.blur(ref,(3,3)))>12)
    importance=w*(1.+1.45*(abs(dist)<1.65)+1.55*detail+1.55*((ref<127)&detail))
    indices=rng.choice(w.size,160,p=importance.ravel()/importance.sum())
    yy,xx=np.unravel_index(indices,raw.shape)
    return tex.predictors(ch,ext,yy,xx),((ref[yy,xx]-base[yy,xx])/36.).astype('f')[:,None]
def train(dest,count=5400,epochs=32):
    start=time.perf_counter()
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'texture.npz').exists():raise FileExistsError('权重已存在，另选目录。')
    with ProcessPoolExecutor(max_workers=5) as pool:
        pairs=[p for p in pool.map(synthetic,range(count),chunksize=24) if p is not None]
    n=(len(pairs)//13)*160
    x,y=[np.concatenate(items) for items in zip(*pairs)]
    del pairs
    vx,vy=x[-n:],y[-n:]
    x,y=x[:-n],y[:-n]
    print('train',x.shape,'validation',vy.shape, 'baseline',float(abs(vy).mean()*36),round(time.perf_counter()-start,2),flush=True)
    rng=np.random.default_rng(114042)
    dims=[x.shape[1],96,64,32,1]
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
            up=(delta/np.sqrt(.003+delta**2)+.16*delta)/len(idx)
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
        score=float(abs(predict(vx)[-1]-vy).mean()*36)
        if score<best:
            best=score
            np.savez(dest/'texture.npz',**params)
        if e%3==0 or e==epochs-1:print(e+1,round(score,3),round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':train(Path(sys.argv[1]))

