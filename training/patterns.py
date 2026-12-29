"""只生成几何测试图案进行监督训练，不访问漫画或用户图片。"""
import sys,math,time,os
from pathlib import Path
from io import BytesIO
import multiprocessing as mp
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
import repair as rp
from strokes import descriptors,patches
from split_tone import fade
SIDE=64
SCALE=4
ROOT=Path(__file__).resolve().parent
R=SIDE*SCALE
yy,xx=np.ogrid[:R,:R]
xx=(xx+.5)/SCALE-32
yy=(yy+.5)/SCALE-32
def resize(a,method=Image.Resampling.LANCZOS):
    return a.resize((SIDE,SIDE),method)
def webp(a,q):
    f=BytesIO()
    a.save(f,format='WEBP',quality=int(q),method=2)
    f.seek(0)
    with Image.open(f) as img:return img.convert('L')
def axes(t):
    c,s=np.cos(t),np.sin(t)
    return xx*c+yy*s,yy*c-xx*s
def point(a,b,ang):
    c,s=math.cos(ang),math.sin(ang)
    return round((a*c-b*s+32)*SCALE),round((a*s+b*c+32)*SCALE)
def draw(rng):
    u=rng.uniform
    base=rng.choice([255.,255.,254.,224.,212.,u(168.,249.)])
    fg=u(-27,27) if u()<.5 else 0.
    a,b=axes(u(-3,3))
    image=np.full((R,R),base)+fg*fade(a,-25,22)
    if u()<.45:
        shape=np.hypot((a-u(-12,12))/u(7,34),(b-u(-18,18))/u(8,39))
        image+=u(-67,22)*fade(shape,1.,u(.4,.99))
    ink=Image.fromarray(np.uint8(np.clip(image,15,255)))
    pen=ImageDraw.Draw(ink)
    if u()<.52:
        for i in range(rng.integers(1,5)):
            x,y=u(-20,20),u(-10,14)
            w,h=u(.9,7.),u(.5,4.)
            pen.ellipse([point(x-w,y-h,0),point(x+w,y+h,0)],fill=255)
    for i in range(rng.choice([0,1,1,2,2,3])):
        theta=u(-math.pi,math.pi)
        wiggle=u(-17,17)
        origin=u(-22,22)
        width=u(.34,1.36) if u()<.85 else u(1.4,3.3)
        n=int(rng.choice([1,1,2,2,3,6,9]))
        for j in range(n):
            k=origin+j*u(1.65,4.7)
            lo=u(-33,-5)
            hi=u(-2,33)
            pts=[point(s,k+wiggle*(s/27)**2,theta) for s in np.linspace(lo,hi,34)]
            pen.line(pts,fill=int(rng.choice([0,5,14,35,u(65,145)])),width=max(1,round(width*SCALE)))
    return ink
def pattern(i):
    rng=np.random.default_rng(i+937791)
    u=rng.uniform
    angle=u(-1.57,1.57)
    length=u(28,82)
    h=u(6.,14.) if u()<.44 else u(14.,34.)
    opacity=u(.54,.82) if u()<.48 else u(.688,.719)
    active=opacity+u(-.008,.008)
    theta=angle+rng.normal(0,(.002 if u()<.91 else .014))
    c,s=np.cos(angle),np.sin(angle)
    x0=32.-.5*(c*length-s*h)
    y0=32.-.5*(s*length+c*h)
    box=(x0,y0,angle*180./np.pi,length,h)
    ink=draw(rng)
    a,b=axes(theta)
    mask=np.minimum(length/2.-abs(a+u(-.75,.75)),h/2.-abs(b+rng.normal(0,.095)))
    ref=resize(ink)
    if u()<.76:
        scene=np.asarray(ink,dtype=float)
        scene*=1.-active*(mask>0.)
        softened=Image.fromarray(np.uint8(np.clip(np.rint(scene),0,255)))
        sigma=u(.13,.47)*SCALE
        blurred=softened.filter(ImageFilter.GaussianBlur(sigma))
        raw=resize(blurred,Image.Resampling.LANCZOS if u()<.86 else Image.Resampling.BICUBIC)
        ref=resize(ink.filter(ImageFilter.GaussianBlur(sigma)))
    else:
        sides,normals,m=rp.geometry((SIDE,SIDE),box)
        d=np.minimum.reduce(sides)
        cover=rp.cdf(d/u(.36,.65))
        cover+=np.sign(d)*u(0.,.096)*np.exp(-((abs(d)-1.14)/.51)**2)
        raw=Image.fromarray(np.rint(np.clip(np.asarray(ref)*(1-active*cover),0.,255.)).astype('uint8'))
    if u()<.2:
        x,y,w=u(-5,38),u(14,35),u(7,21)
        for v in [raw,ref]:
            ImageDraw.Draw(v).ellipse((x,y,x+w,y+2*w),fill=247,outline=4,width=2)
    if u()<.97:raw=webp(raw,u(71,99))
    return np.asarray(raw,dtype=float),np.asarray(ref,dtype=float),box,opacity
def example(i):
    raw,ref,bar,alpha=pattern(i)
    pad=20
    big=np.pad(raw,pad,mode='reflect')
    loc=(bar[0]+pad,bar[1]+pad,*bar[2:])
    report={}
    if bar[4]<=12 and i%4==0:report['original_opacity']=alpha+.09
    old,win,used=rp.solve(big,loc,alpha,alpha,0,True,report,True,100,None,0)
    old=old[pad:-pad,pad:-pad]
    sides,_,coverage=rp.geometry(raw.shape,bar)
    d=np.minimum.reduce(sides)
    desc=descriptors(raw,old,d,coverage,alpha)
    contrast=rp.std(old,1)
    rng=np.random.default_rng(1175+i)
    y,x=np.ogrid[:SIDE,:SIDE]
    region=(x>=5)&(y>=5)&(x<SIDE-5)&(y<SIDE-5)&(d>=-3.5)
    scores=(1.+3.*(contrast>19)+2.*(abs(d)<2.15))*region
    sel=rng.choice(SIDE*SIDE,288,replace=True,p=scores.ravel()/scores.sum())
    j,k=np.unravel_index(sel,raw.shape)
    features=patches(desc,j,k,alpha)
    target=((ref[j,k]-old[j,k])/32.).astype('f')
    return features,target
def batch(j):
    pairs=[example(j*30+i) for i in range(30)]
    a,b=[np.concatenate(items,axis=0) for items in zip(*pairs)]
    np.savez(ROOT/'dataset'/('%03d.npz'%j),x=a,y=b)
    return j
if __name__=='__main__':
    (ROOT/'dataset').mkdir(exist_ok=True)
    t=time.perf_counter()
    tasks=range(int(sys.argv[2]))
    with mp.Pool(5) as pool:
        for n,j in enumerate(pool.imap_unordered(batch,tasks),1):
            if n%8==0 or n==1:print(n,'batches',round(time.perf_counter()-t,2),flush=True)

