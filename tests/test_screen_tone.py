"""数值基准。所有信号在内存构造，无额外图像编码。"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import sys
import numpy as np
import cv2
from PIL import Image
import clean_beta as api, engine55
from test_adaptive_screen import solve
cv2.setNumThreads(1)
GROUPS=('clean','peaks','rim','both','detail','natural','bright','offset','shadow','mixed','saturated')

def signal(kind,n):
    rng=np.random.default_rng(n)
    u=rng.uniform
    p=u(2.82,5.1)
    narrow=(kind=='narrow')
    if narrow:p=3.426
    y,x=np.mgrid[:146,:210]
    x=x-105
    y=y-73
    angle=u(-.22,.22)
    if narrow:angle=0.
    c,s=np.cos(angle),np.sin(angle)
    a,b=(x*c+y*s)/p+u(0,1),(y*c-x*s)/p+u(0,1)
    g=np.cos(2*np.pi*a)*np.cos(2*np.pi*b)
    tone=u(163.,214.)+x*u(-.13,.13)+y*u(-.07,.07)
    texture=u(62.,107.)*np.tanh(g*u(1.2,2.7))
    if kind=='detail':tone=tone+18*np.tanh((x+2*y)/23)
    alpha=u(.40,.71)
    r=api.Region(105,73,u(95.,148.),u(16.,37.),u(-68.,68.),override=alpha if n%2 else None)
    if narrow:
        alpha=.624
        r=api.Region(105,73,u(65.,139.),u(16.,23.),u(43.,76.),override=alpha if n%2 else None)
        kind='both'
    d=np.minimum.reduce(engine55.geometry(x.shape,r.rect())[0])
    width=u(.45,.71)
    mask=engine55.cdf(np.clip(d/width,-6,6))
    ink=np.zeros_like(d,bool)
    if kind=='detail':ink=(abs(y-.24*x-5)<1.1)|(abs(.92*x+.22*y+14)<1.7)
    if kind in ('natural','shadow'):tone-=u(15,30)*np.exp(-((d-.63)/.83)**2)
    if kind=='mixed':
        texture=np.where(x+0.35*y>0,texture,67.*np.tanh(1.8*np.cos(2*np.pi*x/5.61)*np.cos(2*np.pi*y/5.61)))
    if kind=='saturated':
        # 过亮的原始波峰在图外也已自然饱和，越界不一定意味着应补光。
        tone+=24.
    truth=np.rint(np.clip(tone+texture,0.,255.))
    truth[ink]=16.
    v=truth.copy()
    if kind=='saturated':v=tone+texture
    if kind in ('peaks','both','detail','offset','shadow','mixed'):
        # 覆盖区内的高频振幅增大，亮部在反算后会越过上限，原均值不变。
        local=cv2.GaussianBlur(truth,(0,0),p*.68)
        v+=mask*u(.18,.58)*(truth-local)*(~ink)
    if kind in ('rim','both','detail','offset','bright','mixed'):
        # 透明遮罩有轻微非对称的过渡，强度和位置独立随机。
        depth=u(.025,.078)*(-1. if kind=='bright' else 1.)
        mask=mask+depth*np.exp(-.5*((d-u(.5,1.15))/u(.42,.79))**2)
    raw=np.rint(np.clip(v*(1.-alpha*mask),0.,255.)).astype('uint8')
    if kind=='offset':r=replace(r,x=r.x+u(-.33,.33),y=r.y+u(-.33,.33),w=r.w+u(-.55,.55),h=r.h+u(-.55,.55))
    return Image.fromarray(raw),r,truth,d,ink

def evaluate(args):
    kind,n=args
    im,r,truth,d,ink=signal(kind,n)
    old,i=solve(im,r,'adaptive24')
    new,j=solve(im,r,'adaptive25')
    assert i['opacity_used']==j['opacity_used'] and i.get('edge_fit_px')==j.get('edge_fit_px')
    assert np.array_equal(old[d< -2.5],new[d< -2.5])
    assert np.array_equal(old[ink & (old<32)],new[ink & (old<32)])
    def metrics(out):
        error=out-truth
        inner=error[d>=3]
        edge=error[(d>=0)&(d<1.5)]
        return [abs(inner).mean(),abs(edge).mean(),inner.mean(),edge.mean(),abs(inner.mean()),abs(edge.mean()),np.maximum(edge,0.).mean()]
    return [*metrics(old),*metrics(new),j.get('tone_clip_pixels',0),j.get('tone_rim_pixels',0)]

def run(start=2000,count=12,kinds=GROUPS):
    with ProcessPoolExecutor(max_workers=3) as pool:
        for kind in kinds:
            t=np.array(list(pool.map(evaluate,[(kind,n) for n in range(start,start+count)],chunksize=2)))
            print(kind,count,'MAE core, rim / bias / abs bias / positive rim',t[:,:7].mean(0).round(3).tolist(),
                  t[:,7:14].mean(0).round(3).tolist(),'active',(t[:,14:]!=0).sum(0).tolist(),
                  'better',(t[:,7:9]<t[:,:2]).sum(0).tolist(),'worse',(t[:,7:9]>t[:,:2]).sum(0).tolist(),flush=True)

if __name__=='__main__':
    run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3:] or GROUPS)
