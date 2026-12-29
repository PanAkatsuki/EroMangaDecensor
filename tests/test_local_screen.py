"""纯灰度数学信号，用像素数组作参考。所有输入均未经额外编码。"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import sys
import numpy as np
import cv2
from PIL import Image
import engine55,clean_beta as api,repair,surfaces
from test_adaptive_screen import solve
cv2.setNumThreads(1)

GROUPS=('single','double','triple','flat','noise','step','lines')
def sample(kind,n,mode='uniform'):
    rng=np.random.default_rng(n)
    u=rng.uniform
    y,x=np.mgrid[:138,:232]
    x=x-116
    y=y-69
    def dot(period,angle,sharp):
        c,s=np.cos(angle),np.sin(angle)
        a,b=(x*c+y*s)/period+u(0,1),(y*c-x*s)/period+u(0,1)
        v=np.cos(2.*np.pi*a)*np.cos(2.*np.pi*b)
        return np.tanh(sharp*v)*u(40,80)
    g=dot(u(2.83,3.64),u(-.11,.11),u(.75,3.2))
    h=dot(u(4.13,5.9),u(-.42,.42),u(.8,3.2))
    f=dot(u(3.38,4.16),u(.27,.5),1.8)
    seam=x-u(-.32,.32)*y-u(-17,17)
    gray=u(132,171)+u(-.13,.13)*x+u(-.07,.07)*y
    if kind in ('double','noise','lines'):g=np.where(seam<0,g,h)
    if kind=='triple':g=np.where(seam<-31,g,np.where(seam>31,h,f))
    if kind=='flat':g=np.where(seam<0,g,0)
    if kind=='step':g=np.where(seam<0,g,.47*g)
    # 作为纸纹一部分的非周期微小起伏，在矩形内外都存在，应该保留。
    truth=gray+g+rng.normal(0,u(.1,2.8),x.shape)
    if kind=='flat':truth[seam>0]=gray[seam>0]
    ink=abs(y-u(-.09,.09)*x-u(-7,7))<u(1.,2.)
    if kind=='lines':truth[ink]=u(3,25)
    truth=np.rint(np.clip(truth,0,255)).astype('uint8')
    alpha=u(.36,.69)
    r=api.Region(116,69,180.,u(31,56),u(-14.,14.),override=alpha if n%2 else None)
    d=np.minimum.reduce(engine55.geometry(truth.shape,r.rect())[0])
    width=u(.42,.69)
    mask=engine55.cdf(np.clip(d/width,-6,6))
    opacity=alpha*mask
    if mode=='edge':
        deep=engine55.cdf(np.clip((d-u(.95,2.15))/width,-6,6))
        opacity+=(u(.8,.94)-alpha)*(mask-deep)
    raw=truth*(1.-opacity)
    if kind=='noise':
        raw+=mask*(seam>0)*rng.normal(0.,3.5,x.shape)
    raw=np.rint(raw.clip(0,255)).astype('uint8')
    return Image.fromarray(raw),r,truth,d,seam,ink


def compare(data):
    kind,n,mode=data
    im,r,ref,d,seam,ink=sample(kind,n,mode)
    old,info=solve(im,r,'adaptive22',mode)
    new,j=solve(im,r,'adaptive24',mode)
    assert np.array_equal(old[d<2.],new[d<2.]),(n,kind,'rim')
    assert j['opacity_used']==info['opacity_used']
    assert j.get('edge_fit_px')==info.get('edge_fit_px')
    if kind=='flat':assert np.array_equal(old[seam>9],new[seam>9])
    if kind=='lines':assert np.array_equal(old[ink],new[ink])
    a,b=abs(old-ref),abs(new-ref)
    core=d>3.
    join=core & (abs(seam)<4.) if kind!='triple' else core & (abs(abs(seam)-31)<4.)
    def errors(keep):return a[keep].mean(),b[keep].mean()
    return [*errors(core),*errors(join),*errors(core&(seam>8)),len(j['screen_local_periods']),
            j['screen_local_pixels'],j['screen_preserve_pixels'],info['period_fallback']]


def run(start=2500,count=16,mode='uniform'):
    with ProcessPoolExecutor(max_workers=3) as pool:
        for kind in GROUPS:
            rows=np.asarray(list(pool.map(compare,[(kind,n,mode) for n in range(start,start+count)],chunksize=2)))
            print(kind,count,'core / seam / right 2.3 vs 2.4',rows[:,:6].mean(0).round(4).tolist(),
                  'multigrid, changed, wins, losses, prior flat',int((rows[:,6]>1).sum()),int((rows[:,7]>0).sum()),
                  (rows[:,1]<rows[:,0]).sum(),(rows[:,1]>rows[:,0]).sum(),int(rows[:,9].sum()),flush=True)

if __name__=='__main__':
    run(*[int(x) for x in sys.argv[1:3]],mode=sys.argv[3] if len(sys.argv)>3 else 'uniform')
