"""2.6 边缘反算。几何与网纹均由数值函数生成，直接比较未叠加遮罩的底图。"""
from concurrent.futures import ProcessPoolExecutor
import sys
from dataclasses import replace
import numpy as np
from PIL import Image
from test_screen_tone import api,signal,solve,engine55
GROUPS=('clean','asym','tilt','ring','rim','bright','narrow','detail','offset','natural','shadow','saturated','mixed','grain','grainshade','change')

def example(kind,n):
    if kind in ('grain','grainshade','change'):
        _,r,truth,d,ink=signal('narrow',n)
        rng=np.random.default_rng(n+851)
        if kind=='grainshade':
            truth=np.clip(truth-21.*np.exp(-.5*((d-.63)/.56)**2),0.,255.).round()
        if kind=='change':
            y,x=np.indices(d.shape)
            truth=np.where((x-100.)+.32*(y-73.)>0.,truth, np.rint(np.clip(202+(truth-187)*.48,0,255)))
        mask=engine55.cdf(d/rng.uniform(.45,.63))
        if kind!='grainshade':
            mask+=rng.uniform(.03,.078)*np.exp(-.5*((d-.84)/.57)**2)
        raw=truth*(1.-.624*mask)
        raw+=rng.normal(0.,rng.uniform(7.5,12.5),d.shape)*mask
        return Image.fromarray(np.rint(raw.clip(0.,255.)).astype('uint8')),r,truth,d,ink
    if kind not in ('asym','ring','tilt'):
        return signal(kind,n)
    _,r,truth,d,ink=signal('clean',n)
    rng=np.random.default_rng(99+n)
    u=rng.uniform
    alpha=u(.39,.70)
    r=replace(r,override=alpha if n%2 else None)
    sides=engine55.geometry(d.shape,r.rect())[0]
    m=np.ones_like(d)
    for k,x in enumerate(sides):
        outer=u(.38,.56)
        inner=u(.62,.86)
        if rng.random()<.5:outer,inner=inner,outer
        p=x-u(-.22,.22)
        if kind=='tilt':
            a=sides[k-1]
            p+=u(-.35,.35)*(2*a/(a+sides[(k+1)%4])-1.)
        width=outer+(inner-outer)*engine55.cdf(p/.34)
        y=engine55.cdf(p/width)
        if kind=='ring':
            y+=u(.035,.092)*np.exp(-.5*((p-.86)/.44)**2)
            y-=u(.012,.045)*np.exp(-.5*((p+.55)/.34)**2)
        m*=y
    im=Image.fromarray(np.rint(truth*(1.-alpha*m)).clip(0,255).astype('uint8'))
    return im,r,truth,d,ink

def evaluate(args):
    kind,n=args
    im,r,truth,d,ink=example(kind,n)
    old,i=solve(im,r,'adaptive25')
    new,j=solve(im,r,'adaptive26')
    assert i['opacity_used']==j['opacity_used']
    nominal=np.minimum.reduce(engine55.geometry(d.shape,r.rect())[0])
    outside=(nominal>=3)|(nominal<=-2.)
    assert np.array_equal(old[outside],new[outside]),(kind,n,'bounds')
    assert np.array_equal(old[ink&(old<32)],new[ink&(old<32)])
    rim=(d>=0)&(d<1.5)
    band=abs(d)<2.
    def metrics(out):
        error=out-truth
        return [abs(error[band]).mean(),abs(error[rim]).mean(),error[rim].mean(),
                np.maximum(0.,error[rim]).mean(),abs(error[rim].mean())]
    return [*metrics(old),*metrics(new),j.get('inverse_pixels',0),j.get('inverse_sides',0)]

def run(start,count,kinds):
    with ProcessPoolExecutor(max_workers=3) as pool:
        for kind in kinds or GROUPS:
            t=np.array(list(pool.map(evaluate,[(kind,n) for n in range(start,start+count)],chunksize=2)))
            gap=t[:,5]-t[:,0]
            print(kind,count,t[:,:5].mean(0).round(3).tolist(),t[:,5:10].mean(0).round(3).tolist(),
                  'active, sides, wins, losses, max rise',int((t[:,10]>0).sum()),int(t[:,11].sum()),
                  (gap<0).sum(),(gap>0).sum(),round(float(max(0.,gap.max())),3),flush=True)
if __name__=='__main__':
    run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3:])
