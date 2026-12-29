"""用合成纸面、网纹、亮度梯度和线稿验证白区修正及旧版对照。"""
import numpy as np, cv2
from PIL import Image
from dataclasses import replace
import engine55
from test_adaptive_screen import solve, fixture
import surfaces, polyshape, repair
cv2.setNumThreads(1)
def make(p=3.44,level=255.,noise=1.1,drop=6.,angle=12.,code='paper',alpha=.525,seed=1902,edge=False):
    _,r,_,d,_=fixture(p,alpha=alpha,angle=angle)
    y,x=np.indices(d.shape)
    w=np.cos(2*np.pi*x/p)*np.cos(2*np.pi*y/p)
    blank=abs(x-108.)<34.
    line=abs(x-107.-.13*(y-90))<.92
    if code=='plain':blank=np.ones_like(blank)
    ref=np.where(blank,level,184.+40.*w)
    if code=='ramp':ref=np.where(blank,level-0.16*(y-25),ref)
    if code=='shade':ref=np.where(blank,level-8*np.exp(-((y-85)/19.)**2),ref)
    if code=='dots':ref=np.where(blank,level-5.+5.*w,ref)
    if code=='faint':ref[np.logical_and(blank,line)]=level-15.
    if code=='band':ref[blank & (abs(y-88)<9)]=level-25.
    if code=='ink':ref[blank&line]=35.
    if code=='isolated':ref=np.where(blank&(d<2.),200.,ref)
    ref=np.rint(ref.clip(0,255))
    cov=engine55.geometry(d.shape,r.rect())[2]
    trans=1.-alpha*cov
    if edge:
        deep=engine55.cdf(np.clip((d-1.6)/.535,-6,6))
        trans-=(.82-alpha)*(cov-deep)
    n=np.random.default_rng(seed).normal(size=ref.shape)
    raw=ref*trans-drop*cov*(1.-alpha)+n*(.5+cov*(noise-.5))
    im=Image.fromarray(np.rint(raw.clip(0,255)).astype('uint8'))
    return im,r,ref,d,blank,line


def compare(**kw):
    im,r,ref,d,blank,line=make(**kw)
    kind='edge' if kw.get('edge') else 'uniform'
    old,m=solve(im,r,surfaces.V13,kind)
    new,n=solve(im,r,surfaces.V14,kind)
    assert n['opacity_used']==m['opacity_used']==r.override
    assert n['period_px']==m['period_px']
    assert np.all(new>=old) and np.max(new-old)<=12
    assert np.array_equal(old[d < -1.7],new[d < -1.7])
    assert np.array_equal(old[~blank],new[~blank])
    if kw.get('code') in ('faint','ink'):
        assert np.array_equal(old[line],new[line])
    if kw.get('drop')==0. or kw.get('code') in ('dots','isolated'):
        assert np.array_equal(old,new) and not n['white_pixels'],kw
        return
    assert n['white_regions'] and n['white_samples']>=10 and n['white_pixels']>0,kw
    interior=blank & (d>4) & ~line
    errors=[abs(t-ref)[interior].mean() for t in (old,new)]
    assert errors[1]<errors[0]*.66,(kw,errors)
    print('paper MAE',kw,*np.round(errors,3),flush=True)


def compare_frames():
    im,r,ref,d,blank,line=make()
    box=replace(r,surface_override='flat',independent=True,
                vertices=((44.,40.),(172.,40.),(172.,137.),(44.,137.)))
    previous,current=(repair.restore(im,[replace(box,surface_override=None)],block_type='uniform',surface=mode) for mode in (surfaces.V13,surfaces.V14))
    assert previous[1][0]['surface_requested']==surfaces.V13
    assert current[1][0]['surface_requested']==surfaces.V14
    a,b=np.asarray(previous[0]),np.asarray(current[0])
    assert not np.array_equal(a,b)
    inside=polyshape.raster(box.outline(),np.s_[0:im.height,0:im.width])
    assert np.array_equal(a[~inside],b[~inside])
    expected,_=repair.restore(im,[replace(box,surface_override=None)],block_type='uniform',surface=surfaces.V14)
    assert np.array_equal(b,np.asarray(expected))
    flat=repair.restore(im,[box],block_type='uniform',surface=surfaces.V14)[0]
    assert np.array_equal(flat,repair.restore(im,[box],block_type='uniform',surface=surfaces.V13)[0])
    for box in (replace(r,override=0.),replace(r,h=8.)):
        assert np.array_equal(solve(im,box,surfaces.V14)[0],solve(im,box,surfaces.V13)[0])
    assert surfaces.current(surfaces.V14)==surfaces.GRID and surfaces.current('flat')=='flat'


if __name__=='__main__':
    with np.errstate(invalid='raise',divide='raise'):
        for pitch in (2.978,3.443,4.,5.35):
            for edge in (False,True):
                compare(p=pitch,edge=edge)
        for level in (245.,251.):
            compare(level=level)
        for scene in ('paper','faint','dots','ink','isolated','ramp','shade','plain'):
            compare(code=scene,drop=0.)
        for scene in ('ink','faint','plain','isolated','dots'):
            compare(code=scene)
        compare_frames()
        print('v1.4 white level, texture, shadows, ink, opacity, fallback, clipping and legacy comparisons OK',flush=True)
