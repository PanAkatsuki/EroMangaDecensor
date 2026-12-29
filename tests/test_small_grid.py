"""Adaptive small screen detection with local and independent phase controls."""
from unittest.mock import patch
import numpy as np
import cv2
from PIL import Image

import clean_beta
import engine55
import small_grid
import pixel_trace
import repair
import surfaces
from test_page_screen import solve


def sample(period=2.98,angle=26.,kind='both',noise=3.,manual=True,short=7.7,length=12.,seed=18,width=7.5,amp=36.):
    y,x=np.indices((132,142))
    b=clean_beta.Region(71.,66.,length,short,angle,override=.47 if manual else None)
    axes,_,cover=engine55.geometry(x.shape,b.rect())
    depth=np.minimum.reduce(axes)
    u,v=(axes[3],axes[0]) if length>=short else (axes[0],axes[3])
    t,s=x*2.*np.pi/period+.25,y*2.*np.pi/period-.44
    ink=amp*np.cos(t)*np.cos(s)
    truth=195.+ink
    if kind=='flat':truth[depth>0.]=195.
    if kind=='half':truth[(depth>0.)&(u>length/2.)]=195.
    if kind=='reverse':truth[depth>0.]=195.-ink[depth>0.]
    if kind=='line':truth[depth>0.]=195.+22.*np.cos((t+s)[depth>0.])
    if kind=='no_rim':truth[depth<=0.]=195.
    if kind=='noise':truth[:]=195.
    if kind=='stroke':truth[abs(u-length/2.)<1.1]=24.

    # Other artwork occupies most of the normal 48 px windows.
    truth=np.where(depth < -width,np.where((x+2*y)%19<3,55.,235.),truth)
    rng=np.random.default_rng(seed)
    raw=truth*(1.-.47*cover)+rng.normal(size=depth.shape)*(.65+noise*cover)
    im=Image.fromarray(np.rint(raw.clip(0.,255.)).astype('uint8')).convert('RGB')
    return im,b,depth,truth


def pipeline():
    return sample()[:2]


def compare(case):
    im,b,d,truth=case
    with patch.object(small_grid,'eligible',return_value=False):
        old,(prev,)=solve(im,(b,))
    current,(report,)=solve(im,(b,))
    assert report['opacity_used']==prev['opacity_used']
    assert np.array_equal(old[d<=1.],current[d<=1.])
    return old,current,prev,report


def accuracy():
    errors=[]
    for p in (2.48,2.98,3.44):
        for a in (0.,26.,45.,72.):
            case=sample(p,a)
            old,new,prev,r=compare(case)
            im,b,d,truth=case
            assert prev['surface_used']=='flat' and prev['period_fallback']
            assert r['surface_used']==surfaces.GRID and not r['period_fallback']
            assert r['small_grid_votes']>=3 and r['phase_pixels']>0
            assert abs(r['period_px']-p)<.025
            assert np.sum(old!=new)==r['phase_pixels']
            err=[np.mean(abs(pic[d>1.3]-truth[d>1.3])) for pic in (old,new)]
            assert err[1]<.8*err[0],(p,a,err)
            errors.append(err)
    print('12 small boxes, interior MAE before and after',np.mean(errors,axis=0).round(4))


def controls():
    for p in (2.48,2.98,3.44):
        for angle in (0.,26.,45.,72.):
            for kind in ('flat','reverse','line','half','noise','no_rim','stroke'):
                old,out,prev,r=compare(sample(p,angle,kind))
                assert np.array_equal(old,out) and r==prev,(p,angle,kind)
            old,out,_,r=compare(sample(p,angle,noise=0.))
            assert r.get('small_grid_votes') and r['phase_pixels']==0 and np.array_equal(old,out)
    print('84 rejection cases and 12 clean screens OK')
    im,b=pipeline()
    with patch.object(small_grid,'verify',side_effect=AssertionError):
        for kind,surface in (('uniform','flat'),('edge',surfaces.GRID)):
            repair.restore(im,[b],surface=surface,block_type=kind)
        # An established primary or a full-size frame keeps its existing path.
        big=sample(short=20.,length=40.)
        solve(big[0],(big[1],))
        dense=sample(short=11.,length=11.,width=80.)
        _,(r,)=solve(dense[0],(dense[1],))
        assert not r['period_fallback']


def diagnostics():
    import ui_locale,halftone_steps
    scales=set()
    for w,h in ((10.,10.),(11.,11.),(12.,12.),(9.,12.),(12.,9.)):
        im,b,*_=sample(short=h,length=w)
        t=pixel_trace.inspect(im,[b],0,block_type='uniform',surface=surfaces.GRID)
        assert not t.facts['small_peer']
        scales.add(tuple(n for n,_,_ in t.facts['small_windows']))
        trial=t.facts['trials'][-1]
        assert trial['small_grid'] and trial['accepted'] and trial['split_ok']
        assert trial['required']<=trial['inner'] and trial['deep_required']<=trial['deep']
        assert t.count('verify')==t.report['phase_pixels']>0
        before,after=t.pair('verify')
        assert np.all(before[~t.owned]==after[~t.owned])
        for lang in ('en','zh','ja'):
            with patch.object(ui_locale,'LANG',lang):
                assert all(halftone_steps.details(t,'verify'))
                assert all(halftone_steps.details(t,'texture'))
    assert len(scales)>=3
    print('Adaptive windows, square boxes, three languages and pixel ownership OK')


def checks():
    cv2.setNumThreads(1)
    accuracy()
    diagnostics()
    controls()


if __name__=='__main__':
    checks()
