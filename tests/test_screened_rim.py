"""高对比度网点的分段参考。全部由几何灰阶信号生成。"""
from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import clean_beta as api
import engine55
import segment_rim
import surfaces
from test_adaptive_screen import solve


def sample(angle=2., period=3.44, seed=20, case='dark', twist=0.):
    rng=np.random.default_rng(seed)
    box=api.Region(93.,79.,107.,28.,angle,override=.46)
    y,x=np.indices((158,186))
    c,s=np.cos(twist),np.sin(twist)
    p=(x*c+y*s)/period+rng.random()
    q=(y*c-x*s)/period+rng.random()
    tone=rng.uniform(150,180)+4.*np.sin(x/44.)
    carrier=np.cos(2*np.pi*p)*np.cos(2*np.pi*q)
    ref=tone+144.*carrier
    sides,_,mask=engine55.geometry(x.shape,box.rect())
    d=np.minimum.reduce(sides)
    z=sides[2]
    ink=abs(x+.28*y-106)<1.25
    bump=np.exp(-.5*((z-.73)/.72)**2)
    if case=='line':
        ref-=47.*np.exp(-.5*((z-.42)/.35)**2)
    if case=='shadow':
        ref-=20.*bump
    if case=='step':
        ref-=26.*(z>0.)
    ref=np.rint(np.clip(ref,0.,255.))
    ref[ink]=13.
    signal=ref.copy()
    if case=='dark':
        signal-=bump*np.clip(2.*(204.-ref),0.,58.)*(~ink)
    if case=='loss':
        signal*=1.-.22*bump*(~ink)
    raw=signal*(1.-box.override*mask)+rng.normal(0.,1.65,ref.shape)
    im=Image.fromarray(np.rint(raw).clip(0,255).astype('uint8'))
    band=(z>=0.)&(z<2.)&(d==z)&~ink
    return im,box,ref,band,d,ink


CASES=((0.,3.44),(13.,3.),(-27.,3.59),(50.,4.13),(-69.,3.26),(31.,4.47))


def compare():
    errors=[]
    for i,(a,p) in enumerate(CASES):
        for case in ('dark','loss','clean','line','step','shadow'):
            im,r,ref,band,d,ink=sample(a,p,491+i,case)
            with patch.object(segment_rim,'_screen_estimate',return_value=None):
                old,_=solve(im,r,surfaces.GRID)
            new,info=solve(im,r,surfaces.GRID)
            changed=old!=new
            assert not changed[ink|(d< -1.45)|(d>=3.)].any()
            assert np.all(new>=old)
            if case not in ('dark','loss'):
                assert not changed.any(),(a,p,case,changed.sum())
                continue
            values=[np.abs(x-ref)[band].mean() for x in (old,new)]
            assert values[1]<=values[0]+1.e-6,(a,case,values)
            if case=='dark':
                errors.append(values)
                print('Screened band',a,p,np.round(values,3),flush=True)
    assert np.mean(errors,axis=0)[1]<.8*np.mean(errors,axis=0)[0]


def routes():
    im,r,ref,band,d,ink=sample(0.,3.44,491)
    grid=surfaces.GRID
    with patch.object(segment_rim,'_screen_estimate',side_effect=AssertionError('wrong mode')):
        for typ,mode in [('uniform','flat'),('edge','flat'),('edge',grid),('uniform',surfaces.V16)]:
            solve(im,r,mode,typ)
        solve(im,replace(r,override=0.),grid)
    _,report=solve(im,r,grid)
    assert report['segment_pixels']>0
    clipped=replace(r,independent=True,vertices=((0.,0.),(90.,0.),(90.,158.),(0.,158.)))
    out,_=solve(im,clipped,grid)
    # 外框裁剪也会改变上游网点滤波的有效范围。以同一外框关闭新增估计作对照。
    with patch.object(segment_rim,'_screen_estimate',return_value=None):
        baseline,_=solve(im,clipped,grid)
    changed=out!=baseline
    assert changed[band].any() and not changed[ink|(d< -1.45)|(d>=3.)].any()
    assert np.array_equal(out[:,90:],np.asarray(im)[:,90:])
    q=tuple(tuple(r.point(a,b)) for a,b in ((-1,-1),(-.5,-.76),(1,-1),(1,1),(-1,1)))
    poly=replace(r,inner_vertices=q,independent=True)
    with patch.object(segment_rim,'_screen_estimate',return_value=None):
        before,_=solve(im,poly,grid)
    result,_=solve(im,poly,grid)
    assert np.any(result[band]!=before[band])
    assert np.array_equal(result,solve(im,replace(poly,inner_vertices=q[::-1]),grid)[0])


if __name__=='__main__':
    cv2.setNumThreads(1)
    with np.errstate(invalid='raise',divide='raise'):
        compare()
        routes()
    print('Residual stability, dense screens, masks and route isolation OK',flush=True)
