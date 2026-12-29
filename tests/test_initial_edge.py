"""初始边缘反算测试。只用带已知原稿的程序化灰阶样本。"""
from dataclasses import replace
from unittest.mock import patch
import cv2
import numpy as np
from PIL import Image

import clean_beta as api
import engine55
import initial_edge
import surfaces
from test_adaptive_screen import solve


def sample(i,case='rim'):
    rng=np.random.default_rng(4621+i)
    p=rng.uniform(2.9,4.5)
    a=rng.uniform(-76.,76.) if i%4 else 0.
    r=api.Region(101.+rng.random(),79.+rng.random(),rng.uniform(85.,144.),
                 rng.uniform(19.,34.),a,override=rng.uniform(.39,.62))
    y,x=np.indices((160,204))
    twist=rng.uniform(-.15,.15)
    u=(x*np.cos(twist)+y*np.sin(twist))/p+rng.random()
    v=(y*np.cos(twist)-x*np.sin(twist))/p+rng.random()
    carrier=np.cos(2*np.pi*u)*np.cos(2*np.pi*v)
    tone=173.+7.*np.sin(x/61.)+5.*np.cos(y/41.)
    d=np.minimum.reduce(engine55.geometry(x.shape,r.rect())[0])
    z=d-rng.uniform(-.13,.16)
    mask=engine55.cdf(z/rng.uniform(.32,.54))
    shoulder=np.exp(-.5*((z-rng.uniform(.54,1.09))/rng.uniform(.42,.69))**2)
    ink=abs(x-.26*y-75.)<1.05
    # 在透明层混合后再截断，模拟高反差网纹的亮部超限。
    amplitude=rng.uniform(.31,.52)
    latent=tone+178.*carrier
    if case=='shadow':
        latent-=22.*shoulder
    elif case=='line':
        latent-=52.*np.exp(-.5*((z-.5)/.34)**2)
    elif case=='step':
        latent-=27.*(z>0.)
    elif case=='plateau':
        latent=np.clip(latent,0.,255.)
        latent+=mask*amplitude*(latent-tone)
    elif case=='rim':
        mask+=rng.uniform(.12,.21)*shoulder-.083*np.exp(-.5*((z+.87)/.49)**2)
    latent[ink]=13.
    truth=np.rint(np.clip(latent,0.,255.))
    raw=np.rint(latent*(1.-r.override*mask)+rng.normal(0.,1.2,d.shape)).clip(0.,255.)
    return Image.fromarray(raw.astype('uint8')),r,truth,d,ink


def compare():
    hits=0
    for case in ('rim','shadow','line','step','normal','plateau'):
        for idx in (1,2,3,4,8):
            im,r,ref,d,ink=sample(idx,case)
            with patch.object(initial_edge,'calibrate',side_effect=lambda raw,mask,inv,*args:inv):
                before,old=solve(im,r,surfaces.GRID)
            after,info=solve(im,r,surfaces.GRID)
            changed=after!=before
            assert old['opacity_used']==info['opacity_used']
            assert old['edge_fit_px']==info['edge_fit_px']
            assert not changed[(d<=-1.5)|(d>=3.3)|ink].any()
            assert np.all(after>=before)
            if case!='rim':
                assert not changed.any(),(case,idx)
            elif changed.any():
                mid=(d>=0.)&(d<2.)&~ink
                err=[abs(pic-ref)[mid].mean() for pic in (before,after)]
                assert err[1]<err[0],(idx,err)
                assert info['initial_edge_pixels']>=info['initial_edge_selected']>0
                hits+=1
    assert hits>=2
    print('Known shoulder cases improved',hits,flush=True)


def routes():
    im,r,*_=sample(1)
    with patch.object(initial_edge,'calibrate',side_effect=AssertionError('unexpected route')):
        for kind,mode in [('uniform','flat'),('edge','flat'),('edge',surfaces.GRID),('uniform',surfaces.V16)]:
            solve(im,r,mode,kind)
        solve(im,replace(r,override=0.),surfaces.GRID)
        q=tuple(tuple(r.point(a,b)) for a,b in ((-1,-1),(0,-.68),(1,-1),(1,1),(-1,1)))
        for kind,mode in [("uniform","flat"),("edge","flat"),("edge",surfaces.GRID)]:
            solve(im,replace(r,independent=True,inner_vertices=q),mode,kind)
    cropped=replace(r,independent=True,vertices=((0.,0.),(102.,0.),(102.,160.),(0.,160.)))
    out,_=solve(im,cropped,surfaces.GRID)
    assert np.array_equal(out[:,102:],np.asarray(im)[:,102:])


if __name__=='__main__':
    cv2.setNumThreads(1)
    with np.errstate(invalid='raise',divide='raise'):
        compare()
        routes()
    print('Initial transmission, ink, clipping and routes OK',flush=True)
