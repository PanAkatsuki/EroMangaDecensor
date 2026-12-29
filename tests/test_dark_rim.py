"""Synthetic regression checks for local dark rims."""
from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import clean_beta
import dark_rim
import engine55
import frame_edit
import inner_tone
import pixel_trace
import repair
import surfaces


def sample(angle=10.,kind='both',period=0.,poly=False,seed=732):
    y,x=np.indices((134,168))
    box=clean_beta.Region(84.25,67.35,69.,24.,angle,override=.47)
    sides,_,mask=engine55.geometry(y.shape,box.rect())
    d=np.minimum.reduce(sides)
    if poly:
        pts=tuple(tuple(box.point(u,v)) for u,v in ((-1,-1),(.4,-1),(1,-.74),(1,1),(-1,1)))
        box=frame_edit.inner_shape(box,pts)
        d,mask,_=inner_tone.geometry(pts,np.s_[0:y.shape[0],0:y.shape[1]])
    u=sides[-1]
    ref=230.+.085*(u-35.)
    if period:
        dots=155.+68.*np.cos(x*np.pi*2/period)*np.cos(y*np.pi*2/period)
        ref=np.where((sides[0]<6.5)&(kind=='half'),ref,dots)
    defect=np.zeros_like(d)
    if kind in ('both','half','one','gap','ink','noisy'):
        defect=21.*np.exp(-.5*((d-1.22)/.58)**2)
        if kind=='one':defect*=((u>9.)&(u<54.)&(sides[0]<3.))
        if kind=='gap':defect*=((u<=18.)|(u>=51.))
    if kind=='step':ref-=16.*(d>0.)
    if kind=='shadow':ref-=21.*np.exp(-.5*((d-1.3)/2.65)**2)
    if kind=='line':ref-=22.*np.exp(-.5*((sides[0]-1.17)/.32)**2)
    if kind=='stripe':ref-=20.*((sides[0]>=.65)&(sides[0]<1.65))
    if kind=='dots':ref-=7.*(1+np.cos(x*2*np.pi/3)*np.cos(y*2*np.pi/3))
    if kind=='specks':ref-=17.*((abs(d-1.2)<.6)&(x%5==0))
    ink=np.abs(u+.29*sides[0]-36.)<1.15
    ref[ink]=25.
    raw=(ref-defect*(~ink))*(1.-.47*mask)
    noise=np.random.default_rng(seed).normal(0.,2. if kind=='noisy' else .6,d.shape)
    a=np.rint(raw+noise).clip(0,255).astype('uint8')
    return Image.fromarray(a).convert('RGB'),box,ref,d,ink,defect


def pipeline():
    return sample()[:2]


def solve(im,box):
    image,(r,)=repair.restore(im,[box],surface=surfaces.GRID,block_type='uniform')
    return np.array(image.convert('L'),float),r

def compare(im,b,ref,d,ink,check=False):
    with patch.object(dark_rim,'refine',new=lambda raw,old,pixels,*args:pixels):
        old,baseline=solve(im,b)
    new,r=solve(im,b)
    use=old!=new
    assert int(use.sum())==r.get('dark_rim_pixels',0)
    assert not np.any(use&(ink|(d<.2)|(d>2.3)))
    assert np.all(new>=old)
    if use.any():
        loss=[np.mean(abs(v[use]-ref[use])) for v in (old,new)]
        assert loss[1]<loss[0],loss
        if check:
            t=pixel_trace.inspect(im,[b],0,block_type='uniform',surface=surfaces.GRID)
            assert t.count('dark_rim')==use.sum()==sum(t.facts['dark_counts'])
            assert np.array_equal(t.image[:,:,0],new[t.region])
            for name in ('tone_rim','balance_rim','segment','halo','fallback_edge','paper_rim'):
                if t.count(name):
                    assert not np.intersect1d(t.layers[name].indices,t.layers['dark_rim'].indices).size
    return int(use.sum())


def recovery():
    from test_contour_rim import sample as crossing
    from test_paper_rim import page
    for poly in (False,True):
        for case in ('shadow','line','clean','halo'):
            for i in (0,2,7,10):
                im,b,ref,d,ink=crossing(80,43,i*7.5,0,poly,case=case,seed=77+i)
                n=compare(im,b,ref,d,ink,check=i==7)
                assert bool(n)==(case=='halo'),(poly,case,i,n)
    for p,a in ((2.985,.2),(3.44,18.),(4.12,-21.)):
        im,b,ref,ink,d,dots=page(p,a,loss=31.)
        compare(im,b,ref,d,ink|dots,check=True)
    for case in ('single','line','clean','step','pale'):
        im,b,ref,ink,d,dots=page(3.44,18.,case)
        assert not compare(im,b,ref,d,ink|dots)
    for angle,kind,p,poly in ((10.,'both',0.,False),(10.,'both',0.,True),
                               (18.,'one',0.,False),(18.,'half',3.44,False),
                               (24.,'noisy',0.,False),(67.,'gap',0.,False)):
        im,b,ref,d,ink,_=sample(angle,kind,p,poly)
        assert compare(im,b,ref,d,ink,check=True)>0,(angle,kind,p,poly)


def controls():
    for angle in (0.,10.,24.,45.,73.,90.):
        for kind in ('clean','line','stripe','shadow','step','dots','specks'):
            im,b,*_=sample(angle,kind)
            _,r=solve(im,b)
            assert not r.get('dark_rim_pixels'),(angle,kind)
    im,b=pipeline()
    with patch.object(dark_rim,'refine',side_effect=AssertionError('wrong mode')):
        for kind,mode in [('edge','flat'),('edge',surfaces.GRID),('uniform','flat')]:
            repair.restore(im,[b],surface=mode,block_type=kind)
        repair.restore(im,[replace(b,override=0.)],surface=surfaces.GRID,block_type='uniform')
    a,_=solve(im,b)
    twice,_=repair.restore(im,[b,b],surface=surfaces.GRID,block_type='uniform')
    assert np.array_equal(a,twice.convert('L'))
    cut=replace(b,independent=True,vertices=((30.,20.),(83.,20.),(83.,108.),(30.,108.)))
    part,_=solve(im,cut)
    assert np.array_equal(part[:,30:83],a[:,30:83])
    assert np.array_equal(part[:,83:],np.asarray(im.convert('L'))[:,83:])


if __name__=='__main__':
    cv2.setNumThreads(1)
    controls()
    recovery()
    print('Local dark rim, independent edges, paper, mixed screens, clipping and ink controls OK')
