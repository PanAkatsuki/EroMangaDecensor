"""Synthetic paper, ink, small defects and no-screen fallback controls."""
from unittest.mock import patch
import cv2
import numpy as np
from PIL import Image

import clean_beta
import engine55
import fallback_paper
import repair
import surfaces
from rim_geometry import Contour


def sample(angle=-75.,width=33.,height=13.3,kind='mixed',seed=831):
    shape = (138,166)
    y,x = np.indices(shape)
    box = clean_beta.Region(82.4,69.1,width,height,angle,override=.48)
    bar = box.rect()
    sides,_,mask = engine55.geometry(shape,bar)
    depth = np.minimum.reduce(sides)
    t,z = sides[3],sides[0]
    truth = np.full(shape,255.,float)
    ink = (abs(t-.22*width+.07*z)<.92)
    if kind=='dots':
        truth -= 6.*(1.+np.cos(x*2.*np.pi/3.)*np.cos(y*2.*np.pi/3.))
    if kind=='faint':
        truth[abs(t-.5*width-.23*z)<.74] = 238.
    if kind=='stroke':
        truth -= 17.*np.exp(-.5*((z-1.)/.32)**2)
    if kind=='wide':
        truth -= 14.*np.exp(-.5*((z-1.)/2.6)**2)
    if kind=='step':
        truth -= 12.*(z>0.)
    if kind=='ramp':
        truth -= np.clip(t*.27,0.,22.)
    if kind=='gray':
        truth[:]=236.
    if kind=='isolated':
        truth[depth<0.] = 190.
    truth[ink]=30.
    rng=np.random.default_rng(seed)
    src=truth.copy()
    if kind in ('mixed','paper','isolated','gray'):
        src -= mask*(4.5+rng.normal(size=shape)*1.75)
    if kind in ('mixed','rim'):
        src -= 12.*np.exp(-.5*((z-.7)/.72)**2)*((t>width*.35)&(t<.95*width))
    target = (t-.6*width)**2+(z-.5*height)**2
    py,px = np.unravel_index(target.argmin(),shape)
    spots=np.zeros(shape,bool)
    if kind in ('mixed','speck','isolated','gray'):
        spots[py,px]=True
        if height>=11:
            sy,sx=np.unravel_index(((t-.84*width)**2+(z-.5*height)**2).argmin(),shape)
            spots[sy:sy+2,sx]=True
        src[spots] -= 13.
    src[ink]=truth[ink]
    contour=Contour(shape,np.s_[:,:],bar,None)
    return src.clip(0.,255.),mask,box,contour,depth,truth,ink,spots


def check(inputs,limit=None):
    src,mask,box,contour,*_=inputs
    info={}
    result=fallback_paper.refine(src,src,mask,contour,box.rect(),.48,limit,info)
    return result,info

def mottled(angle=-75.,width=33.,height=13.3,seed=101,kind='noise'):
    args = sample(angle,width,height,'clean')
    src,mask,box,contour,depth,truth,ink,spots=args
    d,_,_,t = engine55.geometry(src.shape,box.rect())[0]
    y,x=np.indices(src.shape)
    rng=np.random.default_rng(seed)
    noise=rng.normal(0.,7.,src.shape)
    # Retain neighboring clipped whites while making loose groups of low pixels.
    grain=np.clip(noise+cv2.blur(noise,(3,3)),0.,19.)
    shade = (t>.3*width)&(t<.9*width)
    if kind=='pencil':
        spots[:]=abs(t-.59*width-.15*d)<.8
        truth[spots]=245.
    if kind=='dots':
        spots[::4,::4]=True
        truth[spots]=237.+rng.normal(0.,1.,spots.sum())
    if kind=='curve':
        spots[:]=abs(t-.55*width-.065*(d-.5*height)**2)<.85
        truth[spots]=243.
    if kind=='hatch':
        spots[:]=(np.mod(x+2*y,7)<1.)
        truth[spots]=241.+rng.normal(0.,1.,spots.sum())
    if kind=='fade':
        truth -= np.clip(.92*t,0.,11.)
        grain*=0.
    if kind=='smooth':
        truth -= np.clip((t-.32*width)*2.,0.,14.)*shade
        grain*=0.
    if kind=='noise':
        ink |= abs(t-.85*width+.13*d)<.95
    truth[ink]=30.
    src[:]=truth-grain*mask
    src[ink|spots]=truth[ink|spots]
    return args


def mottle_controls():
    errors=[]
    for angle in (-75.,0.,14.,49.,90.,-45.):
        for h,w in ((13.3,33.),(21.,53.),(9.,45.)):
            for kind in ('noise','pencil','curve','dots','hatch','smooth','fade'):
                args=mottled(angle,w,h,kind=kind)
                src,mask,box,contour,depth,truth,ink,marks=args
                with patch.object(fallback_paper,'_mottle',
                                  side_effect=lambda a,*args:np.zeros_like(a)):
                    baseline,_=check(args)
                out,report=check(args)
                changed=(out!=baseline)
                assert not changed[ink|marks|(mask<=0.)].any(),(kind,angle,h)
                if kind in ('smooth','fade'):
                    assert not changed.any()
                if kind=='noise':
                    q=(depth>=1.)&~ink
                    errors.append([abs(a[q]-truth[q]).mean() for a in (baseline,out)])
                    assert errors[-1][1]<errors[-1][0]
                    assert report.get('fallback_white_pixels',0)>0
    a,b=np.mean(errors,axis=0)
    print('Mottled paper',len(errors),'MAE',np.round([a,b],3))
    assert b<.55*a

    # The same controls apply to connected patches and isolated specks.
    args=mottled()
    src,mask,box,contour,*_=args
    limit=np.ones_like(src)
    limit[:,82:]=0.
    out,report=check(args,limit)
    assert report.get('fallback_white_pixels',0)>0
    assert np.array_equal(out[limit==0],src[limit==0])
    before=src.copy()
    before[:,82:]-=2.
    out=fallback_paper.refine(before,src,mask,contour,box.rect(),.48,None,{})
    assert np.array_equal(out[:,82:],src[:,82:])

    # A previous pass can manufacture a white peak next to every gray dot.
    # Such a pattern is not independent evidence of mottled white paper.
    before=src.copy()
    before[(src>=253.)&(mask>0.)]-=7.
    def apply():
        return fallback_paper.refine(before,src,mask,contour,box.rect(),.48,None,{})
    with patch.object(fallback_paper,'_mottle',side_effect=lambda a,*args:np.zeros_like(a)):
        baseline=apply()
    assert np.array_equal(apply(),baseline)


def mottle_integrated():
    for angle in (-75.,0.,42.):
        im,box,truth,ink,_,d=page(kind='mottled',angle=angle)
        def run():
            out,stats=repair.restore(im,[box],surface=surfaces.GRID,block_type='uniform')
            return np.array(out.convert('L'),float),stats[0]
        with patch.object(fallback_paper,'_mottle',side_effect=lambda a,*args:np.zeros_like(a)):
            baseline,old=run()
        new,report=run()
        assert report['surface_used']==old['surface_used']=='flat'
        assert report['fallback_white_pixels']>old.get('fallback_white_pixels',0)
        assert np.array_equal(new[ink],baseline[ink])
        q=(d>=1.)&~ink
        assert abs(new[q]-truth[q]).mean()<.8*abs(baseline[q]-truth[q]).mean()


def page(**kw):
    if kw.get("kind")=="mottled":
        kw.pop("kind")
        src,mask,box,contour,depth,truth,ink,spots=mottled(**kw)
    else:
        src,mask,box,contour,depth,truth,ink,spots=sample(**kw)
    raw=np.rint(src*(1.-box.override*mask)).astype('uint8')
    return Image.fromarray(raw).convert('RGB'),box,truth,ink,spots,depth


def pipeline(**kw):
    im,box,truth,ink,spots,d=page(**kw)
    def run():
        out,stats=repair.restore(im,[box],surface=surfaces.GRID,block_type='uniform')
        return np.array(out.convert('L'),float),stats[0]
    with patch.object(fallback_paper,'refine',side_effect=lambda before,pixels,*args:pixels):
        baseline,old=run()
    new,report=run()
    return baseline,new,old,report,(im,box,truth,ink,spots,d)


def controls():
    errors=[]
    spotted=[]
    checked=0
    for angle in (-75.,0.,29.,79.,90.,-36.,5.,12.):
        for h,w in ((13.3,33.),(9.,48.),(20.,61.)):
            for kind in ('mixed','paper','speck','rim','clean','dots','faint','stroke',
                         'step','ramp','wide','gray','isolated','lattice','pencil','slope'):
                args=sample(angle,w,h,'paper' if kind=='pencil' else kind)
                src,mask,box,contour,depth,truth,ink,spots=args
                if kind in ('pencil','lattice','slope'):
                    d,_,_,t=engine55.geometry(src.shape,box.rect())[0]
                    if kind=='pencil':
                        pencil=abs(t-.6*w-.18*d)<.86
                        src[pencil]-=10.
                    elif kind=='lattice':
                        src[1::4,1::4]-=17.
                    else:
                        src-=np.clip(.55*d,0.,8.)
                out,report=check(args)
                changed=out!=src
                assert not changed[ink|(mask<=0.)].any()
                assert np.all(out>=src) and np.all(out-src<=17.001)
                assert int(changed.sum())==sum(report.get('fallback_'+k+'_pixels',0)
                                             for k in ('edge','white','speck'))
                if kind=='pencil':
                    assert not changed[pencil].any(),(angle,h)
                elif kind in ('mixed','paper','speck','rim'):
                    q=(mask>0.)&~ink
                    err=[abs(a[q]-truth[q]).mean() for a in (src,out)]
                    assert err[1]<=err[0]
                    if kind=='mixed':
                        errors.append(err)
                        spotted.append([abs(a[spots]-truth[spots]).mean() for a in (src,out)])
                else:
                    assert not changed.any(),(kind,angle,h,report)
                    checked+=1
    for label,pairs in [('Mixed',errors),('Spots',spotted)]:
        a,b=np.mean(pairs,axis=0)
        print(label,len(pairs),'MAE',np.round([a,b],3))
        assert b<.55*a
    print('Unchanged controls',checked)


def clipping():
    args=sample()
    src,mask,box,contour,depth,truth,ink,spots=args
    limit=np.ones(src.shape)
    limit[:,82:]=0.
    out,report=check(args,limit)
    assert report.get('fallback_pixels',0)>0
    assert np.array_equal(out[limit==0],src[limit==0])
    # A prior correction is never counted or added twice.
    old=src.copy()
    old[:,82:]=src[:,82:]-2.
    applied=fallback_paper.refine(old,src,mask,contour,box.rect(),.48,None,{})
    assert np.array_equal(applied[:,82:],src[:,82:])


def integrated():
    for angle in (-75.,0.,42.):
        for kind in ('mixed','speck','clean','dots','stroke','wide'):
            old,new,previous,r,(im,box,truth,ink,spots,d)=pipeline(kind=kind,angle=angle)
            assert r['opacity_used']==previous['opacity_used']
            assert r['period_px']==previous['period_px']
            assert np.array_equal(new[ink],old[ink])
            if kind in ('mixed','speck'):
                assert r['surface_used']=='flat' and r.get('fallback_speck_pixels')
                assert np.mean(abs(new[spots]-truth[spots]))<np.mean(abs(old[spots]-truth[spots]))
            else:
                assert np.array_equal(old,new)
    from test_local_band import page as screened
    with patch.object(fallback_paper,'refine',side_effect=AssertionError('unexpected fallback')):
        for kind,mode in [('uniform','flat'),('edge','flat'),('edge',surfaces.GRID)]:
            repair.restore(im,[box],surface=mode,block_type=kind)
        im,box,*_=screened()
        repair.restore(im,[box],surface=surfaces.GRID,block_type='uniform')


if __name__=='__main__':
    cv2.setNumThreads(1)
    mottle_controls()
    mottle_integrated()
    clipping()
    controls()
    integrated()
    print('Paper fallback, clipping, strokes and isolated spots OK')
