"""Narrow strip metering on synthetic paper, plus protected texture controls."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from PIL import Image

import clean_beta
import engine55
import fallback_paper
import pixel_trace
import repair
import restore_flow
import small_tone
import surfaces
from test_fallback_paper import check, mottled


def strip(w=30.,h=11.,angle=10.,noise=1.8,opacity=.48,loss=.015,paper=254.,kind='white',seed=124):
    shape=(110,120)
    box=clean_beta.Region(58.2,55.8,w,h,angle)
    sides,_,mask=engine55.geometry(shape,box.rect())
    depth=np.minimum.reduce(sides)
    t,z=sides[3],sides[0]
    ink=abs(t-.42*w-.21*z)<.92
    faint=abs(t-.78*w+.06*z)<.72
    truth=np.full(shape,paper,float)
    if kind=='mixed':
        truth[abs(t-.29*w+.25*z)<.10*w]=145.
        truth[abs(t-.70*w+.08*z)<.085*w]=65.
    if kind=='ramp':truth-=np.clip(t*.85,0.,24.)
    elif kind=='dots':truth-=7.*(1.+np.cos(t*2.*np.pi/3.)*np.cos(z*2.*np.pi/3.))
    elif kind=='shadow':truth[depth>0.]-=28.
    elif kind=='one':truth[(depth<-1.)&(z>0.)]=171.
    elif kind=='pencil':truth[faint]=237.
    truth[ink]=35.
    rng=np.random.default_rng(seed)
    raw=np.rint(truth*(1.-opacity*mask)+rng.normal(size=shape)*noise*mask).clip(0.,255.)
    region=np.s_[0:shape[0],0:shape[1]]
    report=dict(fine_pixels=0,surface_requested=surfaces.GRID,block_type_used='uniform',surface_used='flat',period_fallback=True,screen_route='flat')
    frame=restore_flow.Frame(box,raw,box.rect(),region,region,np.zeros(shape,'f'),opacity-loss,0.,None,surfaces.GRID,True,report,restore_flow.Options(True,True,True,False,100))
    return frame,truth,depth,ink


def comparisons():
    errors=[]
    counts=[]
    for angle in (-38.,15.,65.):
        f,truth,d,ink=strip(angle=angle,kind='mixed',opacity=.495)
        im=Image.fromarray(f.raw.astype('uint8')).convert('RGB')
        opts=dict(block_type='uniform',surface=surfaces.GRID)
        with patch.object(small_tone,'_narrow',lambda f,*args:f.seed):
            old,(baseline,)=repair.restore(im,[f.box],**opts)
        result,(note,)=repair.restore(im,[f.box],**opts)
        # The edge fit may refine even the default .48 starting estimate.
        assert abs(baseline['opacity_used']-.48)<.001
        assert note['narrow_tone_sides']>=2 and .48<note['opacity_used']<.495
        assert note['surface_used']=='flat' and note['fallback_white_pixels']>0
        trace=pixel_trace.inspect(im,[f.box],0,**opts)
        assert trace.report==note and np.array_equal(np.asarray(result)[trace.region],trace.image)
        assert 'narrow_meter' in trace.checks and 'fallback_tone' in trace.history
        a,b=(np.asarray(v.convert('L'),float) for v in (old,result))
        assert np.array_equal(a[d< -3.5],b[d< -3.5])
        masks=((d>1.6)&(truth>=250.),(d>1.6)&ink,(d>-.85)&(d<1.6))
        errors.append([[abs(v[q]-truth[q]).mean() for v in (a,b)] for q in masks])
        counts.append((note['narrow_tone_sides'],note['fallback_white_pixels']))
    err=np.mean(errors,axis=0)
    print('Paper, ink and edge MAE before/after',np.round(err,3),counts)
    # Inversion can shift dark values by one quantization step.
    assert err[1,1]<=err[1,0]+.25
    assert err[2,1]<err[2,0]
    assert err[0,1]<.80*err[0,0]


def controls():
    for w,h in ((29.,11.),(52.,10.),(48.,13.),(50.,9.),(37.,12.)):
        for a in (.35,.48,.62):
            for angle in (-60.,-15.,0.,20.,35.,90.):
                sample,*_=strip(w,h,angle,opacity=a,kind='mixed',
                                loss=.025*(1.-a),noise=2.8*(1.-a))
                prior=small_tone.fallback(sample)
                assert sample.seed<prior<=a, (w,h,angle,a,prior)
                assert sample.report['narrow_tone_sides']>=2
    f,*_=strip(kind='mixed',angle=15.)
    assert small_tone.fallback(f)>f.seed
    for change in (dict(uniform=False),dict(prior_samples=30),dict(grid=object()),
                   dict(mode=surfaces.DEFAULT),dict(weak_grid=object()),
                   dict(box=replace(f.box,override=0.)),dict(box=replace(f.box,override=.6)),
                   dict(box=replace(f.box,estimate=.47))):
        test=replace(f,report={'period_fallback':True},**change)
        assert small_tone.fallback(test)==test.seed and 'narrow_tone' not in test.report
    for kind in ('one','dots','ramp','shadow','white'):
        for angle in (-38.,0.,15.,65.):
            test,*_=strip(kind=kind,angle=angle)
            assert small_tone.fallback(test)==test.seed, (kind,angle)

    improved=0
    for kind in ('noise','pencil','curve','dots','hatch','smooth','fade'):
        for angle in (-75.,0.,49.):
            args=mottled(angle,35.,13.,kind=kind)
            src,mask,box,contour,depth,truth,ink,marks=args
            old,_=check(args)
            out=fallback_paper.refine(src,src,mask,contour,box.rect(),.48,None,
                                      {'narrow_tone':True})
            changed=old!=out
            assert not changed[ink|marks|(depth<0.)].any(), (kind,angle)
            if kind in ('smooth','fade'):
                assert not changed.any()
            improved+=int(changed.sum())
            assert abs(out-truth).sum()<=abs(old-truth).sum()+1.e-5
    assert improved>0
    print('Narrow box controls and trace OK')


if __name__=='__main__':
    comparisons()
    controls()
