"""Synthetic coverage profiles only. No external pages or saved annotations."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from PIL import Image

import clean_beta
import engine55
import halftone_steps
import pixel_trace
import repair
import soft_rim
import surfaces


def sample(angle=6., width=.94, noise=2., shift=.13, interrupted=False, seed=521):
    box=clean_beta.Region(89.27,84.36,84.4,24.4,angle,override=.478,independent=False)
    sides,_,_=engine55.geometry((174,188),box.rect())
    d=np.minimum.reduce(sides)
    t,u=sides[0],sides[3]
    base=206.+.12*u+.11*t
    if interrupted:
        # White highlight at the left, a broken backing and a crossing stroke.
        base=np.where(u<9.,255.,base)
        base=np.where((u>2.25)&(u<6.)&(t>1.)&(t<23.),135.,base)
    ink=(abs(u-26.+.23*t)<1.)|((abs(t-16.)<.95)&(u<6.))
    base[ink]=12.
    mask=np.prod([engine55.cdf((z-shift)/w) for z,w in zip(sides,np.broadcast_to(width,(4,)))],axis=0)
    rng=np.random.default_rng(seed)
    raw=base*(1.-box.override*mask)+rng.normal(0.,noise,d.shape)
    im=Image.fromarray(np.clip(np.rint(raw),0,255).astype('uint8'))
    return im,box,base,d,ink


def run(im,b,**opts):
    settings=dict(block_type='uniform',surface=surfaces.GRID)
    settings.update(opts)
    result,(report,)=repair.restore(im,[b],**settings)
    return np.asarray(result.convert('L'),dtype=float), report


def disabled(frame,block,pixels,contour):
    return pixels


def test_edges():
    errors=[]
    for interrupted in (False,True):
        for angle in (0.,6.,17.,37.,45.,72.,90.,-26.):
            im,box,truth,d,ink=sample(angle,interrupted=interrupted)
            with patch.object(soft_rim,'refine',disabled):
                before,_=run(im,box)
            after,report=run(im,box)
            assert all(report['soft_rim_counts'])
            assert report['soft_rim_borrowed']==int(interrupted)
            assert np.array_equal(before[ink],after[ink])
            assert np.array_equal(before[d< -1.7],after[d< -1.7])
            edge=(abs(d)<2.4)&~ink
            pair=[abs(out[edge]-truth[edge]).mean() for out in (before,after)]
            assert pair[1]<.70*pair[0],(angle,interrupted,pair)
            errors.append(pair)
    print('Edge MAE on 16 synthetic cases',np.mean(errors,axis=0))


def test_limits():
    # The other sides may disagree or have an already-correct profile.
    for width in (.535,.655,(.95,.535,.535,.535)):
        for angle in (0.,6.,45.):
            im,box,*_=sample(angle,width=width,shift=0.)
            with patch.object(soft_rim,'refine',disabled):
                before,_=run(im,box)
            after,r=run(im,box)
            assert not r.get('soft_rim_pixels') and np.array_equal(before,after)
    im,box,*_=sample(width=(.95,.535,.95,.535),shift=0.)
    _,report=run(im,box)
    assert [bool(n) for n in report['soft_rim_counts']]==[True,False,True,False]
    with patch.object(soft_rim,'refine',side_effect=AssertionError('wrong route')):
        run(im,box,surface='flat')
        run(im,box,block_type='edge')
        run(im,replace(box,override=0.))


def test_preview():
    import annotations
    im,box,*_=sample(interrupted=True)
    doc=annotations.snapshot(clean_beta,im,[box],(),'0'*64)
    (box,),_=annotations.decode(clean_beta,doc,im,'0'*64)
    trace=pixel_trace.inspect(im,[box],0,block_type='uniform',surface=surfaces.GRID)
    assert 'initial' in trace.ran['rim']
    assert trace.count('initial')==sum(trace.report['soft_rim_counts'])>0
    assert all(halftone_steps.details(trace,'initial'))
    final,_=run(im,box)
    assert np.array_equal(trace.image[:,:,0],final[trace.region])


def mixed(angle,gap,short_blur,partial_blur):
    b=clean_beta.Region(89.27,84.36,120.,24.,angle,override=.478,independent=False)
    sides,_,_=engine55.geometry((174,188),b.rect())
    t,u=sides[0],sides[3]
    base=202.+.08*u
    # Interrupt the reference on one short edge with a step in background.
    base[(abs(t-12.)<gap)&(u>114.)&(u<118.)]=110.
    ink=(abs(u-33.)<1.)
    base[ink]=15.
    widths=[.96,.96 if short_blur else .535,np.where(u<34.,.94,.535) if partial_blur else .535,.535]
    mask=np.prod([engine55.cdf(d/w) for d,w in zip(sides,widths)],axis=0)
    raw=base*(1.-b.override*mask)
    return Image.fromarray(np.rint(raw).astype('uint8')),b,base,sides,ink


def test_cross_check():
    # One reliable edge. Its neighbour has two small groups of observations
    # separated by a step. The opposite long edge has a single soft stretch.
    for angle,gap in [(0.,6.),(31.,5.5),(56.,5.5)]:
        for short,partial in ((True,False),(True,True),(False,True),(False,False)):
            im,box,truth,sides,ink=mixed(angle,gap,short,partial)
            with patch.object(soft_rim,'_confirm',return_value=None):
                before,old=run(im,box)
            assert not old.get('soft_rim_pixels')
            after,report=run(im,box)
            if not (short or partial):
                assert np.array_equal(before,after)
                assert not report.get('soft_rim_pixels')
                continue
            assert report['soft_rim_confirmed']==int(short)+int(partial)
            assert report['soft_rim_borrowed']==int(short)
            assert list(map(bool,report['soft_rim_counts']))==[True,short,partial,False]
            sharp=(abs(sides[2])<2.)&(sides[3]>45.)&(sides[3]<106.)
            assert np.array_equal(before[ink|sharp],after[ink|sharp])
            rim=(abs(np.minimum.reduce(sides))<2.5)&~ink
            assert abs(after-truth)[rim].mean()<.7*abs(before-truth)[rim].mean()
    im,box,*_=mixed(31.,5.5,True,True)
    trace=pixel_trace.inspect(im,[box],0,block_type='uniform',surface=surfaces.GRID)
    assert trace.count('initial')==sum(trace.report['soft_rim_counts'])
    assert halftone_steps.word('soft_confirmed',2) in halftone_steps.details(trace,'initial')[2]


if __name__=='__main__':
    test_edges()
    test_cross_check()
    test_limits()
    test_preview()
    print('Independent edges, shared blur, crossing ink and diagnostic replay OK')
