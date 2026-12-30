"""Synthetic gradients, paper, disconnected shading and fine strokes."""
import numpy as np
import cv2
from PIL import Image
import clean_beta as api
import engine55, repair, pixel_trace, flat_restore, halftone_steps, algorithms


def sample(angle=16.,noise=2.,case='ramp',seed=40,opacity=.50):
    b=api.Region(102.,85.,136.,62.,angle,override=opacity,independent=False)
    y,x=np.indices((171,214))
    sides,_,mask=engine55.geometry(x.shape,b.rect())
    d=np.minimum.reduce(sides)
    if case=='ramp':
        truth=132.+.21*x+.135*y
    elif case=='paper':
        truth=np.full_like(d,255.,float)
    elif case=='island':
        truth=np.where((x-105)**2+(y-85)**2<14**2,246.,255.)
    elif case=='step':
        truth=np.where(x>98,169.,202.)
    else:
        truth=np.full_like(d,240.,float)
    ink=(abs(x-.27*y-53)<1.1)|(abs(y+.14*x-118)<.65)
    truth[ink]=20.
    source=truth*(1.-mask*opacity)
    source+=mask*np.random.default_rng(seed).normal(0.,noise,d.shape)
    im=Image.fromarray(np.rint(source).clip(0,255).astype('uint8'))
    return im,b,truth,d,ink,mask


def run(im,b):
    out,(r,)=repair.restore(im,[b],algorithm=algorithms.FLAT)
    return np.array(out.convert('L'),float),r


def quality():
    for case in ('ramp','paper','step','gray','island'):
        scores=[]
        for angle in (0.,16.,47.):
            im,b,truth,d,ink,mask=sample(angle,case=case)
            baseline=repair.restore(im,[b],block_type='uniform',surface='flat')[0]
            old=np.array(baseline.convert('L'),float)
            out,report=run(im,b)
            assert report['v2_algorithm']=='flat'
            assert report['flat_smooth_pixels']>0
            assert (report['flat_paper_pixels']>0)==(case in ('paper','island'))
            assert np.array_equal(old[ink],out[ink])
            assert np.array_equal(out[mask==0],old[mask==0])
            inside=(d>3.)&~ink
            err=[np.abs(x-truth)[inside].mean() for x in (old,out)]
            assert err[1]<err[0]*.55,(case,angle,err)
            if case=='island':
                y,x=np.indices(d.shape)
                assert abs(out[(x-105)**2+(y-85)**2<64].mean()-246.)<1.5
            scores.append(err)
        print('Flat',case,np.mean(scores,0).round(3))


def guards():
    from dataclasses import replace
    from unittest.mock import patch
    for case in ('ramp','gray','paper'):
        im,b,truth,d,ink,mask=sample(noise=0,case=case)
        with patch('adaptive_screen.detect',side_effect=AssertionError('flat requested')):
            out,r=run(im,b)
        assert not r.get('phase_pixels')
        assert abs(out-truth)[d>4.].mean()<1.
        no_op=replace(b,override=0.)
        assert np.array_equal(run(im,no_op)[0],im)
    im,b,*_=sample()
    cut=replace(b,independent=True,vertices=((0.,0.),(90.,0.),(90.,170.),(0.,170.)))
    out,report=run(im,cut)
    assert np.array_equal(out[:,90:],np.asarray(im)[:,90:])
    assert report['flat_smooth_pixels']>0
    trace=pixel_trace.inspect(im,[cut],0,algorithm='flat')
    assert trace.flat and trace.count('flat_smooth')==report['flat_smooth_pixels']
    assert np.array_equal(trace.image[:,:,0],out[trace.region])
    for k in (*trace.groups,*trace.owner,'final'):
        assert all(halftone_steps.details(trace,k))
    assert 'detect' not in trace.history
    print('Flat diagnostic ownership, clipping, clean gradients and opacity zero OK')


if __name__=='__main__':
    cv2.setNumThreads(1)
    quality()
    guards()
