"""Micro strips with and without two-sided support, including ink guards."""
from unittest.mock import patch
import numpy as np
import cv2
from PIL import Image

import clean_beta
import engine55
import micro_strip
import pixel_trace
import repair
import surfaces
from test_page_screen import solve


def sample(period=2.98,angle=17.,kind='both',noise=4.,manual=True,short=4.7,length=20.,seed=18):
    y,x=np.indices((132,142))
    b=clean_beta.Region(71.,66.,length,short,angle,override=.47 if manual else None)
    axes,_,cover=engine55.geometry(x.shape,b.rect())
    depth=np.minimum.reduce(axes)
    u,v=(axes[3],axes[0]) if length>=short else (axes[0],axes[3])
    t,s=x*2.*np.pi/period+.25,y*2.*np.pi/period-.44
    ink=36.*np.cos(t)*np.cos(s)
    truth=195.+ink
    if kind=='flat':truth[depth>0.]=195.
    if kind=='half':truth[(depth>0.)&(u>length/2.)]=195.
    if kind=='reverse':truth[depth>0.]=195.-ink[depth>0.]
    if kind=='line':truth[depth>0.]=195.+22.*np.cos((t+s)[depth>0.])
    if kind=='outside':truth[v<0.]=195.
    if kind=='stroke':truth[abs(u-length/2.)<1.1]=24.
    if kind=='step':truth[v>short/2.]-=35.
    if kind=='slope':truth+=np.clip(.48*(u-length/2.),-15.,15.)
    rng=np.random.default_rng(seed)
    raw=truth*(1.-.47*cover)+rng.normal(size=depth.shape)*(.65+noise*cover)
    im=Image.fromarray(np.rint(raw.clip(0.,255.)).astype('uint8')).convert('RGB')
    return im,b,depth,truth


def pipeline():
    return sample()[:2]


SIZES=((2.48,4.7),(2.98,4.7),(3.44,5.2))


def compare(case):
    im,b,d,truth=case
    with patch.object(micro_strip,'eligible',return_value=False):
        old,(before,)=solve(im,(b,))
    new,(after,)=solve(im,(b,))
    assert after['opacity_used']==before['opacity_used']
    assert np.array_equal(old[d<=0.],new[d<=0.])
    return old,new,before,after


def accuracy():
    scores=[]
    adjusted=0
    for manual in (True,False):
        for period,width in SIZES:
            for angle in (0.,17.,45.,76.,93.):
                case=sample(period,angle,short=width,manual=manual)
                im,b,d,truth=case
                old,new,_,r=compare(case)
                assert r['micro_phase_pixels']>0 and r['phase_pixels']==r['micro_phase_pixels']
                assert r['micro_rim_pixels']==int(np.sum((d<=1.5)&(old!=new)))
                assert np.sum(old!=new)==r['micro_phase_pixels']
                if manual:assert 'micro_tone_loss' not in r
                if 'micro_tone_loss' in r:adjusted+=1
                err=[np.abs(a[d>.9]-truth[d>.9]).mean() for a in (old,new)]
                assert err[1]<.85*err[0],(period,angle,manual,err)
                scores.append(err)
    assert adjusted>=1
    print('30 micro strips, interior MAE before and after',np.mean(scores,axis=0).round(4))
    # Check a vertical box stored with its height as the longer dimension.
    case=sample(2.98,0.,short=20.,length=4.7)
    assert compare(case)[3]['micro_phase_pixels']>0


def controls():
    for name in ('flat','reverse','half','line','outside','stroke','step','clean'):
        for period,width in SIZES:
            for angle in (0.,17.,45.,76.,93.):
                case=sample(period,angle,name,noise=0. if name=='clean' else 4.,short=width)
                old,new,base,r=compare(case)
                assert np.array_equal(old,new) and r==base,(period,angle,name)
    im,b=pipeline()
    with patch.object(micro_strip,'refine',side_effect=AssertionError):
        for kind,surface in (('uniform','flat'),('edge',surfaces.GRID)):
            repair.restore(im,[b],surface=surface,block_type=kind)
        for height in (2.4,7.,10.,19.):
            other=sample(short=height)[:2]
            solve(other[0],(other[1],))
    print('120 negative and clean controls plus size and mode guards OK')


def write_guards():
    # Simulate an earlier correction and a clipped outer polygon at pixels
    # where the new pass would actually have written.
    original=micro_strip.refine
    calls=[]
    def protected(frame,reference,pixels,active):
        report=frame.report.copy()
        result=original(frame,reference,pixels,active)
        y,x=np.nonzero(result!=pixels)
        assert len(y)>20
        frame.report.clear()
        frame.report.update(report)
        earlier=pixels.copy()
        first=(y[::3],x[::3])
        second=(y[1::3],x[1::3])
        earlier[first]+=2.
        frame.phase_limit=np.ones_like(active)
        frame.phase_limit[second]=0.
        guarded=original(frame,reference,earlier,active)
        assert np.array_equal(guarded[first],earlier[first])
        assert np.array_equal(guarded[second],pixels[second])
        assert np.any(guarded!=earlier)
        calls.append(len(y))
        return guarded
    im,b=pipeline()
    with patch.object(micro_strip,'refine',protected):
        solve(im,(b,))
    assert len(calls)==1
    # Manual opacity disables the independent tone lift even when filtering.
    with patch.object(micro_strip,'_tone',side_effect=AssertionError):
        _,(report,)=solve(im,(b,))
        assert report['micro_phase_pixels']>0


def checks():
    cv2.setNumThreads(1)
    write_guards()
    accuracy()
    controls()
    im,b=pipeline()
    t=pixel_trace.inspect(im,[b],0,block_type='uniform',surface=surfaces.GRID)
    assert t.facts['last_pass']=='micro' and t.facts['thin'] and t.facts['fits']==0
    assert 'micro_check' in t.facts and 'micro_samples' in t.facts
    assert t.count('strip')==t.report['micro_phase_pixels']>0
    before,after=t.pair('strip')
    assert np.all(before[~t.owned]==after[~t.owned])
    import ui_locale,halftone_steps
    for lang in ('en','zh','ja'):
        with patch.object(ui_locale,'LANG',lang):
            assert all(halftone_steps.details(t,'strip'))
            assert all(halftone_steps.details(t,'texture'))
    print('Tiny strip diagnostics and pixel ownership OK')


if __name__=='__main__':
    checks()
