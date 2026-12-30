"""Regression checks for continuous line screens and competing ink."""
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import clean_beta
import engine55
import halftone_steps
import line_screen
import pixel_trace
import repair
import surfaces


def sample(pitch=2.85,orientation=90.,angle=36.,kind='faded'):
    y,x=np.indices((136,164))
    box=clean_beta.Region(82.25,67.85,78.,19.,angle,override=.47)
    sides,_,mask=engine55.geometry(y.shape,box.rect())
    d=np.minimum.reduce(sides)
    theta=np.radians(orientation)
    phase=2.*np.pi*(x*np.cos(theta)+y*np.sin(theta))/pitch+.62
    base=190.+.09*(x-82.)
    wave=46.*np.cos(phase)
    if kind=='grid':
        wave=22.*(np.cos(phase)+np.cos(2.*np.pi*x/pitch))
    if kind=='plain':
        wave=np.zeros_like(x)
    truth=base+wave
    if kind=='ink':
        truth[x==84]=18.
    noise=np.random.default_rng(152).normal(0.,9.,d.shape)
    defect=noise-.18*wave-14.*np.exp(-.5*((d-1.1)/.68)**2)
    if kind=='clean':
        defect=0.
    if kind=='shift':
        defect=39.*np.cos(phase+1.2)-wave
    if kind=='partial':
        defect=np.where(x>82.,-wave,defect)
    ref=truth+mask*defect
    raw=np.clip(np.rint(ref*(1.-mask*box.override)),0.,255.).astype('uint8')
    return Image.fromarray(raw).convert('RGB'),box,truth,d,ref,mask


def check():
    cv2.setNumThreads(1)
    options=dict(block_type='uniform',surface=surfaces.GRID)
    for pitch,orientation,angle in ((2.85,90.,36.),(3.44,0.,-24.),(3.15,25.,-11.),(4.1,135.,10.)):
        im,box,truth,d,_,_=sample(pitch,orientation,angle)
        with patch.object(line_screen,'refine',new=lambda ref,p,*args:p):
            before,_=repair.restore(im,[box],**options)
        after,(r,)=repair.restore(im,[box],**options)
        assert r['screen_route']=='line' and not r['period_fallback']
        assert abs(r['period_px']-pitch)<.035
        assert r['line_phase_deg']<5.
        for part in (d>2.6,(d>=0.)&(d<=2.6)):
            def error(image):
                return np.mean(abs(np.asarray(image)[:,:,0][part]-truth[part]))
            assert error(after)<.65*error(before)
        t=pixel_trace.inspect(im,[box],0,**options)
        assert t.count('line_rim')==r['line_rim_pixels']>0
        assert t.count('line_screen')==r['line_pixels']-r['line_rim_pixels']>0
        assert np.array_equal(t.image,np.asarray(after)[t.region])
        assert halftone_steps.details(t,'line_screen') and halftone_steps.details(t,'line_rim')
    for kind in ('plain','clean','shift','grid','partial'):
        im,box,*_=sample(kind=kind)
        _,(r,)=repair.restore(im,[box],**options)
        assert 'line_pixels' not in r,kind

    im,box,truth,d,ref,mask=sample(kind='ink')
    valid=np.ones(mask.shape,bool)
    valid[62:64,:]=False
    write=np.ones_like(valid)
    write[69:71,:]=False
    prev=ref.copy()
    prev[:,75:77]+=5.
    out=line_screen.refine(ref,prev,mask,box.rect(),valid,write,{})
    locked=(mask<=0.) | ~write | ~valid | (prev!=ref) | (truth<30.)
    assert not (out!=prev)[locked].any() and (out!=prev).any()
    with patch.object(line_screen,'refine',side_effect=AssertionError('wrong mode')):
        repair.restore(im,[box],block_type='uniform',surface='flat')
        repair.restore(im,[box],block_type='edge',surface=surfaces.GRID)
    print('Line pitch, phase, edge and interior errors, ink, write limits and negative controls OK')


if __name__=='__main__':
    check()
