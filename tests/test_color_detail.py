"""Independent stroke targets for color seam detail, plus negative controls."""
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import clean_beta as api
import color_response as response
import color_restore as color
import engine55
import inner_tone
import repair
import pixel_trace


def crossing(angle=25.,skew=.24,noise=.7,amplitude=1.,width=31.,screen=False,seed=18):
    y,x=np.indices((200,300),dtype='f')
    box=api.Region(150.25,99.75,198.,width,angle,book_color=True)
    d,_,_=inner_tone.geometry(color.shape(box),np.s_[0:200,0:300])
    a=np.radians(angle)
    u=(x+.5-box.x)*np.cos(a)+(y+.5-box.y)*np.sin(a)
    v=(y+.5-box.y)*np.cos(a)-(x+.5-box.x)*np.sin(a)
    t=u+skew*v
    base=156.+.2*u+17.*np.sin(u/25.)
    if screen:
        base+=26.*np.sin(2.*np.pi*x/6.35)*np.cos(2.*np.pi*y/6.35)*(u>0.)
    signal=np.zeros_like(t)
    for i,(loc,amp,w) in enumerate([(-64,-55,.85),(-35,38,1.1),(-8,-36,.7),(14,44,1.9),(36,-94,1.3),(65,52,.9)]):
        signal+=amp*np.exp(-.5*((t-loc)/w)**2)
    red=25.+4.*np.sin(u/26.)
    blue=-19.+3.*np.cos(u/36.)
    rgb=np.stack([red,(-.299*red-.114*blue)/.587,blue],axis=-1)
    rgb[abs(u)>108.]*=-.8
    base+=signal*amplitude
    truth=np.clip(base[...,None]+rgb,0.,255.)
    shaded=(base[...,None]-37.)/2.92+rgb/1.82
    coverage=engine55.cdf(d/.49)+.044*np.exp(-((d-1.4)/.54)**2)-.032*np.exp(-((d+1.4)/.59)**2)
    raw=truth+(shaded-truth)*coverage[...,None]
    raw+=np.random.default_rng(seed).normal(size=raw.shape)*noise
    return Image.fromarray(np.rint(raw).clip(0,255).astype('uint8')),box,d,truth,signal*amplitude


def check():
    cv2.setNumThreads(1)
    results=[]
    for screen in (False,True):
        for angle in (24.,-16.,58.):
            for skew in (0.,.35,-.85):
                im,box,d,truth,signal=crossing(angle,skew,screen=screen)
                with patch.object(response,'_crossing_detail',return_value=None):
                    before,_=repair.restore(im,[box])
                out,(report,)=repair.restore(im,[box])
                assert report.get('color_seam')
                edge=abs(d)<2.3
                stroke=edge&(abs(signal)>16.)
                plain=edge&(abs(signal)<1.)
                def score(pic):
                    delta=np.asarray(pic)-truth
                    contrast=1.+np.mean(color.luma(delta)[stroke]*signal[stroke])/np.mean(signal[stroke]**2)
                    return abs(delta[stroke]).mean(),abs(delta[plain]).mean(),contrast
                prior=score(before)
                after=score(out)
                assert after[0]<prior[0] and after[1]<prior[1]+.5,(angle,skew,screen,prior,after)
                results.append((prior,after))
                changed=np.any(np.asarray(before)!=np.asarray(out),axis=2)
                assert changed.any() and not changed[abs(d)>3.].any()
    avg=np.mean(results,axis=0)
    print('Stroke error, background error, contrast before and after',np.round(avg,3))
    assert avg[1,0]<.65*avg[0,0] and .90<avg[1,2]<1.04


def controls():
    y,x=np.indices((48,92),dtype='f')
    z=y-23.
    yy,xx=np.nonzero((z>-2.3)&(z<2.65))
    transmit=np.full(yy.shape,.7,dtype='f')
    flat=np.full((*z.shape,3),142.,dtype='f')
    striped=flat+np.sin(x[...,None]/2.)*28.
    def attempt(image,guide,tr=transmit):
        result=image.copy()
        response._crossing_detail(result,z,yy,xx,guide,tr)
        return result
    # No detail on the banks, no transmission or only a parallel seam.
    assert np.array_equal(attempt(flat,striped[yy,xx]),flat)
    assert np.array_equal(attempt(striped,2.*striped[yy,xx],transmit*0.),striped)
    parallel=striped[yy,xx]+z[yy,xx,None]*20.
    assert np.allclose(attempt(striped,parallel),striped,atol=.001)
    im,b,*_=crossing()
    t=pixel_trace.inspect(im,[b],0)
    assert t.count('rgb_detail')>0
    assert np.array_equal(t.pair('rgb_detail')[1],t.pair('final')[1])
    assert not pixel_trace.inspect(im,[b,b],1).count('rgb_detail')
    print('Seam-only, flat, low transmission, overlap and RGB replay OK')


if __name__=='__main__':
    check()
    controls()
