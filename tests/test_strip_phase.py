"""Checks for edge-aware phase measurements on short rectangular masks."""
from unittest.mock import patch
import cv2
import numpy as np
from PIL import Image

import adaptive_screen
import clean_beta
import engine55
import phase_match
import pixel_trace
import strip_phase
import test_page_screen as page


def sample(angle=30.,p=3.44,kind='first',vertical=False,seed=42,noise=3.5):
    y,x=np.indices((128,128))
    w,h=(7.,27.) if vertical else (27.,7.)
    box=clean_beta.Region(64.,64.,w,h,angle,override=.48)
    bar=box.rect()
    sides,_,mask=engine55.geometry(x.shape,bar)
    depth=np.minimum.reduce(sides)
    along=sides[0 if vertical else 3] - 13.5
    grid=adaptive_screen.Lattice(((1/p,1/p),(1/p,-1/p)),3,25)
    pattern=35.*np.cos(x*2*np.pi/p+.2)*np.cos(y*2*np.pi/p-.4)
    inside=depth>=0.
    if kind=='first':
        pattern[inside & (along>=0.)]=0.
    elif kind=='second':
        pattern[inside & (along<0.)]=0.
    elif kind=='blank':
        pattern[inside]=0.
    elif kind=='reverse':
        pattern[inside]*=-1.
    elif kind=='ink':
        pattern[inside]=-115.*(abs(along[inside])<2.5)
    elif kind=='stripe':
        pattern[inside]=19.*np.cos((x+y)[inside]*2*np.pi/p)
    elif kind=='ramp':
        pattern[inside] = 2.2*along[inside]
    elif kind=='mixed':
        pattern-=95.*(abs(along-2.)<1.75)
    truth=180.+pattern
    raw=np.rint(truth*(1.-.48*mask)+np.random.default_rng(seed).normal(size=depth.shape)*noise)
    im=Image.fromarray(np.clip(raw,0.,255.).astype('uint8')).convert('RGB')
    return im,box,depth,mask,grid,truth,along


def pipeline():
    return sample()[:2]


def compare(kind,angle,vertical):
    im,b,d,mask,grid,truth,along=sample(angle,kind=kind,vertical=vertical)
    with patch.object(strip_phase,'retry',return_value=None):
        old,(prev,)=page.solve(im,(b,))
    trace=pixel_trace.Audit(0)
    token=pixel_trace.current.set(trace)
    try:
        out,(report,)=page.solve(im,(b,))
    finally:
        pixel_trace.current.reset(token)
    assert report['opacity_used']==prev['opacity_used']
    assert report.get('segment_pixels')==prev.get('segment_pixels')
    if kind=='mixed':
        assert report['strip_phase_sections']==[True,True]
        assert prev['segment_pixels']>0
        target=d>1.5
    else:
        first=kind=='first'
        assert report['strip_phase_sections']==[first,not first]
        target=(d>1.5)&((along<0.) if first else (along>=0.))
    assert np.array_equal(old[~target],out[~target])
    assert np.max(abs(old-out))<=8
    count=report['phase_pixels']
    assert (out!=old).sum()==count>0
    assert trace.count('phase')+trace.count('verify')==count
    err=[float(abs(z[target]-truth[target]).mean()) for z in (old,out)]
    assert err[1]<.85*err[0],err
    return err


def controls():
    rejected=0
    for angle in range(0,180,15):
        for kind in ('blank','reverse','ink','stripe','ramp'):
            for seed in range(3):
                im,b,d,mask,grid,_,_=sample(angle,kind=kind,seed=seed)
                sections=[]
                raw=np.asarray(im.convert('L'))
                phase_match.detect(raw,d,mask>.95,mask<=0.,[grid],sides=b.rect()[3:],
                                   bar=b.rect(),segments=sections)
                assert not sections,(angle,kind,seed)
                rejected+=1
    print('Negative controls',rejected)
    im,b,d,mask,grid,_,along=sample()
    raw=np.asarray(im.convert('L'),dtype='f')
    inside=mask>.95
    clean=strip_phase._residual(raw,inside,d)
    changed=strip_phase._residual(np.where(inside,raw,0.),inside,d)
    assert np.array_equal(clean,changed)
    for outside,candidates in [(mask<=0.,[grid,grid]),(mask<0.,[grid])]:
        sections=[]
        result=phase_match.detect(raw,d,inside,outside,candidates,sides=b.rect()[3:],
                                  bar=b.rect(),segments=sections)
        assert result is None and not sections
    # A low-contrast screen under a dark line keeps its local phase.
    y,x=np.indices(raw.shape)
    tone=4.*(np.cos((x+y)*2*np.pi/grid.period)+np.cos((x-y)*2*np.pi/grid.period))
    background=100.-70.*(abs(along)<1.65)
    sample_mask=inside&(d>1.9)
    with_line=strip_phase._residual(background+tone,inside,d)
    plain=strip_phase._residual(100.+tone,inside,d)
    assert np.mean(abs(with_line-plain)[sample_mask])<.5


def checks():
    cv2.setNumThreads(1)
    controls()
    scores=[compare(kind,angle,vertical) for kind in ('first','second')
            for vertical in (False,True) for angle in (0.,14.,30.,52.,88.)]
    print('20 half-screen MAEs',np.round(np.mean(scores,axis=0),3))
    compare('mixed',52.,True)
    print('Both orientations, protected regions, prior edge edits and pixel counts OK')


if __name__=='__main__':
    checks()
