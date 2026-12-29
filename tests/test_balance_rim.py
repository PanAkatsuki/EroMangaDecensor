"""Synthetic bipolar fringes, independent edge routing and preservation checks."""
from unittest.mock import patch
import numpy as np
import cv2
from PIL import Image
import balance_rim
import clean_beta
import engine55
import finish_restore
import pixel_trace
import surfaces
from adaptive_screen import Lattice
from rim_geometry import Contour
from test_page_screen import solve


def sample(period=2.984,angle=23.,sign=1,amp=18.,width=48.,height=20.,noise=2.,kind='halo',clip=8.):
    y,x=np.indices((142,168))
    box=clean_beta.Region(84.,71.,width,height,angle,override=.48)
    sides,_,mask=engine55.geometry(x.shape,box.rect())
    d=np.minimum.reduce(sides)
    u,v=x*2.*np.pi/period+.25,y*2.*np.pi/period-.44
    dots=amp*np.cos(u)*np.cos(v)
    truth=162.+dots
    if kind=='line':
        truth[abs(d-.15)<.65]=38.
    if kind=='cross':
        truth[abs(x-.2*y-70.)<1.3]=23.
    if kind=='shadow':
        truth-=19.*np.exp(-.5*((d-.35)/.94)**2)
    if kind=='step':
        truth+=23.*(d>0.)
    if kind=='blank':
        truth.fill(162.)
    bias=sign*((26.-.12*dots)*np.exp(-.5*(d/.58)**2)
               -14.*np.exp(-.5*((d-1.61)/.51)**2))
    if kind not in ('halo','cross'):
        bias*=0.
    data=truth+bias+np.random.default_rng(123).normal(0.,noise,d.shape)
    if clip:
        other=np.where((x+2*y)%19<3,66.,232.)
        data=np.where(d<-clip,other,data)
    raw=np.rint(data*(1.-.48*mask))
    im=Image.fromarray(raw.clip(0,255).astype('uint8')).convert('RGB')
    return im,box,d,truth,data,mask


def pipeline():
    return sample()[:2]


def direct(period,angle,sign,kind='halo'):
    im,b,d,truth,data,mask=sample(period,angle,sign,amp=62.,kind=kind,clip=None)
    fit=Lattice(((1./period,1./period),(1./period,-1./period)),0,0)
    contour=Contour(d.shape,np.s_[:,:],b.rect(),fit)
    r={}
    out=balance_rim.refine(data,data,mask,contour,fit,r,mask>0.)
    changed=np.rint(out)!=np.rint(data)
    return truth,data,d,out,changed,r

def geometry():
    errors=[]
    for p in (2.984,3.44,4.):
        for angle in (0.,12.,23.,45.,79.):
            for sign in (1,-1):
                for kind in ('halo','cross','line','shadow','step','clean','blank'):
                    truth,data,d,out,changed,r=direct(p,angle,sign,kind)
                    if kind not in ('halo','cross'):
                        assert not changed.any(),(kind,p,angle,sign)
                        continue
                    assert not changed[(truth<50.)|(d< -1.15)|(d>=2.55)].any()
                    assert changed.sum()==r['balance_up']+r['balance_down']==r['balance_pixels']
                    assert min(r['balance_up'],r['balance_down'])>0
                    sel=(d>-.8)&(d<2.1)
                    errors.append([abs(img-truth)[sel].mean() for img in (data,out)])
                    assert errors[-1][1]<errors[-1][0]*.65
    print('Controlled fringes MAE before / after',np.round(np.mean(errors,axis=0),3))


def clipping():
    im,b,d,truth,data,mask=sample()
    p=2.984
    fit=Lattice(((1./p,1./p),(1./p,-1./p)),0,0)
    contour=Contour(d.shape,np.s_[:,:],b.rect(),fit)
    allow=mask>0.
    prev=data.copy()
    out=balance_rim.refine(prev,data,mask,contour,fit,{},allow)
    assert np.array_equal(data,prev)
    y,x=np.indices(d.shape)
    cropped=balance_rim.refine(prev,data,mask,contour,fit,{},allow&(x<86.))
    assert np.array_equal(cropped,np.where(x<86.,out,prev))
    locked=prev.copy()
    locked[y>71.]+=2.
    adjusted=balance_rim.refine(prev,locked,mask,contour,fit,{},allow)
    assert np.array_equal(adjusted[y>71.],locked[y>71.])
    assert np.array_equal(balance_rim.refine(prev,data,mask*0.,contour,fit,{},allow),data)


def routes():
    from test_phase_match import small
    from test_tone_rim import pipeline as no_grid
    import repair
    opts=dict(surface=surfaces.GRID,block_type='uniform')
    im,boxes,*_=small(angle=16.)
    t=pixel_trace.inspect(im,boxes,0,**opts)
    assert t.report['screen_route']=='phase_match'
    assert not t.facts['has_grid'] and t.facts['rim_recheck']
    assert t.history.index('verify')<t.history.index('phase_rim')<t.history.index('balance_rim')
    im,b=no_grid()
    with patch.object(balance_rim,'refine',side_effect=AssertionError('grid not confirmed')):
        _,(r,)=solve(im,[b])
        assert r['tone_rim_pixels']>0
        for kind,mode in [('uniform','flat'),('edge','flat'),('edge',surfaces.GRID)]:
            repair.restore(im,[b],block_type=kind,surface=mode)
    im,b=pipeline()
    t=pixel_trace.inspect(im,[b],0,**opts)
    assert t.count('balance_rim')==t.report['balance_pixels']>0
    assert t.facts['rim_recheck'] and t.facts['balance_accepted']>0
    before,after=t.pair('balance_rim')
    assert np.array_equal(before[~t.owned],after[~t.owned])
    assert t.report['balance_up']==np.sum(after[:,:,0]>before[:,:,0])
    assert t.report['balance_down']==np.sum(after[:,:,0]<before[:,:,0])


def integration():
    errors=[]
    for p in (2.984,3.44,4.):
        for a in (0.,23.,45.,79.):
            for s in (1,-1):
                im,b,d,truth,*_=sample(p,a,s)
                with patch.object(finish_restore,'balance_edges',side_effect=lambda r,v,*args:v):
                    old,_=solve(im,[b])
                out,(r,)=solve(im,[b])
                assert (old!=out).sum()==r['balance_pixels']>0
                assert np.array_equal(old[d>=2.55],out[d>=2.55])
                sel=np.abs(d)<1.
                errors.append([abs(img-truth)[sel].mean() for img in (old,out)])
                assert errors[-1][1]<errors[-1][0]
    print(len(errors),'pipeline comparisons, MAE before / after',np.round(np.mean(errors,axis=0),3))


if __name__=='__main__':
    cv2.setNumThreads(1)
    clipping()
    routes()
    geometry()
    integration()
    print('Signed rim, late grid, prior edits, ink and crop checks passed')
