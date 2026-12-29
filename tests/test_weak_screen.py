"""Weak local candidates on synthetic screens, lines and noise."""
from unittest.mock import patch
import cv2
import numpy as np
from PIL import Image
import clean_beta
import engine55
import repair
import surfaces
import phase_match
import pixel_trace
import test_page_screen as page
from weak_screen import WeakVotes
from adaptive_screen import Lattice


def sample(angle=84.,pitch=2.48,amp=10.,seed=8,kind='both'):
    y,x=np.mgrid[:200,:200]
    box=clean_beta.Region(100.,100.,99.,25.,angle,override=.47)
    sides,_,mask=engine55.geometry(x.shape,box.rect())
    depth=np.minimum.reduce(sides)
    u,v=x*2.*np.pi/pitch+.35,y*2.*np.pi/pitch-.2
    signal=np.cos(u)*np.cos(v)
    if kind=='outside':signal[depth>=0.]=0.
    if kind=='inside':signal[depth<0.]=0.
    if kind=='flat':signal[:]=0.
    if kind=='reverse':signal[depth>=0.]*=-1.
    if kind=='half':signal[(depth>=0.) & (y>=100)]=0.
    if kind=='lines':signal=np.cos(u+v)
    truth=190.+amp*signal
    truth=np.where(depth<-9.,np.where((x+2*y)%19<3,66.,232.),truth)
    raw=truth*(1.-.47*mask)+np.random.default_rng(seed).normal(size=x.shape)*(2.+5.*mask)
    im=Image.fromarray(np.rint(raw.clip(0.,255.)).astype('uint8')).convert('RGB')
    return im,box,depth,truth


def pipeline():
    return sample()[:2]


def lattice(p):
    return Lattice(((1./p,1./p),(1./p,-1./p)),3,15)


def groups():
    freq=np.asarray(lattice(2.48).waves)
    tiles=WeakVotes()
    for i in (0,0,1,2):
        tiles.add(i,0,32,(freq,.007))
    assert tiles.propose() is None
    tiles=WeakVotes()
    for i in (0,0,16):
        tiles.add(i,0,32,(freq,.007))
    assert tiles.propose() is None
    tiles.add(8,0,32,(-freq[::-1],.006))
    grid=tiles.propose()
    assert grid and grid.votes==grid.windows==3 and abs(grid.period-2.48)<1.e-6
    for i in (0,8,16):
        tiles.add(i,32,32,(lattice(3.44).waves,.006))
    assert tiles.propose() is None


def check_one(p,angle):
    im,b,d,truth=sample(angle,p)
    with patch.object(WeakVotes,'propose',return_value=None):
        old,(prev,)=page.solve(im,(b,))
    audit=pixel_trace.Audit(0)
    token=pixel_trace.current.set(audit)
    try:
        out,(r,)=page.solve(im,(b,))
    finally:
        pixel_trace.current.reset(token)
    assert prev['period_fallback'] and prev['surface_used']=='flat'
    assert r['weak_local_windows']>=r['weak_local_votes']>=3
    assert r['phase_pixels']==audit.count('verify')>0
    assert r['opacity_used']==prev['opacity_used']
    assert not r['period_fallback'] and abs(r['period_px']-p)<.02
    assert audit.facts['trials'][-1]['split_ok']
    assert np.array_equal(old[d<=1.5],out[d<=1.5])
    err=[np.abs(b[d>3.]-truth[d>3.]).mean() for b in (old,out)]
    assert err[1]<.65*err[0],(p,angle,err)
    return err


def controls():
    for p in (2.48,3.44,4.15):
        grid=lattice(p)
        for kind in ('flat','outside','inside','lines','reverse','half'):
            im,b,d,_=sample(pitch=p,kind=kind)
            # Check both the raw gate with a supplied candidate and the full flow.
            raw=np.array(im.convert('L'),dtype='f')
            assert phase_match.detect(raw,d,d>1.,d<-1.,[],sides=(99.,25.),fallback=grid) is None,kind
            with patch.object(WeakVotes,'propose',return_value=None):
                old,prev=page.solve(im,(b,))
            out,stats=page.solve(im,(b,))
            assert np.array_equal(old,out) and prev==stats,(p,kind)
    im,b,d,_=sample()
    raw=np.array(im.convert('L'),dtype='f')
    local=lattice(2.48)
    # Page evidence wins. Multiple accepted page grids remain ambiguous.
    fit=phase_match.detect(raw,d,d>1.,d<-1.,[local],fallback=local)
    assert fit and fit.votes==0 and fit.waves==local.waves
    assert phase_match.detect(raw,d,d>1.,d<-1.,[local,local],fallback=local) is None
    with patch.object(WeakVotes,'propose',side_effect=AssertionError):
        for kind,surface in (('uniform','flat'),('edge',surfaces.GRID)):
            repair.restore(im,[b],surface=surface,block_type=kind)
    with patch.object(WeakVotes,'propose',return_value=None):
        old,prev=page.solve(im,(b,))
    with patch('phase_screen.refine',side_effect=lambda pixels,*a,**kw:pixels):
        out,stats=page.solve(im,(b,))
    assert np.array_equal(old,out) and stats==prev


def checks():
    cv2.setNumThreads(1)
    groups()
    errors=[check_one(p,a) for p in (2.48,3.44,4.15) for a in (24.,47.,84.)]
    print('Weak screen MAE before and after',np.mean(errors,axis=0).round(4))
    controls()
    print('9 weak screens, 18 negative controls, ambiguity, no-op and mode guards OK')


if __name__=='__main__':
    checks()
