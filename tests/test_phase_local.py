"""Regression checks for exterior-guided local phase verification."""
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import algorithms
import clean_beta as api
import engine55
import halftone_steps
import phase_local
import pixel_trace
import repair
import small_grid
import surfaces
import ui_locale


OPTS=dict(algorithm=algorithms.GRID,surface=surfaces.GRID,block_type='edge',
          clean_strength=100,pipeline=surfaces.CURRENT_FLOW)


def sample(kind,ordinary=False,peerless=False):
    rng=np.random.default_rng(14271)
    y,x=np.mgrid[:144,:164]
    w,h=(22.,11.) if peerless else ((25.,13.) if ordinary else (15.,9.))
    alpha=.697
    box=api.Region(82.,72.,w,h,-31.38,override=alpha)
    sides,_,mask=engine55.geometry(x.shape,box.rect())
    depth=np.minimum.reduce(sides)
    along=sides[3]-w/2.
    a,b=rng.uniform(-np.pi,np.pi,2)
    u=(x+y)*2.*np.pi/3.395+a
    v=(x-y)*2.*np.pi/3.395+b
    dots=22.*(np.cos(u)+np.cos(v))
    signal=22.*np.cos(u)+3.*np.cos(v)
    if kind=='single':signal=25.*np.cos(v)
    if kind=='partial':signal=np.where(along<0.,signal,0.)
    if kind in ('flat','noise'):signal=np.zeros_like(signal)
    if kind=='opposite':signal=-dots
    if kind=='outside_flat':dots=np.zeros_like(dots)
    truth=173.+.014*x-.04*y+np.where(depth>0.,signal,dots)
    truth=np.where(depth< -8.,np.where((x+2*y)%17<3,60.,230.),truth)
    noise=0. if kind in ('flat','clean') else 3.6
    raw=truth*(1.-alpha*mask)+rng.normal(size=x.shape)*(.55*(1.-mask)+noise*mask)
    boxes=[box]
    if ordinary and not peerless:
        peer=api.Region(82.,72.,65.,24.,15.,override=.47)
        _,_,cover=engine55.geometry(x.shape,peer.rect())
        raw=np.hstack((raw,(163.+31.*np.cos(u)+31.*np.cos(v))*(1.-.47*cover)))
        boxes.append(api.Region(246.,72.,65.,24.,15.,override=.47))
    page=Image.fromarray(np.rint(raw.clip(0,255)).astype('uint8')).convert('RGB')
    return page,boxes,depth,along,truth


def restore(page,boxes):
    result,meta=repair.restore(page,boxes,**OPTS)
    return np.asarray(result),meta


def check(kind,ordinary=False,peerless=False):
    page,boxes,d,u,truth=sample(kind,ordinary,peerless)
    with patch.object(phase_local,'refine',side_effect=lambda frame,block,*args:block.pixels):
        old,before=restore(page,boxes)
    new,after=restore(page,boxes)
    report=after[0]
    changed=np.any(new!=old,axis=2)
    assert not changed[:,d.shape[1]:].any()
    changed=changed[:,:d.shape[1]]
    assert not changed[d<=1.].any()
    assert before[0]['opacity_used']==report['opacity_used']
    assert before[1:]==after[1:]
    if kind not in ('single','partial','weak'):
        assert not changed.any() and before==after,(kind,ordinary)
        return
    assert report['phase_local_pixels']==changed.sum()>0
    assert report['phase_local_windows']>0 and report['phase_local_axes'] in (1,2)
    if kind=='single':
        assert report['phase_local_axes']==1 and len(report['phase_local_used'])==1
    if kind=='partial':
        assert not changed[u>=1.].any()
    err=lambda a:np.mean(abs(a[:,:d.shape[1],0][changed]-truth[changed]))
    assert err(new)<err(old),(kind,err(old),err(new))
    print(kind,'peerless' if peerless else 'ordinary' if ordinary else 'small',
          report['phase_local_used'],report['phase_local_snr'],changed.sum())
    trace=pixel_trace.inspect(page,boxes,0,**OPTS)
    if peerless:
        assert trace.facts['verify_candidates']==0 and not trace.facts['small_peer']
        assert trace.facts['small_windows'] and report['screen_route']=='phase_local'
    assert trace.count('verify')==changed.sum()
    assert np.array_equal(trace.image,new[trace.region])
    for lang in ('zh','ja','en'):
        with patch.object(ui_locale,'LANG',lang):
            assert all(halftone_steps.details(trace,'verify'))
            assert all(halftone_steps.details(trace,'texture'))


def check_peerless_routing():
    # This core can support a full grid check, but has no reference candidate.
    # Only V2 may make a new proposal and only for the local retry.
    page,boxes,*_=sample('single',ordinary=True,peerless=True)
    with patch.object(small_grid,'verify',side_effect=AssertionError('full lattice retry')):
        _,meta=restore(page,boxes)
        assert meta[0]['screen_route']=='phase_local'
    with patch.object(small_grid,'candidate',side_effect=AssertionError('legacy search')):
        _,meta=repair.restore(page,boxes,surface=surfaces.GRID,block_type='uniform')
        assert meta[0]['surface_used']=='flat'


if __name__=='__main__':
    cv2.setNumThreads(1)
    check_peerless_routing()
    for ordinary,peerless in ((False,False),(True,False),(True,True)):
        for kind in ('partial','single','weak','flat','opposite','noise','outside_flat','clean'):
            check(kind,ordinary,peerless)
