"""Local phase evidence, independent page frequencies and mixed screens."""
from dataclasses import replace
from unittest.mock import patch
import cv2
import numpy as np
from PIL import Image
import clean_beta
import engine55
import phase_match
import surfaces
import repair
import test_page_screen as page_test


def small(period=2.48,kind='both',angle=42.,seed=8):
    y,x=np.mgrid[:164,:204]
    box=clean_beta.Region(102.,82.,46.,18.,angle,override=.47)
    sides,_,mask=engine55.geometry(x.shape,box.rect())
    depth=np.minimum.reduce(sides)
    u,v=x*2*np.pi/period+.45,y*2*np.pi/period-.25
    signal=np.cos(u)*np.cos(v)
    truth=187.+8.*signal
    if kind=='flat':
        truth[depth>=0.]=187.
    if kind=='white':
        truth[depth>=0.]=255.
    if kind=='line':
        truth=np.where(depth>=0.,187.+10.*np.cos(u+v),truth)
    if kind=='offset':
        truth=np.where(depth>=0.,187.-8.*signal,truth)
    if kind=='outside_flat':
        truth[depth<0.]=187.
    truth=np.where(depth<-9.,np.where((x+2*y)%19<3,66.,230.),truth)
    rng=np.random.default_rng(seed)
    raw=truth*(1.-.47*mask)+rng.normal(size=x.shape)*(2.8+3.8*mask)
    peer,other,*_=page_test.tile(1,period,'strong')
    im=Image.fromarray(np.hstack((np.rint(raw.clip(0.,255.)).astype('uint8'),peer))).convert('RGB')
    return im,(box,other),depth,truth


def mixed(fine=2.48,coarse=5.45,kind='both',angle=16.,seed=23):
    y,x=np.mgrid[:238,:280]
    box=clean_beta.Region(140.,119.,163.,57.,angle,override=.47)
    sides,_,mask=engine55.geometry(x.shape,box.rect())
    depth=np.minimum.reduce(sides)
    fine_zone=sides[3]<38.
    u,v=x*2*np.pi/fine+.31,y*2*np.pi/fine-.55
    detail=16.*np.cos(u)*np.cos(v)
    if kind=='reverse':
        detail=np.where(depth>=0.,-detail,detail)
    if kind=='flat':
        detail=np.where(depth>=0.,0.,detail)
    if kind=='no_reference':
        detail=np.where(depth<0.,0.,detail)
    main=170.+76.*np.cos(x*2*np.pi/coarse)*np.cos(y*2*np.pi/coarse)
    truth=np.where(fine_zone,112.+detail,main)
    rng=np.random.default_rng(seed)
    raw=truth*(1.-.47*mask)+rng.normal(size=x.shape)*(3.+3.5*mask)
    im=Image.fromarray(np.rint(raw.clip(0.,255.)).astype('uint8')).convert('RGB')
    return im,(box,),depth,truth,sides[3]

def run_pair(im,boxes):
    with patch.object(phase_match,'refine',side_effect=lambda frame,before,pixels,*args:pixels), \
         patch.object(phase_match,'secondary',side_effect=lambda frame,base,pixels,*args:pixels):
        old,prev=page_test.solve(im,boxes)
    new,stats=page_test.solve(im,boxes)
    return old,new,prev,stats


def checks():
    cv2.setNumThreads(1)
    errors={'small':[],'mixed':[],'weak':[]}
    for fixture in (small,mixed):
        for angle in (0.,16.,47.,73.):
            for pitch in (2.48,3.44):
                im,boxes,depth,truth,*parts=fixture(pitch,angle=angle)
                old,new,prev,stats=run_pair(im,boxes)
                r=stats[0]
                region=depth>3.
                if parts:
                    region &= parts[0]<34.
                    assert np.array_equal(old[parts[0]>44.],new[parts[0]>44.])
                    assert r.get('secondary_phase_pixels',0)>100
                    assert r['period_px']==prev[0]['period_px']
                    assert len(r['screen_local_periods'])==2
                else:
                    assert prev[0]['surface_used']=='flat'
                    assert r.get('phase_match_period_px') and not r['period_fallback']
                    assert r.get('phase_pixels',0)>0 and r['screen_route']=='phase_match'
                    assert np.array_equal(old[:,204:],new[:,204:]) and prev[1:]==stats[1:]
                assert abs(r['screen_local_periods'][-1]-pitch)<.02
                assert r['opacity_used']==prev[0]['opacity_used']
                outside=depth<=0.
                width=depth.shape[1]
                assert np.array_equal(old[:,:width][outside],new[:,:width][outside])
                err=[abs(a[:,:width][region]-truth[region]).mean() for a in (old,new)]
                assert err[1]<.7*err[0],err
                errors[fixture.__name__].append(err)
    for p in (2.98,3.44,4.12):
        im,boxes,d,truth=page_test.page(p,references=(p,))
        old,new,prev,stats=run_pair(im,boxes)
        assert prev[0]['period_fallback'] and stats[0]['screen_route']=='phase_match'
        err=[abs(a[:,:204][d>3.]-truth[d>3.]).mean() for a in (old,new)]
        assert err[1]<.65*err[0]
        errors['weak'].append(err)
    for key,scores in errors.items():
        print(key,len(scores),'MAE',np.round(np.mean(scores,axis=0),3),flush=True)


def controls():
    for fixture,patterns in ((small,('flat','white','offset','outside_flat','line')),
                             (mixed,('flat','reverse','no_reference'))):
        for kind in patterns:
            im,boxes,*_=fixture(kind=kind,angle=47.)
            old,new,prev,stats=run_pair(im,boxes)
            assert np.array_equal(old,new) and prev==stats,(fixture.__name__,kind)
    im,boxes,d,truth=small(angle=47.)
    new,stats=page_test.solve(im,boxes)
    reverse,other=page_test.solve(im,boxes[::-1])
    assert np.array_equal(new,reverse) and stats==other[::-1]
    main,peer=boxes
    # A box can now verify its own period. Disabled peers must contribute
    # no evidence and give exactly the same result as no peer at all.
    assert not stats[0].get('weak_local_votes') and stats[0]['phase_match_period_px']
    independent=None
    for items in ((main,), (main,replace(peer,surface_override='flat')),
                  (main,replace(peer,override=0.))):
        with patch('weak_screen.WeakVotes.propose',return_value=None):
            before,original=page_test.solve(im,items)
        assert not original[0].get('phase_match_period_px')
        actual,r=page_test.solve(im,items)
        assert r[0]['weak_local_votes']>=3 and abs(r[0]['phase_match_period_px']-2.48)<.02
        region=d>3.
        err=[np.mean(abs(arr[:,:204][region]-truth[region])) for arr in (before,actual)]
        assert err[1]<.7*err[0]
        if independent is None:independent=(actual[:,:204],r[0])
        assert np.array_equal(independent[0],actual[:,:204]) and independent[1]==r[0]
    for items in ((replace(main,override=0.),peer),
                  (replace(main,surface_override='flat'),peer),
                  (replace(main,block_type_override='edge'),peer)):
        _,r=page_test.solve(im,items)
        assert not r[0].get('phase_match_period_px')
    # A second page frequency must not create a choice by processing order.
    from adaptive_screen import Lattice
    p,q=2.48,3.44
    grids=[Lattice(((1./x,1./x),(1./x,-1./x)),8,25) for x in (p,q)]
    y,x=np.mgrid[:96,:96]
    signal=sum(18.*np.cos(2*np.pi*x/t)*np.cos(2*np.pi*y/t) for t in (p,q))
    d=21.-np.maximum(abs(x-48),abs(y-48))
    for grid in grids:
        assert phase_match.detect(signal,d,d>0.,d<0.,[grid]) is not None
    assert phase_match.detect(signal,d,d>0.,d<0.,grids) is None
    rng=np.random.default_rng(525)
    for i in range(48):
        raw=np.where(d>0.,rng.normal(100.,8.,d.shape),signal)
        assert phase_match.detect(raw,d,d>0.,d<0.,grids) is None,i
    print('Phase, flat, noise, order, override and mixed-screen controls OK')


if __name__=='__main__':
    checks()
    controls()
