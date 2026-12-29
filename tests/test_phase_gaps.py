"""Ordinary boxes with weak, noisy screen islands and reliable surrounds."""
import cv2
from PIL import Image
import numpy as np
import clean_beta,engine55,phase_gaps,repair,surfaces,pixel_trace
from unittest.mock import patch
from test_page_screen import solve


def sample(kind='faint',p=2.48,angle=42.,level=4.,noise=10.,seed=13,paper=197.):
    y,x=np.indices((212,234))
    box=clean_beta.Region(117.,106.,154.,69.,angle,override=.48)
    sides,_,mask=engine55.geometry(x.shape,box.rect())
    d=np.minimum.reduce(sides)
    grid=np.cos(x*2*np.pi/p+.52)*np.cos(y*2*np.pi/p-.36)
    zone=(sides[3]<79.)&(sides[3]>8.)&(d>4.)
    truth=paper+min(30.,255.-paper)*grid
    faint=level*grid
    if kind=='flat':faint=0.*grid
    if kind=='reverse':faint=-faint
    if kind=='line':faint=-115.*(abs(x-.65*y-5.)<1.4)
    if kind=='ramp':faint=.53*(sides[3]-38.)
    if kind=='stripe':faint=level*np.cos((x+y)*2*np.pi/p+.52-.36)
    if kind=='other':faint=level*np.cos(x*2*np.pi/3.38)*np.cos(y*2*np.pi/3.38)
    truth[zone]=paper+faint[zone]
    rng=np.random.default_rng(seed)
    noise_field=rng.normal(size=x.shape)
    variation=cv2.GaussianBlur(noise_field,(0,0),.85)
    raw=truth*(1.-.48*mask)+np.where(zone,noise*variation/variation.std(),(1.+1.6*mask)*noise_field)
    im=Image.fromarray(np.clip(np.rint(raw),0,255).astype('uint8')).convert('RGB')
    return im,box,truth,zone


def pipeline():
    return sample()[:2]


def previous_blend(support,over,excess,src,tone,guard,delta):
    from local_screen import unit
    weight = support*.60*unit((over-.5)/1.5)*excess*guard*unit((252.-src)/14.)
    return np.minimum(weight,6./np.maximum(abs(delta),1.e-5))


def check_curve():
    src=np.arange(256,dtype='f')
    ones=np.ones_like(src)
    def weights(support,over,excess,tone,guard=ones,delta=ones):
        args=(support,over,excess,src,tone,guard,delta)
        return previous_blend(*args),phase_gaps._blend(*args)
    for args in ((ones,1.,ones,220.),(.05*ones,4.,ones,220.),(ones,4.,ones,246.)):
        old,new=weights(*args)
        np.testing.assert_allclose(new,old,atol=1.e-6)
    old,new=weights(ones,4.,ones,220.)
    assert np.all(new[238:252]>old[238:252]) and np.all(new[252:]==0.)
    assert np.all(np.diff(new[238:])<=0.) and new.max()<=.901
    assert not weights(ones,4.,ones*0.,210.)[1].any()
    assert not weights(ones,4.,ones,210.,guard=ones*0.)[1].any()
    _,limited=weights(ones,4.,ones,210.,delta=20.*ones)
    np.testing.assert_allclose(limited[190]*20.,9.,atol=1.e-5)


def check_one(period,angle):
    im,b,truth,zone=sample(p=period,angle=angle)
    with patch.object(phase_gaps,'propose',return_value=None):
        baseline,(previous,)=solve(im,(b,))
    with patch.object(phase_gaps,'_blend',previous_blend):
        prior,(prior_report,)=solve(im,(b,))
    audit=pixel_trace.Audit(0)
    token=pixel_trace.current.set(audit)
    try:
        out,(report,)=solve(im,(b,))
    finally:
        pixel_trace.current.reset(token)
    count=report['phase_gap_pixels']
    assert count>0 and report['phase_gap_regions']==1
    assert report['phase_pixels']==previous['phase_pixels']
    assert report['opacity_used']==previous['opacity_used']
    assert np.array_equal(out[~zone],baseline[~zone])
    changed=out!=baseline
    assert changed.sum()==count and np.max(abs(out-baseline))<=9.
    assert audit.count('phase_commit')==count
    assert audit.count('adaptive')==audit.count('phase')+count
    for key in ('phase','ink','rim','paper'):
        if audit.count(key):
            assert not np.intersect1d(audit.layers[key].indices,audit.layers['phase_commit'].indices).size
    assert prior_report['phase_gap_regions']==report['phase_gap_regions']
    errors=np.array([np.mean(abs(arr[zone]-truth[zone])) for arr in (baseline,prior,out)])
    assert errors[2]<errors[1]<errors[0],(period,angle,errors)
    return errors


def check_light_tones():
    errors=[]
    for paper in (220.,230.,238.,246.):
        for period in (2.48,2.98,3.44):
            im,b,truth,zone=sample(p=period,paper=paper)
            with patch.object(phase_gaps,'_blend',previous_blend):
                prev,_=solve(im,(b,))
            out,(report,)=solve(im,(b,))
            assert report['phase_gap_pixels']>0
            assert np.array_equal(prev[~zone],out[~zone])
            err=[float(np.mean(abs(arr[zone]-truth[zone]))) for arr in (prev,out)]
            assert err[1]<err[0],(paper,period,err)
            errors.append(err)
    print('12 light screen MAEs previous / current',np.mean(errors,axis=0).round(4))


def guards():
    from types import SimpleNamespace
    for kind in ('flat','reverse','stripe','other','line','ramp'):
        for angle in (0.,42.,87.):
            im,b,*_=sample(kind,angle=angle)
            _,(report,)=solve(im,(b,))
            assert not report.get('phase_gap_pixels'),(kind,angle)
    im,b=pipeline()
    with patch.object(phase_gaps,'propose',side_effect=AssertionError):
        for kind,surface in (('uniform','flat'),('edge',surfaces.GRID)):
            repair.restore(im,[b],surface=surface,block_type=kind)
    # Pending corrections must not overwrite later edits at the same pixels.
    pixels=np.full((5,6),182.,dtype='f')
    pos=np.nonzero(pixels>0)
    updates=[(pos,pixels[pos],np.ones(30)*.5,np.full(30,4.))]
    frame=SimpleNamespace(report={},gap_updates=updates)
    pixels[:2]+=1.
    out=phase_gaps.commit(frame,pixels)
    assert np.array_equal(out[:2],pixels[:2]) and np.all(out[2:]==184.)
    assert frame.report['phase_gap_pixels']==18


def checks():
    cv2.setNumThreads(1)
    errors=[check_one(p,a) for p in (2.48,2.98,3.44) for a in (0.,17.,42.,85.)]
    check_curve()
    check_light_tones()
    print('Whole test area MAE without fill / previous / current',np.mean(errors,axis=0).round(4))
    guards()
    print('Ordinary boxes, 12 weak-grid cases, 18 negative controls and write limits OK')


if __name__=='__main__':
    checks()
