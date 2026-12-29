"""Controls for locally confirmed, low-vote screens on narrow rectangles."""
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import engine55
import narrow_screen
import repair
from rim_geometry import Contour
import strip_edge
import surfaces
from test_narrow_screen import sample


def example(kind,angle=4.,seed=996,p=2.98,height=11.5,radius=21.):
    src,truth,fit,active,depth,dots,ink,box = sample(
        p,angle,height,'mixed',seed,6.,radius)
    sides,_,_ = engine55.geometry(src.shape,box.rect())
    z = sides[0]
    paper = dots&~ink
    if kind in ('dip','deep','pair'):
        pos = 1.65 if kind=='deep' else 1.05
        dip = 14.*np.exp(-.5*((z-pos)/.73)**2)
        if kind=='pair':
            dip+=11.*np.exp(-.5*((sides[2]-1.)/.78)**2)
        src[paper]-=dip[paper]
    else:
        if kind=='line':
            term = 24.*(abs(z-1.12)<.60)
        elif kind=='fine':
            term = 13.*np.exp(-.5*((z-.82)/.37)**2)
        elif kind=='step':
            term = 10.*(z>.6)
        elif kind=='ramp':
            term = np.clip(2.*(z+.1),-8.,11.)
        elif kind=='shade':
            term = 16.*np.exp(-.5*((z-1.33)/3.2)**2)
        elif kind=='ink':
            term = 135.*(abs(z-1.)<.8)
        else:
            term = np.zeros_like(z)
        src[paper]-=term[paper]
        truth[paper]-=term[paper]
    return src,truth,fit,active,depth,dots,ink,box


def check(kind,angle,seed,p=2.98,height=11.5):
    a,truth,fit,active,depth,dots,ink,box = example(kind,angle,seed,p,height)
    info = dict(surface_requested=surfaces.GRID)
    verified = []
    keep = np.s_[:,:]
    before = narrow_screen.refine(a,active,box.rect(),keep,fit,None,info,verified)
    if not verified:
        return 0,0,0.,0.
    c = Contour(a.shape,keep,box.rect(),fit)
    after = strip_edge.refine(a,before,active,c,fit,verified[0],None,info)
    change = np.rint(after)!=np.rint(before)
    assert info.get('narrow_edge_pixels',0)==change.sum()
    assert not change[ink|~dots|(active<=0.)].any(),(kind,angle,seed)
    assert not change[np.rint(a)!=np.rint(before)].any()
    assert np.max(after-before)<11.
    return 1,int(change.sum()),*(float(abs(q[change]-truth[change]).sum()) for q in (before,after))



def pipeline():
    import halftone_steps as h
    import pixel_trace
    import ui_locale
    k,angle,radius,seed,p,height = 'pair',-25.,17.,996,2.98,11.5
    src,truth,fit,active,depth,dots,ink,box = example(k,angle,seed,p,height,radius)
    im = Image.fromarray(np.rint(src*(1.-box.override*active)).clip(0,255).astype('uint8')).convert('RGB')
    options = dict(surface=surfaces.GRID, block_type='uniform')
    new,(report,) = repair.restore(im,[box],**options)
    assert report['verified_rim_sides']==2
    with patch.object(strip_edge,'refine',side_effect=lambda ref,values,*args,**kwargs:values):
        old,(prior,) = repair.restore(im,[box],**options)
    before,after = (np.asarray(a.convert('L'),float) for a in (old,new))
    diff = before!=after
    assert diff.sum()==report['narrow_edge_pixels']==report['phase_edge_pixels']>0
    assert not diff[ink|~dots|(active<=0.)].any()
    assert abs(after[diff]-truth[diff]).mean()<abs(before[diff]-truth[diff]).mean()
    assert prior['opacity_used']==report['opacity_used']==box.override
    assert prior['phase_regular_pixels']==report['phase_regular_pixels']
    trace = pixel_trace.inspect(im,[box],0,**options)
    assert trace.count('narrow')==diff.sum()
    assert trace.report==report and np.array_equal(np.asarray(new)[trace.region],trace.image)
    for step in ('strip','corner','segment','span','halo'):
        if trace.count(step):
            assert not np.intersect1d(trace.layers['narrow'].indices,trace.layers[step].indices).size
    for lang in ('en','zh','ja'):
        with patch.object(ui_locale,'LANG',lang):
            for key in ('narrow','rim'):
                assert h.word('strip_check',2,report['phase_edge_windows']) in h.details(trace,key)[-1]
    with patch.object(strip_edge,'refine',side_effect=AssertionError('unexpected rim pass')):
        for kind,mode in [('uniform','flat'),('edge','flat'),('edge',surfaces.GRID)]:
            repair.restore(im,[box],surface=mode,block_type=kind)
    return im,box


def limits():
    a,truth,fit,active,depth,dots,ink,box = example('pair',29.,996)
    info = dict(surface_requested=surfaces.GRID)
    verified = []
    keep = np.s_[:,:]
    before = narrow_screen.refine(a,active,box.rect(),keep,fit,None,info,verified)
    c = Contour(a.shape,keep,box.rect(),fit)
    def apply(mask=None,original=None):
        return strip_edge.refine(a,before,active,c,fit,verified[0],mask,info,original=original)
    full = apply()
    assert np.any(before!=full)
    mask = np.ones_like(a)
    mask[:,:76]=0.
    clipped = apply(mask)
    assert np.array_equal(clipped,np.where(mask,full,before))
    original = a.copy()
    original[:,:76]-=4.
    assert np.array_equal(apply(original=original)[:,:76],before[:,:76])
    # A weak frequency alone must never authorize a rim correction.
    for kind in ('external','single','mismatch','mixed_pitch'):
        src,_,pattern,win,_,_,_,r = sample(kind=kind)
        verified = []
        narrow_screen.refine(src,win,r.rect(),keep,pattern,None,info,verified)
        assert not verified,kind


def main():
    cv2.setNumThreads(1)
    pipeline()
    limits()
    # A line with a weak end should not pass by accumulating near-identical windows.
    assert check('line',-7.,418,2.98,13.)[1]==0
    for period,height in ((3.44,11.4),(2.98,13.)):
        for kind in ('deep','line','fine','clean','shade'):
            results = [check(kind,angle,255,period,height) for angle in (-7.,23.,51.,82.)]
            assert any(r[1] for r in results)==(kind=='deep')
    for kind in ('dip','deep','pair','clean','line','fine','step','ink','ramp','shade'):
        results = np.array([check(kind,angle,seed)
                            for angle in (0.,4.,15.,28.,45.,72.,-25.,90.)
                            for seed in (994,996,999)])
        hits = np.count_nonzero(results[:,1])
        if kind in ('dip','deep','pair'):
            assert hits>=10 and np.all(results[:,3]<=results[:,2]),kind
            assert results[:,3].sum()<.75*results[:,2].sum(),kind
        else:
            assert hits==0,kind
        print(kind,hits,'of',len(results))
    print('Verified narrow screen edges OK')


if __name__=='__main__':
    main()
