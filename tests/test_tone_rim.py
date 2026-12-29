"""Synthetic checks for no-grid edge correction and pixel attribution."""
from unittest.mock import patch
import numpy as np
from PIL import Image

import clean_beta
import engine55
import repair
import surfaces
import tone_rim
import pixel_trace
from test_fallback_paper import sample
from test_page_screen import solve


def pipeline(angle=12.,level=188.,height=14.,strength=18.):
    shape=(138,166)
    box=clean_beta.Region(82.4,69.1,36.,height,angle,override=.48)
    sides,_,mask=engine55.geometry(shape,box.rect())
    z,t=sides[0],sides[3]
    dark=strength*np.exp(-.5*((z-.86)/.68)**2)*((t>16.)&(t<29.))
    raw=np.rint((level-dark)*(1.-.48*mask))
    return Image.fromarray(raw.clip(0,255).astype('uint8')).convert('RGB'),box


def fringe():
    from rim_geometry import Contour
    for angle in (4.,-25.,38.,75.,90.):
        _,b=pipeline(angle)
        sides,_,mask=engine55.geometry((138,166),b.rect())
        z,_,_,u=sides
        contour=Contour(z.shape,np.s_[:,:],b.rect(),None)
        src=np.full(z.shape,250.)
        near=(u>=12.)&(u<=25.)
        dark=near&(z>.5)&(z<=1.5)
        src[dark]=233.
        # Do not mistake a single row of ink for a seam.
        assert np.array_equal(tone_rim.refine(src,src,mask,contour,{}),src)
        src[near&(z>=-1.6)&(z<-.6)]=255.
        old=src.copy()
        report={}
        out=tone_rim.refine(src,src,mask,contour,report)
        assert np.array_equal(old,src)
        assert np.array_equal(out!=src,dark)
        assert report['tone_rim_pixels']==int(dark.sum())
        assert np.max(out-src)<=13. and np.min(out-src)>=0.
        # Respect outer clipping, protected pixels and earlier writes.
        editable=u<18.
        cropped=tone_rim.refine(src,src,mask,contour,{},editable)
        assert np.array_equal(cropped,np.where(editable,out,src))
        assert np.array_equal(tone_rim.refine(src,out,mask,contour,{}),out)
        assert np.array_equal(tone_rim.refine(src,src,mask*0.,contour,{}),src)


# Hold the later dark pass out of the tone-only ablation. The combined
# pipeline, including the no-ink and shadow controls, is in test_dark_rim.
@patch('dark_rim.refine',new=lambda raw,ref,pixels,*args:pixels)
def controls():
    from test_contour_rim import sample as contour_sample
    for kind in ('stroke','step','wide','dots','ramp','faint','clean'):
        for angle in (-75.,-33.,0.,23.,45.):
            src,mask,_,contour,*_=sample(angle,kind=kind)
            assert tone_rim.refine(src,src,mask,contour,{}) is src,(kind,angle)
    for polygon in (False,True):
        for i in (0,2,7,10):
            for case in ('shadow','line','clean','halo'):
                im,b,truth,d,ink=contour_sample(80,43,i*7.5,0,polygon,case=case,seed=77+i)
                new,(r,)=solve(im,[b])
                n=r.get('tone_rim_pixels',0)
                if case!='halo':
                    assert not n,(case,i,polygon,n)
                if polygon and case=='halo':
                    assert n>0
                    with patch.object(tone_rim,'refine',side_effect=lambda a,p,*args:p):
                        old,_=solve(im,[b])
                    changed=old!=new
                    assert not changed[ink|(d<-.61)|(d>1.61)].any()
                    assert changed.sum()==n
                    assert abs(new-truth)[changed].mean()<abs(old-truth)[changed].mean()


def routing():
    from test_small_grid import pipeline as grid
    im,b=pipeline()
    with patch.object(tone_rim,'refine',side_effect=AssertionError('unexpected luminance correction')):
        for kind,mode in [('uniform','flat'),('edge','flat'),('edge',surfaces.GRID)]:
            repair.restore(im,[b],block_type=kind,surface=mode)
        im,b=grid()
        _,(r,)=solve(im,[b])
        assert r.get('screen_route')=='phase_match'
    # Isolate the tone pass here, then compare the full sequence to the
    # same uncorrected baseline and account for both disjoint pixel sets.
    for angle in (12.,45.,78.):
        im,b=pipeline(angle)
        with patch('dark_rim.refine',new=lambda raw,ref,p,*args:p):
            with patch.object(tone_rim,'refine',side_effect=lambda a,p,*args:p):
                old,_=solve(im,[b])
            out,(r,)=solve(im,[b])
        final,(stats,)=solve(im,[b])
        assert (final!=old).sum()==r['tone_rim_pixels']+stats.get('dark_rim_pixels',0)
        assert abs(final-188.).sum()<=abs(out-188.).sum()
        assert r['surface_used']=='flat' and r['period_fallback']
        assert (out!=old).sum()==r['tone_rim_pixels']>0
        assert abs(out-188.).sum()<abs(old-188.).sum()
        trace=pixel_trace.inspect(im,[b],0,surface=surfaces.GRID,block_type='uniform')
        assert trace.count('tone_rim')==r['tone_rim_pixels']
        assert trace.facts['tone_stable']>=trace.facts['tone_accepted']>0
        assert 'tone_rim' in trace.ran['rim']
        assert np.array_equal(final[trace.region],trace.image[:,:,0])


if __name__=='__main__':
    import cv2
    cv2.setNumThreads(1)
    fringe()
    controls()
    routing()
    print('No-grid luminance rim, stroke guards, polygon contours, clipping and diagnostics OK')
