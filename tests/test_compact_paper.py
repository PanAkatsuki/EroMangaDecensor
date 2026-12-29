"""Adaptive reference strips on white paper in very thin boxes."""
from unittest.mock import patch

import cv2
import numpy as np

import engine55
import fallback_paper as fp
import halftone_steps as h
import pixel_trace
import repair
import surfaces
import ui_locale
from test_fallback_paper import check, page, sample


original = fp._anchors


def normal(src, contour, thickness, **kwargs):
    if not kwargs.get('compact'):
        yield from original(src, contour, thickness)


def pipeline():
    im,box,truth,ink,spots,depth = page(angle=29.,width=22.47,height=6.7,kind='mixed')
    options = dict(surface=surfaces.GRID,block_type='uniform')
    with patch.object(fp,'_anchors',normal):
        old,(base,) = repair.restore(im,[box],**options)
    new,(info,) = repair.restore(im,[box],**options)
    trace = pixel_trace.inspect(im,[box],0,**options)
    before,after = [np.asarray(a.convert('L'),float) for a in (old,new)]
    diff = before!=after
    assert info['period_fallback'] and info['surface_used']=='flat'
    assert info['opacity_used']==base['opacity_used'] and not base.get('fallback_pixels')
    assert not diff[ink].any() and diff.sum()==info['fallback_pixels']>0
    assert trace.facts.get('compact_sides')==trace.facts['anchors']>0
    assert trace.report==info and np.array_equal(trace.image,np.asarray(new)[trace.region])
    assert diff.sum()==sum(trace.count(k) for k in ('fallback_edge','fallback_tone','fallback_spot'))
    assert abs(after[diff]-truth[diff]).mean()<.5*abs(before[diff]-truth[diff]).mean()
    for lang in ('zh','ja','en'):
        with patch.object(ui_locale,'LANG',lang):
            for name in ('fallback','paper','fallback_tone'):
                assert h.word('compact_sides',trace.facts['anchors']) in h.details(trace,name)[-1]
    with patch.object(fp,'_anchors',side_effect=AssertionError('Unexpected paper sampling')):
        for mode,kind in [('flat','uniform'),('flat','edge'),(surfaces.GRID,'edge')]:
            repair.restore(im,[box],surface=mode,block_type=kind)
    return im,box


def matrix():
    hits = 0
    errors = []
    for angle in (0.,12.,29.,45.,90.,-67.):
        for height in (6.5,7.,7.8,8.5,9.5):
            for kind in ('mixed','speck','clean','dots','faint','stroke','step','ramp','wide',
                         'mild','hair','fade','pencil','lattice'):
                args = sample(angle,22.47,height,'paper' if kind=='pencil' else kind)
                src,mask,box,contour,depth,truth,ink,spots = args
                d,_,_,t = engine55.geometry(src.shape,box.rect())[0]
                if kind=='mild':
                    src[depth>=0.]-=4.
                elif kind=='hair':
                    src[abs(d-.5)<.62]-=8.
                elif kind=='fade':
                    src-=np.clip(1.1*d,0.,7.)
                elif kind=='pencil':
                    line = abs(t-13.5-.18*d)<.86
                    src[line]-=10.
                elif kind=='lattice':
                    src[1::4,1::4]-=17.
                result,report = check(args)
                # Compare to the ordinary windows, including when a valid
                # reference already exists on one of the other sides.
                if not report.get('fallback_pixels') and kind!='mixed':
                    continue
                with patch.object(fp,'_anchors',normal):
                    prev,_ = check(args)
                changed = np.rint(prev)!=np.rint(result)
                assert not changed[ink|(mask<=0.)].any()
                if kind=='mixed':
                    hits+=int(changed.any())
                    errors.append([abs(a-truth).sum() for a in (prev,result)])
                elif kind=='pencil':
                    assert not changed[line].any()
                elif kind!='speck':
                    assert not changed.any(),(kind,angle,height)
    assert hits>=12 and np.mean(errors,axis=0)[1]<np.mean(errors,axis=0)[0]
    print('Mixed patches improved in aggregate, changed',hits,'of',len(errors))


def clipping():
    args = sample(0.,22.47,7.8,'mixed')
    a,mask,box,contour,*_ = args
    out,info = check(args)
    assert info['fallback_pixels']>0
    with patch.object(fp,'_anchors',normal):
        assert not check(args)[1].get('fallback_pixels')
    limit = np.ones_like(mask)
    limit[:,82:]=0.
    partial,_ = check(args,limit)
    assert np.array_equal(partial[limit==0],a[limit==0])
    before = a.copy()
    before[:,82:]-=2.
    protected = fp.refine(before,a,mask,contour,box.rect(),.48,None,{})
    assert np.array_equal(protected[:,82:],a[:,82:])


if __name__=='__main__':
    cv2.setNumThreads(1)
    pipeline()
    clipping()
    matrix()
    print('Compact fallback sampling OK')
