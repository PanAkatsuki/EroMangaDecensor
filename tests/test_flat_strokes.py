"""Bounded recovery of falsely guarded seam pixels, with ink controls."""
import numpy as np

from clean_beta import Region
from rim_geometry import Contour
import engine55, flat_detail, flat_strokes


def check(angle,case,slope=.41):
    shape=(164,202)
    box=Region(100.3,81.7,125.,35.,angle,override=.54)
    y,x=np.indices(shape)
    sides,_,cov=engine55.geometry(shape,box.rect())
    d=np.minimum.reduce(sides)
    u=sides[3]-box.w*.5
    v=sides[0]-box.h*.5
    contour=Contour(shape,np.s_[0:164,0:202],box.rect(),None)
    truth=185.+.13*x-.06*y
    # Include ink lighter than the hard intensity floor; those pixels
    # must still be protected when they align across the transition.
    black=abs(u+30.-.18*v)<1.35
    gray=abs(u-26.+slope*v)<1.2
    ink=black|gray
    truth[black]=28.
    truth[gray]-=25.
    if case=='pen':
        parallel=(d>.41)&(d<1.53)&~ink
        truth[parallel]-=37.
    alpha=box.override
    echo=.037*np.exp(-.5*((d+.84)/.46)**2)-.055*np.exp(-.5*((d-1.)/.46)**2)
    if case in ('pen','clean'):
        echo=0.
    raw=np.rint(truth*(1.-alpha*cov+echo)).clip(0,255)
    base=np.minimum(raw/(1.-alpha*cov),255.)
    # Deliberately over-mark two short runs, emulating a conservative
    # detector around an interrupted line at the rim.
    actual=flat_detail.lines(base,d,2.)
    missed=(abs(u)<1.85)&(d>.38)&(d<1.65)
    guard=actual|ink|missed
    if case=='pen':
        guard|=parallel
    allow=(cov>0)&(x%7!=1)
    done=(abs(d)<2.)&allow&~guard
    final=base.copy()
    if case!='isolated':
        final[done]=truth[done]
    report={}
    save=[a.copy() for a in (base,final,raw,guard,allow)]
    out=flat_strokes.refine(raw,base,final,alpha,contour,allow,guard,report)
    for prior,after in zip(save,(base,final,raw,guard,allow)):
        assert np.array_equal(prior,after)
    changed=out!=final
    assert not changed[~allow|~guard|ink].any(),(angle,case,changed[ink].sum())
    assert report['flat_strokes_pixels']==changed.sum()
    assert report['flat_strokes_hard']+report['flat_strokes_soft']==(allow&guard).sum()
    assert report['flat_strokes_checked']>=report['flat_strokes_windows']
    if case=='ring':
        target=allow&missed
        assert changed[target].any(),(angle,report)
        err=[np.mean(abs(z-truth)[target]) for z in (final,out)]
        assert err[1]<err[0]
        assert np.max(out-final)<=14.
        return err
    assert not changed.any(),(case,angle,report)


if __name__=='__main__':
    errs=[]
    for a in (0.,14.,35.,45.,68.,90.):
        for case in ('pen','isolated','clean'):
            check(a,case)
        errs.append(check(a,'ring'))
        # Oblique pen lines close to a corner can lack a second shoulder.
        for slope in (1.5,2.,2.5,3.):
            check(a,'ring',slope)
    print('Guarded seam MAE before/after',np.round(np.mean(errs,axis=0),3))
