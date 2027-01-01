"""Known-tone tests for paired gradient measurements. No source pages needed."""
import numpy as np

from clean_beta import Region
import engine55, flat_gradient, inner_tone
from rim_geometry import Contour


def run(angle=13.,poly=False,case='ramp'):
    y,x=np.indices((152,194))
    box=Region(97.,76.,134.,38.,angle,override=.53)
    sides,_,coverage=engine55.geometry(x.shape,box.rect())
    d=np.minimum.reduce(sides)
    full=np.s_[0:152,0:194]
    q=None
    if poly:
        q=tuple(tuple(box.point(u,v)) for u,v in
                ((-1,-.55),(-.87,-1),(1,-.94),(1,.60),(.84,1),(-1,1)))
        d,coverage,_=inner_tone.geometry(q,full)
    contour=Contour(y.shape,full,box.rect(),None,q,d if poly else None)
    truth=157.+.16*x+.13*y
    ink=(abs(x-.18*y-68)<1.4)
    island=((x-110.)**2+(y-76.)**2<8.**2)
    glint=(abs(x+.30*y-135)<.7)
    if case=='step':
        truth=np.where(x<107.,142.,204.)
    if case=='curved':
        truth-=.007*(y-76.)**2
    if case=='plateau':
        truth=np.where(d>=0,truth-7.,truth)
    truth[ink]=29.
    truth[glint]=246.
    truth[island]=130.
    affected=case in ('ramp','partial','single','bright')
    alpha=.53
    error=.015+.000066*(x-97.) if affected else 0.
    if case=='bright':
        error=-error
    if case=='partial':
        error=np.where(x>105,0.,error)
    raw=np.rint(truth*(1.-coverage*(alpha+error)))
    inverse=np.minimum(raw/(1.-alpha*coverage),255.)
    write=coverage>0
    if case=='single':
        contour.sides=contour.sides[:1]
    write&=(x!=122)
    report={}
    out=flat_gradient.refine(raw,inverse,coverage,d,alpha,contour,write,report)
    changed=out!=inverse
    assert report['flat_gradient_pixels']==changed.sum()
    assert not changed[~write|ink|island|glint].any()
    if case=='partial':
        assert not changed[x>117].any()
    if case in ('ramp','partial','bright'):
        check=(d>3)&~(ink|island|glint)&write
        if case=='partial':
            check&=x<90
        err=[abs(v-truth)[check].mean() for v in (inverse,out)]
        print('Gradient',angle,poly,case,'MAE',np.round(err,3),report)
        assert err[1]<.48*err[0],err
    else:
        print('Control',angle,poly,case,report)
        assert not changed.any(),(case,report)


if __name__=='__main__':
    for angle,poly in ((0.,False),(31.,False),(63.,True)):
        run(angle,poly)
    run(28.,case='bright')
    for case in ('clean','single','step','curved','partial','plateau'):
        run(case=case)
