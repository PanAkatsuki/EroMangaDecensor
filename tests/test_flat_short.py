"""Short ends of small Flat boxes, local ringing, clean ink and clipped writes."""
import numpy as np

from clean_beta import Region
from rim_geometry import Contour
import engine55
import flat_restore
import inner_tone


def sample(angle, length, trapezoid, case):
    y,x=np.indices((58,66))
    box=Region(31.3,29.2,14.5,11.6 if trapezoid else length,angle,override=.57)
    sides,_,coverage=engine55.geometry(x.shape,box.rect())
    depth=np.minimum.reduce(sides)
    roi=np.s_[0:58,0:66]
    polygon=None
    if trapezoid:
        # One corner moves along the original edge. Keep the opposite end full.
        polygon=tuple(tuple(box.point(a,b)) for a,b in
                      ((-1,-1),(1,-1),(1,1),(-1,2.*length/box.h-1.)))
        depth,coverage,_=inner_tone.geometry(polygon,roi)
    contour=Contour(x.shape,roi,box.rect(),None,polygon,depth if trapezoid else None)
    t,z=sides[0],sides[3]
    end=(abs(z-depth)<.01)&(t>1.7)&(t<length-1.7)
    truth=201.+.09*x-.06*y
    ink=np.zeros_like(end)
    if case=='pen':
        ink=(z>.47)&(z<1.53)&(t>.8)&(t<length-.8)
        truth[ink]-=42.
    if case=='cross':
        ink=abs(t-.18*z-length*.5)<.92
        truth[ink]=24.
    if trapezoid and case=='ring':
        # Ink behind the end consumes some of its few inner reference pixels.
        ink=(abs(t-.12*z-.33*length)<.65)&(z>2.5)
        truth[ink]=24.
    ringing=case in ('ring','cross','clipped')
    ripple=(.040*np.exp(-.5*((depth+.82)/.42)**2)
            -.055*np.exp(-.5*((depth-.98)/.45)**2)) if ringing else 0.
    transmission=1.-box.override*coverage
    raw=np.rint(truth*(transmission+ripple))
    before=raw/transmission
    allow=coverage>0.
    if case=='clipped':
        allow&=(x+2*y)%4!=0
    report={}
    actual=flat_restore.refine(raw,before.copy(),coverage,depth,box.override,report,allow,contour=contour)
    if case=='ring' and length==8.7 and angle==-72.5:
        assert 3 in report['flat_short_sides']
        assert 3 in report['flat_seam_sides'] or 3 in report['flat_review_sides']
        assert 0 not in report['flat_short_sides'] and 2 not in report['flat_short_sides']
        if trapezoid:
            assert 1 not in report['flat_short_sides']
    assert np.array_equal(actual[~allow],before[~allow])
    if ringing and ink.any():
        assert np.array_equal(actual[ink],before[ink])
    if not ringing:
        assert np.abs(actual-truth).max()<2.
        return
    if case=='clipped':
        assert np.any(end & ~allow & (abs(depth)<1.5))
        return np.any(actual!=before)
    if case=='cross':
        return
    masks=(end&(depth>.40)&(depth<1.66),end&(depth> -1.40)&(depth<-.30))
    return np.array([[abs(values-truth)[mask].mean() for mask in masks]
                     for values in (before,actual)])


if __name__=='__main__':
    for trapezoid in (False,True):
        for length in (7.2,8.7,9.6):
            errors=[]
            active=False
            for angle in (-72.5,-41.,0.,13.,29.,48.,68.,90.):
                for case in ('clean','pen','cross'):
                    sample(angle,length,trapezoid,case)
                active|=sample(angle,length,trapezoid,'clipped')
                errors.append(sample(angle,length,trapezoid,'ring'))
            before,after=np.mean(errors,axis=0)
            print('trapezoid' if trapezoid else 'rectangle',length,
                  'inner/outer MAE',before.round(2),'->',after.round(2))
            assert active
            assert np.all(after<.65*before),(length,trapezoid,before,after)
