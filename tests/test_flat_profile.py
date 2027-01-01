"""Coverage fit on inclined soft edges, with known slopes and ink."""
import numpy as np

import clean_beta, engine55, inner_tone, flat_profile
from rim_geometry import Contour


def fixture(angle,polygon,shift,width,case):
    r=clean_beta.Region(112.3,91.4,151.,53.,angle,override=.55)
    y,x=np.indices((182,224))
    full=np.s_[0:182,0:224]
    if polygon:
        q=tuple(r.point(a,b) for a,b in ((-1.,-.86),(-.3,-1.),(1.,-.72),(.87,1.),(-.36,.68),(-1.,1.)))
        d,coverage,_=inner_tone.geometry(q,full)
        contour=Contour(d.shape,full,None,None,q,d)
    else:
        sides,_,coverage=engine55.geometry(y.shape,r.rect())
        d=np.minimum.reduce(sides)
        contour=Contour(d.shape,full,r.rect(),None)
    truth=188.+.14*x-.06*y
    line=abs(x-84.-y*.35)<1.
    if case=='shadow':
        truth-=35.*np.exp(-.5*((d-.9)/.48)**2)
    if case=='step':
        truth[d>0]-=26.
    truth[line]=12.
    transmission=1.-r.override*engine55.cdf((d-shift)/width)
    if case=='ring':
        transmission-=.059*np.exp(-.5*((d-.9)/.42)**2)
        transmission+=.046*np.exp(-.5*((d+.8)/.37)**2)
    raw=np.rint(truth*transmission).clip(0,255)
    old=np.minimum(255.,raw/(1.-r.override*coverage))
    writable=(x>32)&(coverage>0.)
    report={}
    new=flat_profile.refine(raw,old,coverage,d,r.override,contour,writable,report)
    changed=np.rint(old)!=np.rint(new)
    assert changed.sum()==report['flat_profile_pixels']
    assert not np.any(changed&(line|~writable|(abs(d)>=2.2)))
    edge=(abs(d)<1.48)&~line&writable
    return changed.sum(),np.array([abs(z-truth)[edge].mean() for z in (old,new)])


def test_profiles():
    errors=[]
    for angle,poly in ((0.,False),(15.,False),(43.,False),(-23.,True)):
        for shift,width in ((.17,.93),(-.22,.45),(.26,.55)):
            count,err=fixture(angle,poly,shift,width,'soft')
            assert count and err[1]<.50*err[0],(angle,poly,shift,width,count,err)
            errors.append(err)
        for case in ('clean','step','shadow','ring'):
            count,err=fixture(angle,poly,0.,engine55.SIGMA,case)
            assert count==0,(angle,poly,case,count,err)
    print('Flat edge profile MAE before and after',np.mean(errors,axis=0).round(3))


if __name__=='__main__':
    test_profiles()
