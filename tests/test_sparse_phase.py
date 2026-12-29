"""Small references must agree across both axes and both spatial halves."""
import cv2
import numpy as np
import adaptive_screen as spectral
import phase_screen
import phase_strength as strength
from types import SimpleNamespace


def simulate(period,seed=70,noise=9.,shift=0.,width=16,height=5,votes=6,rotate=False):
    y,x=np.indices((81,113))
    depth=np.minimum(34.-abs(x-56),12.-abs(y-40)).astype('f')
    if rotate:
        x,y=x.T,y.T
        depth=depth.T
    fit=spectral.Lattice(((1/period,1/period),(1/period,-1/period)),votes,25)
    reference=(x>=47)&(x<47+width)&(y<26)&(y>=26-height)
    # One connected sliver of comparable paper remains outside. Both
    # directions are required, even when the long side has many matches.
    rng=np.random.default_rng(seed)
    angle=np.where((x>=47+width//2)&(depth<0),shift,0.)
    u,v=[2*np.pi*z/period for z in (x,y)]
    truth=192.+42.*np.cos(u+.13+angle)*np.cos(v-.4)
    sigma0=np.where(depth>0,noise,2.5)
    src=(truth+rng.normal(size=x.shape)*sigma0).astype('f')
    fade=(depth>1).astype('f')
    pairs=phase_screen.offsets(fit,lite=True)
    _,_,coeff,sigma,background,amp=strength._measure(src,fit,depth<-4,.6,continuous=True,lite=True)
    delta=phase_screen._average(src,np.ones_like(src),pairs,coeff,sigma,background,period,lite=True)
    baseline=np.zeros_like(src)
    trace=SimpleNamespace(facts={})
    report={}
    target=strength.calibrate(src,depth,fade,fit,pairs,coeff,sigma,amp,baseline,delta,
                              reference,.6,report,trace)
    changed=target>0.
    assert not changed[depth<=3.].any() and target.max()<=1.
    error=[float(abs(z[changed]-truth[changed]).mean()) for z in (src,src+target*delta)] if changed.any() else []
    return trace.facts,error


def main():
    cv2.setNumThreads(1)
    ratios=[]
    for period in (2.98,3.,4.):
        for width,height in ((16,5),(23,4),(20,5)):
            for rotate in (False,True):
                for seed in range(70,75):
                    f,errors=simulate(period,seed,width=width,height=height,rotate=rotate)
                    assert errors and errors[1]<.6*errors[0], (period,seed,f,errors)
                    ratios.append(errors[1]/errors[0])
    for options in (dict(shift=1.3),dict(noise=2.5),dict(width=25,height=3),
                    dict(width=7,height=5),dict(votes=2),dict(width=30,height=3)):
        for rotate in (True,False):
            f,errors=simulate(2.98,rotate=rotate,**options)
            assert not errors, (options,f)
    for period in (3.44,4.5):
        facts,errors=simulate(period)
        assert not errors and facts['phase_limit']=='pairs'
    print(len(ratios),'noisy strips, mean error ratio',round(float(np.mean(ratios)),3))
    print('Clean, thin, shifted, short and unconfirmed controls OK')


if __name__=='__main__':
    main()
