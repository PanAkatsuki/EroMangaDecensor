"""Fit the local tone and contrast of a fading screen across a narrow edge."""
import numpy as np
from local_screen import unit


def _fit(x,y,t,d,a,grid,ref):
    # Estimate on the flanks alone. The two primary waves may change in
    # amplitude across the edge, while the background can have curvature.
    u = (t-np.mean(t))/(.5*np.ptp(t))
    v = d/5.
    cols = [np.ones_like(t),u,v]
    f,g = np.asarray(grid.waves)
    for fx,fy in (f,g,f+g,f-g):
        arg = 2.*np.pi*(fx*x+fy*y)
        cols.extend((np.sin(arg),np.cos(arg)))
    for wave in cols[3:7]:
        cols.extend((wave*u,wave*v))
    cols.extend((u*u,u*v,v*v))
    mat = np.column_stack(cols)
    weight = ref.astype(float)
    ridge = np.diag([.001]+[.07]*10+[.6]*(len(cols)-11))
    for _ in range(3):
        wm = mat.T*weight
        beta = np.linalg.solve(wm@mat+ridge,wm@a)
        pred = (mat@beta).clip(0.,255.)
        error = pred-a
        noise = max(1.,1.48*np.median(abs(error[ref])))
        weight = ref/(1.+(error/(2.5*noise+2.))**2)
    return pred,error,noise,beta


def profile(x,y,t,d,a,grid):
    if np.ptp(t)<13.:
        return
    left,right = d< -1.95,d>2.65
    if min(left.sum(),right.sum())<22:
        return
    ref = left|right
    if (np.mean((a[ref]<45.)|(a[ref]>252.))>.19
            or min(a[left].std(),a[right].std())<17.):
        return
    pred,err,noise,beta = _fit(x,y,t,d,a,grid,ref)
    co = beta[3:7].reshape(2,2)
    amp = np.linalg.norm(co,axis=1)
    if (noise>10. or min(amp)<max(15.,2.7*noise,.66*max(amp))
            or max(amp)>66. or abs(beta[2])>26. or abs(beta[-1])>13.):
        return
    # Both lattice directions should lose contrast as the paper lightens.
    rate = np.einsum('ij,ijk->ik',co,beta[11:19].reshape(2,2,2))/amp[:,None]
    slope = beta[1:3]
    size = np.linalg.norm(slope)
    if size<8. or size>50. or np.min(-rate@slope)/size<.16*size:
        return
    if max(np.median(abs(err[side])) for side in (left,right))>7.5:
        return
    inner = (d>.2)&(d<2.18)
    outer = (d> -1.96)&(d<-.83)
    if min(inner.sum(),outer.sum())<12:
        return
    clipped = np.clip(err,-20.,20.)
    signal = clipped[inner].mean()
    fringe = -clipped[outer].mean()
    if (signal<max(3.1,.46*noise) or fringe<max(2.6,.41*noise)
            or signal+fringe<7. or np.median(err[inner])<2.
            or np.mean(abs(err[inner])>27.)>.12):
        return
    # Validate on interleaved periods and both halves of the dark band.
    folds = (np.floor((t-t.min())/grid.period).astype(int)%2)==0
    for group in (folds,~folds,d>1.,d<=1.):
        area = group&inner
        if area.sum()<5 or clipped[area].mean()<1.45:
            return
    nodes = np.arange(-.5,3.01,.5)
    levels = []
    for node in nodes:
        area = clipped[abs(d-node)<.48]
        levels.append(.6*area.mean()+.4*np.median(area) if len(area)>=5 else 0.)
    curve = np.clip(np.interp(d,nodes,levels),0.,13.)
    amount = np.maximum(0.,np.minimum(err,np.minimum(.62*curve+.55*err,1.85*curve)))
    trust = unit((a-58.)/33.)*unit((254.-a)/16.)*unit((34.-abs(err-curve))/16.)
    return amount*trust,False
