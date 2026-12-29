"""Compare single-pass regularity correction against the same filter with no extra weight."""
import clean_beta,repair,surfaces,engine55,phase_strength
from unittest.mock import patch
import numpy as np
from PIL import Image
def example(pitch=2.98,phase=0,angle=-35,noise=8,extra=12,alpha=.47,tilt=0):
    y,x=np.indices((158,186))
    radians=np.radians(tilt)
    c,s=np.cos(radians),np.sin(radians)
    u,v=2*np.pi*(c*x+s*y)/pitch+.17*phase,2*np.pi*(c*y-s*x)/pitch+.21*phase
    # True secondary harmonics raise a single-frequency residual even on a clean grid.
    truth=154+61*np.cos(u)*np.cos(v)+extra*np.cos(2*u+.38)*np.cos(2*v+.22)
    line=abs(y-.4*x-36)<1.
    truth[line]=22.
    r=clean_beta.Region(93,79,106,26,angle,estimate=alpha,override=alpha)
    edges,_,mask=engine55.geometry(truth.shape,r.rect())
    depth=np.minimum.reduce(edges)
    rng=np.random.default_rng(101+phase)
    noisy=truth+rng.normal(size=truth.shape)*(3.+(noise-3.)*mask)
    im=Image.fromarray(np.rint((noisy*(1.-alpha*mask)).clip(0,255)).astype('uint8'))
    return im,r,truth,line,depth
def run(ex):
    im,r,truth,line,depth=ex
    def solve():
        out,m=repair.restore(im,[r],surface=surfaces.GRID,block_type='uniform')
        return np.asarray(out.convert('L'),dtype=float),m[0]
    with patch.object(phase_strength,'calibrate',side_effect=lambda *a:a[8]):
        old,_=solve()
    new,m=solve()
    valid=(depth>3)&~line
    assert np.array_equal(new[depth<=3],old[depth<=3]) and np.array_equal(new[line],old[line])
    return m.get('phase_regular_pixels',0),np.mean(abs(old-truth)[valid]),np.mean(abs(new-truth)[valid])

def main():
    # Independent pitches with strong higher harmonics and known ground truth.
    for pitch in (4.,4.5):
        count,old,new=run(example(pitch,1,noise=7,extra=24))
        assert count>100 and new<old*.85, (count,old,new)
        print('Pitch',pitch,'pixels',count,'MAE',round(old,2),round(new,2))
    # No excess residual, and a case already handled by the normal phase filter.
    for noise in (3,11):
        count,old,new=run(example(2.98,1,noise=noise,extra=12))
        assert not count and old==new
    im,r,*_=example(4.,1,noise=7,extra=24)
    with patch.object(phase_strength,'calibrate',side_effect=AssertionError('unexpected path')):
        for kind,mode in (('edge',surfaces.GRID),('uniform','flat'),('uniform',surfaces.V16)):
            repair.restore(im,[r],surface=mode,block_type=kind)
    print('Regular screens, unchanged lines and edge bands, and route isolation OK')


if __name__=='__main__':
    main()
