"""Reference edges for weak interior halftones, strokes and clean flanks."""
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import clean_beta as api
import engine55
from adaptive_screen import Lattice
import pixel_trace
import halftone_steps
import rim_local
from rim_geometry import Contour
from test_phase_local import OPTS


def sample(w,h,p,angle,kind,seed=37):
    alpha=.68
    box=api.Region(82.,72.,w,h,angle,override=alpha)
    y,x=np.indices((144,164))
    sides,_,mask=engine55.geometry(x.shape,box.rect())
    depth=np.minimum.reduce(sides)
    grid=Lattice(((1./p,1./p),(1./p,-1./p)),0,0)
    u,v=2.*np.pi*(x+y)/p+.25,2.*np.pi*(x-y)/p-.65
    truth=173.+19.*np.cos(u)+30.*np.cos(v)
    if kind=='blank':
        truth.fill(173.)
    if kind=='shadow':
        truth-=22.*np.exp(-.5*((depth-.3)/.78)**2)
    if kind=='step':
        truth-=24.*(depth>0.)
    if kind=='ink':
        truth[abs(depth-.52)<.65]=35.
    if kind=='cross':
        truth[abs(x-.2*y-68.)<1.35]=23.
    if kind=='mismatch':
        truth[depth>0.]=346.-truth[depth>0.]
    shift=0.
    if kind in ('soft','sharp','cross','one'):
        shift=18.*np.exp(-.5*((depth+.48)/.35)**2)-33.*np.exp(-.5*((depth-.72)/.44)**2)
        if kind=='soft':
            shift=-shift
        if kind=='one':
            shift*=np.argmin(sides,axis=0)==0
    rng=np.random.default_rng(seed)
    data=np.clip(truth+shift+rng.normal(size=x.shape)*(1.4+4.*mask),0.,255.)
    frame=SimpleNamespace(rim_contour=Contour(x.shape,np.s_[:,:],box.rect(),grid),
                          keep=np.s_[:,:],writable=lambda m:m>0.,report={})
    return frame,SimpleNamespace(pixels=data,coverage=mask),grid,truth,depth,box


def direct(w,h,p,angle,kind,seed=37):
    frame,block,grid,truth,d,box=sample(w,h,p,angle,kind,seed)
    prior=block.pixels.copy()
    out=rim_local.refine(frame,block,prior,block.coverage,grid)
    changed=out!=prior
    assert np.array_equal(block.pixels,prior)
    assert changed.sum()==frame.report.get('rim_local_pixels',0)
    assert not changed[(d<=-1.36)|(d>=1.55)|(truth<30.)].any()
    if kind not in ('soft','sharp','one','cross'):
        assert not changed.any(),(w,h,p,angle,kind,seed,frame.report)
        return 0
    if kind=='one' and changed.any():
        assert frame.report['rim_local_sides']==[0]
    if changed.any():
        before=abs(prior[changed]-truth[changed]).sum()
        after=abs(out[changed]-truth[changed]).sum()
        assert after<before,(w,h,p,angle,kind,seed,before,after)
        # No rewriting another module's work or a protected overlap.
        owned=prior.copy()
        owned[::2]+=1.
        frame.writable=lambda m:np.indices(m.shape)[1]%2==0
        second=rim_local.refine(frame,block,owned,block.coverage,grid)
        assert np.array_equal(second[::2],prior[::2])
        assert np.array_equal(second[:,1::2],prior[:,1::2])
    return int(changed.sum())


def trace():
    frame,block,grid,truth,d,box=sample(15.,9.,3.395,-31.,'sharp')
    raw=np.rint(block.pixels*(1.-box.override*block.coverage))
    page=Image.fromarray(raw.astype('uint8')).convert('RGB')
    q=pixel_trace.inspect(page,[box],0,**OPTS)
    assert q.count('rim_local')==q.report['rim_local_pixels']>0
    assert q.facts['rim_local_checked']==4
    assert 'rim_local' in q.groups['rim']
    assert halftone_steps.details(q,'rim_local')[-1]
    print('tiny diagnostic',q.count('rim_local'),q.report['rim_local_sides'])


if __name__=='__main__':
    cv2.setNumThreads(1)
    for w,h in ((15.,9.),(62.,18.)):
        count=0
        for p in (2.46,3.395,4.):
            for angle in (0.,17.,-31.,57.):
                for kind in ('clean','blank','shadow','step','ink','mismatch','one','cross','soft','sharp'):
                    count+=direct(w,h,p,angle,kind)
        assert count>0
        print('signed corrections',w,h,count)
    trace()
