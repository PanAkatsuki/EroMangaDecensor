"""Controlled narrow halo, single-line, shading and clipping tests."""
from unittest.mock import patch
import repair
import surfaces
import narrow_rim,clean_beta,adaptive_screen,inner_tone
from rim_geometry import Contour
import numpy as np
from PIL import Image

def sample(period=2.985,angle=-11.35,kind='halo',seed=421,noise=3.,amplitude=60.,width=111,h=24,shift=1.32,polygon=False,loss=9.,halo=6.):
    shape=(184,200)
    y,x=np.indices(shape)
    box=clean_beta.Region(100.,92.,width,h,angle,override=.47)
    pts=((-1,-1),(.12,-.84),(1,-1),(.87,.93),(-1,1)) if polygon else ((-1,-1),(1,-1),(1,1),(-1,1))
    q=tuple(tuple(box.point(i,j)) for i,j in pts)
    d,win,_=inner_tone.geometry(q,np.s_[0:shape[0],0:shape[1]])
    grid=adaptive_screen.Lattice(((1/period,1/period),(1/period,-1/period)),24,25)
    contour=Contour(shape,np.s_[:,:],None,grid,q,d)
    u=2.*np.pi/period
    truth=173.+.045*(x-100.)+amplitude*np.cos(u*x+.8)*np.cos(u*y-.2)
    rng=np.random.default_rng(seed)
    band=np.exp(-.5*((d-shift)/.54)**2)
    if kind=='line':
        truth-=46.*np.exp(-.5*((d-.8)/.27)**2)
    if kind=='shadow':
        truth-=8.*band
    if kind=='step':
        truth-=12.*(d>0.)
    if kind=='light':
        truth+=7.*np.exp(-.5*((d+1.25)/.55)**2)
    ink=abs(x+y*.13-116.)<1.1
    truth[ink]=17.
    signal=truth.copy()
    if kind=='halo':
        signal+=(halo*np.exp(-.5*((d+1.23)/.57)**2)-loss*band)*(~ink)
    raw=signal+rng.normal(0.,noise,shape)
    return raw,win,grid,contour,d,truth,box,ink

def solve(*args,**kw):
    a,win,grid,contour,d,truth,box,ink=sample(*args,**kw)
    report={}
    out=narrow_rim.refine(a,a,win,box.override,grid,contour,report)
    take=(d>.65)&(d<2.1)&~ink
    changed=np.rint(out)!=np.rint(a)
    assert not changed[(d>=3.)|ink|(win<=0)].any() and np.all(out>=a)
    assert changed.sum()==report.get('narrow_edge_pixels',0)
    if changed.any() and kw.get('polygon'):
        write=np.zeros_like(win)
        write[:,:90]=1.
        masked=narrow_rim.refine(a,a,win,box.override,grid,contour,{},write)
        assert np.array_equal(masked,np.where(write,out,a))
        again=narrow_rim.refine(a,out,win,box.override,grid,contour,{})
        assert np.array_equal(out,again)
    return changed.sum(),np.array([np.abs((z-truth)[take]).mean() for z in (a,out)])


def page(period=3.44,angle=24.,kind='halo'):
    raw,win,grid,contour,d,truth,box,ink=sample(period,angle,kind,noise=4.,loss=16.,halo=8.)
    im=Image.fromarray(np.rint(raw*(1.-win*box.override)).clip(0,255).astype('uint8')).convert('RGB')
    return im,box,d,truth,ink


def pipeline():
    for kind in ('halo','shadow','step','line','clean'):
        im,box,d,truth,ink=page(kind=kind)
        def process():
            out,info=repair.restore(im,[box],surface=surfaces.GRID,block_type='uniform')
            return np.array(out.convert('L'),float),info[0]
        with patch.object(narrow_rim,'recover',return_value=[]):
            prev,prev_info=process()
        after,info=process()
        changed=prev!=after
        if kind!='halo':
            assert not changed.any(),kind
            continue
        assert not changed[ink|(d>=3.)].any() and np.all(after>=prev)
        assert info['narrow_edge_pixels']==changed.sum()>0 and prev_info['phase_edge_pixels']==0
        errors=[abs(a[changed]-truth[changed]).mean() for a in (prev,after)]
        assert errors[1]<errors[0]
        print('Full pipeline, MAE at changed pixels',np.round(errors,2))


def main():
    for i,(p,angle) in enumerate(((2.985,-11.4),(3.,90.),(3.44,24.),(4.12,-23.),(5.,0.))):
        for poly in (False,True):
            n,err=solve(p,angle,'halo',polygon=poly)
            assert n>0 and err[1]<.7*err[0],(p,angle,poly,err)
            print('Narrow rim',p,angle,poly,n,np.round(err,2))
            for kind in ('clean','line','shadow','step','light'):
                n,_=solve(p,angle,kind,polygon=poly)
                assert n==0,(p,angle,poly,kind,n)
    pipeline()


if __name__=='__main__':
    main()
