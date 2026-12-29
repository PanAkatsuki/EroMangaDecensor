"""Synthetic fading halftones with known gradients, strokes and edge errors."""
from unittest.mock import patch

import numpy as np
from PIL import Image

import adaptive_screen, clean_beta, engine55, gradient_rim, inner_tone, narrow_rim
import repair, surfaces
from rim_geometry import Contour


def sample(period=3.47,angle=-33.,kind='halo',width=99,polygon=False,noise=2.,loss=10.):
    shape = (170,190)
    y,x = np.indices(shape)
    box = clean_beta.Region(93.,82.,width,24.,angle,override=.47)
    grid = adaptive_screen.Lattice(((1/period,1/period),(1/period,-1/period)),25,25)
    sides,_,win = engine55.geometry(shape,box.rect())
    z,t = sides[2],sides[1]
    d = np.minimum.reduce(sides)
    if polygon:
        q = tuple(tuple(box.point(i,j)) for i,j in ((-1,-1),(.1,-.7),(1,-1),(1,1),(-1,1)))
        d,win,_ = inner_tone.geometry(q,np.s_[0:shape[0],0:shape[1]])
        contour = Contour(shape,np.s_[:,:],None,grid,q,d)
    else:
        contour = Contour(shape,np.s_[:,:],box.rect(),grid)
    u = 2.*np.pi/period
    ramp = np.tanh(z/10.)
    amplitude = 69.-21.*ramp if kind!='weak' else 10.
    truth = 178.+24.*ramp+amplitude*np.cos(u*x+.73)*np.cos(u*y-.28)
    band = np.exp(-.5*((z-1.)/.67)**2)
    fringe = np.exp(-.5*((z+1.4)/.5)**2)
    if kind=='step':
        truth -= 20.*(z>=0.)
    if kind=='line':
        truth -= 85.*np.exp(-.5*((z-.8)/.42)**2)
    if kind=='shadow':
        truth -= 10.*band
    if kind=='highlight':
        truth += 8.*fringe
    ink = abs(t-32.)<1.1
    truth[ink] = 20.
    a = truth+np.random.default_rng(545).normal(0.,noise,shape)
    if kind in ('halo','weak'):
        a += (8.*fringe-loss*band)*(~ink)
    return a,win,grid,contour,d,truth,box,ink,z


def solve(*args,**kw):
    a,win,grid,contour,d,truth,box,ink,z = sample(*args,**kw)
    report = {}
    def process(write=None):
        return narrow_rim.refine(a,a,win,box.override,grid,contour,report,write)
    with patch.object(gradient_rim,'profile',return_value=None):
        before = process()
    report.clear()
    out = process()
    changed = np.rint(out)!=np.rint(before)
    assert not changed[(d>=3.)|ink|(win<=0.)].any() and np.all(out>=before)
    assert changed.sum()==report.get('gradient_edge_pixels',0)
    if changed.any():
        write = np.zeros_like(win)
        write[:,:90] = 1.
        masked = process(write)
        assert np.array_equal(masked,np.where(write,out,a))
        again = narrow_rim.refine(a,out,win,box.override,grid,contour,{})
        assert np.array_equal(out,again)
    take = (z>.4)&(z<2.1)&(d>.4)&~ink
    return changed.sum(),np.array([np.abs((v-truth)[take]).mean() for v in (before,out)])


def page(period=3.47,angle=-33.,kind='halo'):
    raw,win,grid,contour,d,truth,box,ink,z = sample(period,angle,kind,noise=2.,loss=14.)
    im = Image.fromarray(np.rint(raw*(1.-win*box.override)).clip(0,255).astype('uint8')).convert('RGB')
    return im,box,d,truth,ink


def pipeline():
    for kind in ('halo','clean','shadow','line','step','highlight','weak'):
        im,box,d,truth,ink = page(kind=kind)
        def process():
            out,info = repair.restore(im,[box],surface=surfaces.GRID,block_type='uniform')
            return np.array(out.convert('L'),float),info[0]
        with patch.object(gradient_rim,'profile',return_value=None):
            before,baseline = process()
        after,info = process()
        changed = before!=after
        if kind!='halo':
            assert not changed.any(),kind
            continue
        assert not changed[ink|(d>=3.)].any() and np.all(after>=before)
        assert info['gradient_edge_pixels']==changed.sum()>0
        errors = [abs(a[changed]-truth[changed]).mean() for a in (before,after)]
        assert errors[1]<.6*errors[0],errors
        print('Pipeline MAE',np.round(errors,2))


def main():
    for period,angle in ((3.47,-33.),(2.99,16.),(4.12,41.),(3.44,0.),(3.22,74.)):
        n,err = solve(period,angle)
        print(period,angle,n,err.round(2))
        assert n>0 and err[1]<.6*err[0]
        for kind in ('clean','shadow','line','step','highlight','weak'):
            assert solve(period,angle,kind)[0]==0,(period,angle,kind)
    assert solve(polygon=True)[0]>0
    assert solve(width=21)[0]==0
    pipeline()


if __name__=='__main__':
    main()
