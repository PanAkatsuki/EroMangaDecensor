"""Known-reference tests for pale screen edges and false positives."""
import numpy as np
import engine55
import inner_tone
import pale_rim
from adaptive_screen import Lattice
from rim_geometry import Contour


from PIL import Image
import repair
import surfaces
from unittest.mock import patch
from test_page_screen import page


def make_page(period, gain):
    im,items,d,truth=page(period)
    im=np.asarray(im.convert('L'),float).copy()
    h=(gain*np.exp(-.5*((d+1.1)/.5)**2)-1.2*gain*np.exp(-.5*((d-1.15)/.68)**2))
    im[:,:truth.shape[1]]+=h*np.where(d>0.,.53,1.)
    return Image.fromarray(np.rint(im.clip(0.,255.)).astype('uint8')).convert('RGB'),items,truth,d


def integration():
    for period in (2.98,3.44,4.12):
        image,items,truth,d = make_page(period,8.)
        def solve():
            out,info = repair.restore(image,items,surface=surfaces.GRID,block_type='uniform')
            return np.asarray(out.convert('L'),float),info[0]
        with patch.object(pale_rim,'refine',side_effect=lambda a,*args:a):
            before,_ = solve()
        after,stats = solve()
        assert stats['pale_rim_pixels']>0 and stats['page_screen_peers']==2
        assert np.array_equal(before[:,truth.shape[1]:],after[:,truth.shape[1]:])
        changed = (before!=after)[:,:truth.shape[1]]
        assert changed.any() and not changed[d>=3.].any()
        errors = [abs(img[:,:truth.shape[1]]-truth)[changed].mean() for img in (before,after)]
        print('Full pipeline',period,'MAE at changed pixels',np.round(errors,2))
        assert errors[1]<errors[0]
        image,items,truth,d = make_page(period,0.)
        assert 'pale_rim_pixels' not in solve()[1]


def sample(period, polygon=False, tone=241., amplitude=9., bright=6., dark=8., noise=1.4):
    shape = (150,194)
    keep = np.s_[:,:]
    y,x = np.mgrid[:shape[0],:shape[1]]
    grid = Lattice(((1/period,1/period),(1/period,-1/period)),25,25)
    if polygon:
        q = ((42,37),(130,62),(145,91),(96,79),(45,75))
        depth,win,_ = inner_tone.geometry(q,np.s_[0:shape[0],0:shape[1]])
        contour = Contour(shape,keep,None,grid,q,depth)
    else:
        bar = (44,36,22,100,25)
        sides,_,win = engine55.geometry(shape,bar)
        depth = np.minimum.reduce(sides)
        contour = Contour(shape,keep,bar,grid)
    phase = 2*np.pi/period
    truth = tone+amplitude*np.cos(phase*x+.22)*np.cos(phase*y-.35)
    truth = np.where(abs(x-84)<2,25.,truth)
    halo = bright*np.exp(-.5*((depth+1.1)/.5)**2)-dark*np.exp(-.5*((depth-1.15)/.68)**2)
    a = (truth+halo+np.random.default_rng(48).normal(0.,noise,shape)).clip(0.,255.)
    return a,win,grid,contour,truth,depth


def main():
    for period in (2.98,3.44,4.12):
        for polygon in (False,True):
            source,win,grid,contour,truth,d = sample(period,polygon)
            orig = source.copy()
            report = {}
            out = pale_rim.refine(source,win,.48,grid,contour,report)
            assert np.array_equal(source,orig)
            changed = out!=source
            assert changed.sum()==report['pale_rim_pixels']
            assert not changed[(d>=3.)|(win<=0.)|(truth<100.)].any()
            band = (d>-1.45)&(d<2.5)&(win>0)
            err = [abs(a-truth)[band].mean() for a in (source,out)]
            print(period,'poly' if polygon else 'rect',changed.sum(),'MAE',np.round(err,2))
            assert err[1]<.72*err[0]
            write = np.zeros_like(win)
            write[:,:85] = 1.
            clipped = pale_rim.refine(source,win,.48,grid,contour,{},write)
            assert np.array_equal(clipped,np.where(write,out,source))

    for case in (dict(bright=0.,dark=0.),dict(bright=0.),dict(dark=0.),
                 dict(tone=165.),dict(amplitude=0.),dict(noise=17.)):
        source,win,grid,contour,*_ = sample(3.44,**case)
        assert pale_rim.refine(source,win,.48,grid,contour,{}) is source, case
    source,win,grid,contour,*_ = sample(3.44)
    assert pale_rim.refine(source,win,.48,None,contour,{}) is source
    for alpha in (0.,.95):
        assert pale_rim.refine(source,win,alpha,grid,contour,{}) is source
    print('Ink, mask, single lobes, clean grid, dense tone and low-confidence guards OK')


if __name__=='__main__':
    main()
    integration()
