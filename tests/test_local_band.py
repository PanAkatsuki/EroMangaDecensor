"""Faint post-filter bands with known undamaged halftones and ink."""
import numpy as np
from PIL import Image
from unittest.mock import patch

import adaptive_screen
import clean_beta
import engine55
import local_band
import repair
import surfaces
from rim_geometry import Contour


def sample(angle=32.,period=2.98,offset=.2,seed=14,kind='dip',level=12.,noise=3.,gradient=False):
    shape = (158,172)
    y,x = np.indices(shape)
    box = clean_beta.Region(83.2,78.4,112.,31.,angle,override=.48)
    bar = box.rect()
    edges,_,mask = engine55.geometry(shape,bar)
    t,d = edges[3],edges[0]
    grid = adaptive_screen.Lattice(((1/period,1/period),(1/period,-1/period)),18,25)
    contour = Contour(shape,np.s_[:,:],bar,grid)
    phi = 2.*np.pi/period
    truth = 190.-.14*(t-54.)+32.*np.cos(phi*x+.48)*np.cos(phi*y-.61)
    if gradient:
        truth += 11.*np.sin(.21*t+.44*d)+6.*np.sin(.33*d-.19*t)
    area = ((t>=16.)&(t<=72.))
    z = d-offset
    def band(width):
        return np.exp(-.5*(z/width)**2)
    if kind=='shade':
        truth -= 21.*band(2.7)
    if kind=='slope':
        truth -= 25.*np.clip((z+2.)/4.,0.,1.)
    if kind=='step':
        truth -= 19.*(d>0.)
    if kind=='line':
        truth -= 20.*band(.66)
    if kind=='thin':
        truth -= 21.*band(.23)*area
    if kind=='slash':
        truth -= 32.*np.exp(-.5*((z-.17*(t-52.))/.7)**2)
    ink = (abs(t-31.+.18*d)<.94)|(abs(t-71.-.23*d)<1.)
    truth[ink] = 50.
    loss = level*band(.68)*area*(~ink) if kind=='dip' else 0.
    rng = np.random.default_rng(seed)
    before = truth-loss+rng.normal(size=shape)*noise
    after = truth-.73*loss+rng.normal(size=shape)*noise*.72
    return box,grid,contour,mask,before,after,truth,ink,area,z


def analyse(sample,limit=None,**kw):
    box,grid,contour,mask,pre,post,*_=sample
    report={'phase_pixels':200,'edge_fit_px':[[0.,.53]]*4,**kw}
    result=local_band.refine(pre,post,mask,grid,contour,box.rect(),.48,report,limit)
    return result,report

def controls():
    total=0
    errors=[]
    for j in range(32):
        angle=(32.,78.,0.,-17.,90.,-59.,5.,15.)[j%8]
        period=(2.98,3.44,3.,4.13)[j//8]
        shift=(-.41,.05,.31)[j%3]
        for kind in ('dip','clean','line','thin','step','slope','shade','slash'):
            inputs=sample(angle,period,shift,j,kind)
            box,grid,contour,mask,pre,post,truth,ink,area,z=inputs
            out,report=analyse(inputs)
            if kind!='dip':
                assert out is post,(angle,period,kind,report)
                continue
            if report.get('local_band_pixels'):
                total+=1
                assert report['local_band_sides']==[0]
            protected=ink|(mask<=0.)|(abs(z)>3.)
            assert np.array_equal(out[protected],post[protected])
            assert (out>=post).all() and (out-post).max()<14.
            q=(abs(z)<1.)&area&~ink&(mask>0)
            errors.append([abs(x[q]-truth[q]).mean() for x in (post,out)])
            assert errors[-1][1]<=errors[-1][0],(angle,period,errors[-1])
    before,after=np.mean(errors,axis=0)
    print('Changed',total,'of 32 bands, mean absolute error',np.round([before,after],2))
    assert total>=30 and after<.55*before


def guards():
    inputs=sample()
    box,grid,contour,mask,pre,post,*_=inputs
    assert analyse(inputs)[1]['local_band_pixels']>0
    for key in ('phase_edge_pixels','segment_pixels','strip_candidate','initial_edge_selected','white_pixels'):
        assert analyse(inputs,**{key:1})[0] is post
    assert analyse(inputs,phase_pixels=0)[0] is post
    limit=np.ones_like(post)
    limit[:,71:]=0.
    out,report=analyse(inputs,limit)
    assert report.get('local_band_pixels') and np.array_equal(out[limit==0],post[limit==0])
    weak=adaptive_screen.Lattice(grid.waves,2,25)
    assert analyse((box,weak,*inputs[2:]))[0] is post


def page(angle=78.,period=2.98):
    box,grid,contour,mask,pre,post,truth,ink,area,z=sample(
        angle,period,offset=-.25,level=23.,gradient=True)
    im=Image.fromarray(np.rint(pre*(1.-mask*box.override)).clip(0,255).astype('uint8')).convert('RGB')
    return im,box,truth,ink,(abs(z)<1.)&area&~ink&(mask>0)


def pipeline(angle,period):
    im,box,truth,ink,q=page(angle,period)
    def run():
        out,stats=repair.restore(im,[box],surface=surfaces.GRID,block_type='uniform')
        return np.array(out.convert('L'),float),stats[0]
    with patch.object(local_band,'refine',side_effect=lambda before,pixels,*args:pixels):
        baseline,old=run()
    out,report=run()
    assert report['local_band_sides']==[0]
    assert report['phase_pixels']==old['phase_pixels'] and report['opacity_used']==old['opacity_used']
    assert np.array_equal(baseline[ink],out[ink])
    assert abs(out[q]-truth[q]).mean()<.8*abs(baseline[q]-truth[q]).mean()
    with patch.object(local_band,'refine',side_effect=AssertionError('unexpected band pass')):
        for kind,mode in [('edge',surfaces.GRID),('edge','flat'),('uniform','flat')]:
            repair.restore(im,[box],surface=mode,block_type=kind)


if __name__=='__main__':
    guards()
    controls()
    for a,p in ((78.,2.98),(-17.,3.44),(5.,3.1)):
        pipeline(a,p)
    print('Local edge controls, clipping, mode isolation and pipeline OK')
