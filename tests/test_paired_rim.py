"""Synthetic narrow screens with crossing lines and known edge losses."""
from unittest.mock import patch

import numpy as np
from PIL import Image

import adaptive_screen, clean_beta, engine55, paired_rim, repair, surfaces
from rim_geometry import Contour


def sample(angle=32.,period=2.98,height=8.65,kind='dip',seed=362,noise=5.,width=40.):
    shape = (124,146)
    y,x = np.indices(shape)
    box = clean_beta.Region(73.2,62.1,width,height,angle,override=.48)
    sides,_,cov = engine55.geometry(shape,box.rect())
    t,d = sides[3],np.minimum.reduce(sides)
    grid = adaptive_screen.Lattice(((1/period,1/period),(1/period,-1/period)),18,25)
    contour = Contour(shape,np.s_[:,:],box.rect(),grid)
    f = 2.*np.pi/period
    truth = 213.-.36*(t-width*.5)+27.*np.cos(x*f+.34)*np.cos(y*f-.23)
    ink = (abs(t-.26*width+.13*sides[0])<.85)|(abs(t-.75*width-.15*sides[0])<.89)
    truth[ink] = 52.
    if kind=='line':
        truth -= 27.*np.exp(-.5*(d/.25)**2)
    if kind=='step':
        truth -= 18.*(d>0.)
    if kind=='shade':
        truth -= 22.*np.exp(-.5*((d-2.2)/1.8)**2)
    if kind=='single':
        truth -= 23.*np.exp(-.5*(sides[0]/.63)**2)
    src = truth + np.random.default_rng(seed).normal(size=shape)*(1.1+cov*noise)
    if kind=='dip':
        loss = 19.*np.exp(-.5*((sides[0]-.07)/.65)**2)
        loss += 14.*np.exp(-.5*((sides[2]+.10)/.65)**2)
        src -= loss*(~ink)
    return src.clip(0.,255.),cov,grid,contour,box,d,truth,ink


def page(**kwargs):
    src,cov,grid,contour,box,d,truth,ink=sample(**kwargs)
    raw=np.rint(src*(1.-box.override*cov)).astype('uint8')
    return Image.fromarray(raw).convert('RGB'),box,truth,d,cov,ink


def direct(angle,period,kind,noise):
    src,cov,grid,contour,box,d,truth,ink=sample(angle,period,kind=kind,noise=noise)
    def test(fit=grid,limit=None):
        info={'block_type_used':'uniform'}
        im=paired_rim.refine(src,cov,fit,contour,box.rect(),np.s_[:,:],box.override,info,limit)
        return im,info
    after,info=test()
    assert np.array_equal(after[ink|(cov<=0.)],src[ink|(cov<=0.)])
    if kind!='dip':
        assert not info.get('paired_rim_pixels'),(kind,angle,info)
        if noise==0.:
            assert np.array_equal(src,after),(kind,angle,info)
        return
    assert info.get('paired_rim_pixels'),angle
    limit=np.zeros_like(src)
    limit[:,:73]=1.
    masked,_=test(limit=limit)
    assert np.array_equal(masked[limit==0.],src[limit==0.])
    weak=adaptive_screen.Lattice(grid.waves,2,grid.windows)
    assert np.array_equal(test(weak)[0],src)


def pipeline(angle,period):
    im,box,truth,d,cov,ink=page(angle=angle,period=period)
    def solve():
        out,stats=repair.restore(im,[box],surface=surfaces.GRID,block_type='uniform')
        return np.array(out.convert('L'),float),stats[0]
    with patch.object(paired_rim,'refine',side_effect=lambda a,*args,**kwargs:a):
        old,baseline=solve()
    new,report=solve()
    assert report.get('paired_rim_pixels') and report.get('strip_phase_pixels'),(angle,period)
    assert report['opacity_used']==baseline['opacity_used']==box.override
    assert np.array_equal(old[ink|(cov<=0.)],new[ink|(cov<=0.)])
    for use in ((abs(d)<1.)&~ink,(d>1.8)&~ink):
        err=[abs(a[use]-truth[use]).mean() for a in (old,new)]
        assert err[1]<.55*err[0],(angle,period,err)
        print('Strip',angle,period,int(use.sum()),np.round(err,2))
    with patch.object(paired_rim,'refine',side_effect=AssertionError('unexpected strip pass')):
        for kind,mode in [('edge',surfaces.GRID),('uniform','flat'),('edge','flat')]:
            repair.restore(im,[box],surface=mode,block_type=kind)
        other,wide,*_=page(angle=angle,period=period,height=5.*period)
        repair.restore(other,[wide],surface=surfaces.GRID,block_type='uniform')


def texture_only():
    src,cov,grid,contour,box,d,truth,ink=sample(kind='clean',noise=7.)
    info={'block_type_used':'uniform'}
    out=paired_rim.refine(src,cov,grid,contour,box.rect(),np.s_[:,:],.48,info)
    core=(d>1.7)&~ink
    assert not info.get('paired_rim_pixels') and info.get('strip_phase_pixels')
    assert abs(out[core]-truth[core]).mean()<.7*abs(src[core]-truth[core]).mean()
    wrong=adaptive_screen.Lattice(((.22,.22),(.22,-.22)),18,25)
    check=paired_rim.refine(src,cov,wrong,contour,box.rect(),np.s_[:,:],.48,{'block_type_used':'uniform'})
    assert np.array_equal(src,check)



def single_edge(angle,period,height,index,offset):
    src,cov,grid,contour,box,d,truth,ink=sample(angle,period,height,kind='clean',noise=4.)
    sides=engine55.geometry(src.shape,box.rect())[0]
    z=sides[index]-offset
    along=(sides[1]>0.)&(sides[3]>0.)
    src -= 18.*np.exp(-.5*(z/.65)**2)*along*(~ink)
    report={'block_type_used':'uniform'}
    with patch.object(paired_rim,'_texture',side_effect=lambda pixels,*args:pixels):
        out=paired_rim.refine(src,cov,grid,contour,box.rect(),np.s_[:,:],.48,report)
    assert report.get('strip_edge_sides')==[index],(angle,period,height,index,offset,report)
    protected=(cov<=0.)|ink|(sides[2-index]<2.)
    assert np.array_equal(src[protected],out[protected])
    q=along&~ink&(abs(z)<.95)&(cov>0.)
    assert abs(out[q]-truth[q]).mean()<.65*abs(src[q]-truth[q]).mean()


def adaptive():
    for index in (0,2):
        for height in (8.89,9.,9.18):
            single_edge(32.,2.98,height,index,0.)
        single_edge(-24.,3.46,10.6,index,-.39)
    for height,period,expected in [(10.,3.46,True),(10.,2.6,False),(6.,3.,False),(9.,4.5,False)]:
        src,cov,grid,contour,box,*_=sample(period=period,height=height)
        assert paired_rim.candidate(src,cov,grid,box.rect(),np.s_[:,:],.48,{})==expected


def ordinary_phase():
    # The existing dot pass should still be used when the edge test abstains.
    for kind in ('dip','clean'):
        im,box,truth,d,cov,ink=page(angle=32.,height=9.18,kind=kind)
        def solve():
            out,stats=repair.restore(im,[box],surface=surfaces.GRID,block_type='uniform')
            return np.array(out.convert('L'),float),stats[0]
        with patch.object(paired_rim,'refine',side_effect=lambda a,*args,**kw:a):
            old,baseline=solve()
        if kind=='clean':
            # Simulate an inconclusive edge measurement after inversion.
            with patch.object(paired_rim,'fit_side',return_value=None):
                new,report=solve()
        else:
            new,report=solve()
        assert report['strip_candidate']
        assert report['phase_pixels']==baseline['phase_pixels']>0
        if kind=='dip':
            assert report['paired_rim_pixels']>0
            q=(abs(d)<1.)&~ink
            assert abs(new[q]-truth[q]).mean()<abs(old[q]-truth[q]).mean()
            assert np.array_equal(old[ink|(d>3.)],new[ink|(d>3.)])
        else:
            assert np.array_equal(old,new)


def main():
    ordinary_phase()
    adaptive()
    texture_only()
    for angle,period in ((32.,2.98),(0.,3.),(90.,2.98),(-24.,3.46),(15.,3.44),(56.,3.07)):
        direct(angle,period,'dip',5.)
        for kind in ('line','clean','single','shade','step'):
            direct(angle,period,kind,0.)
        pipeline(angle,period)
    print('Paired strips, phase, ink, steps, single edges and clipping OK')


if __name__=='__main__':
    main()
