"""Mixed patches of bare paper and partial halftones, with known clean data."""
from unittest.mock import patch

import numpy as np
from PIL import Image

import adaptive_screen, clean_beta, engine55, paper_corner, phase_screen, repair, surfaces


def sample(period=2.98,angle=0.,case='drop',seed=721):
    y,x = np.indices((144,170))
    box = clean_beta.Region(85.,72.,68.,23.,angle,override=.48)
    sides,_,coverage = engine55.geometry(y.shape,box.rect())
    d = np.minimum.reduce(sides)
    v,u = sides[0],sides[3]
    r = np.abs(u-34.)+.35*(v-6.)
    area = (r<24.)&(v> -7.)&(v<22.)
    ink = (abs(r-24.)<1.)|((v>=22.)&(v<24.))|((v<=-7.)&(v> -9.))
    f = 2.*np.pi/period
    dots = np.cos(f*x+.24)*np.cos(f*y-.53)
    white = np.full_like(v,255.)
    if case=='pale':
        white = 247.+7.*dots
    if case=='ramp':
        white = np.clip(252.-.34*v,230.,255.)
    truth = np.where(area,205.+31.*dots,white)
    if case=='step':
        truth[~area&(d>0.)] = 245.
    if case=='stroke':
        truth[~area&(abs(u-5.-.1*v)<.72)] = 234.
    truth[ink] = 29.
    grid = adaptive_screen.Lattice(((1/period,1/period),(1/period,-1/period)),6,25)
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=d.shape)
    noisy = truth+noise*np.where(area,2.6+8.*coverage,.65)
    if case in ('drop','stroke'):
        noisy += np.where(~ink&~area,coverage*(-10.+4.*noise),0.)
    return noisy.clip(0,255),truth,grid,coverage,d,area,ink,box


def check(**kw):
    a,truth,grid,cov,d,dots,ink,box = sample(**kw)
    info = {}
    def adjust(limit=None):
        return paper_corner.refine(a,cov,box.rect(),np.s_[:,:],grid,limit,info)
    out = adjust()
    diff = np.rint(a)!=np.rint(out)
    assert not diff[(cov<=0.)|ink|dots].any()
    assert diff.sum()==info.get('corner_paper_pixels',0)
    if not diff.any():
        return 0
    limit = np.ones_like(cov)
    limit[:,85:] = 0.
    masked = adjust(limit)
    assert not (masked[:,85:]!=a[:,85:]).any()
    assert (out>=a).all()
    errors = [abs(z[diff]-truth[diff]).mean() for z in (a,out)]
    pencil = (truth==234.)&~dots
    if pencil.any():
        assert out[pencil].mean()<238.
    assert errors[1]<.4*errors[0],errors
    return int(diff.sum())


def page(period=2.98,angle=0.,case='drop'):
    a,truth,grid,cov,d,dots,ink,box = sample(period,angle,case)
    im = Image.fromarray(np.rint(a*(1.-cov*box.override)).astype('uint8')).convert('RGB')
    return im,box,truth,grid,cov,d,dots,ink

def evaluate(period=2.98,noise=9.,outer_noise=8.,shift=0.,votes=6,angle=-7.):
    y,x = np.indices((144,176))
    box=clean_beta.Region(88.,72.,91.,24.,angle,override=.49)
    sides,_,cov=engine55.geometry(y.shape,box.rect())
    d=np.minimum.reduce(sides)
    outer=d<0
    u,v=[2.*np.pi*z/period for z in (x,y)]
    truth=192.+36.*np.cos(u+.13+outer*shift)*np.cos(v-.4)
    rng=np.random.default_rng(131)
    src=(truth+rng.normal(size=d.shape)*np.where(d>0.,noise,np.where(d< -9.,outer_noise,2.5))).astype('f')
    fit=adaptive_screen.Lattice(((1/period,1/period),(1/period,-1/period)),votes,25)
    report={'block_type_used':'uniform'}
    updates=[]
    prev=phase_screen.refine(src,cov,[fit],box.rect(),np.s_[:,:],.49,None,report,
                              continuous=True,lite=True,interior_updates=updates)
    out=prev.copy()
    for pos,extra in updates:
        out[pos]+=extra
    valid=(d>5.)
    errors=[abs(z[valid]-truth[valid]).mean() for z in [prev,out]]
    assert not (out[d<=3]!=prev[d<=3]).any()
    return updates,errors

def pipeline():
    for p,angle in [(2.98,0.),(3.46,-21.),(4.,15.)]:
        im,box,truth,grid,cov,d,dots,ink = page(p,angle)
        def run():
            out,stats = repair.restore(im,[box],block_type='uniform',surface=surfaces.GRID)
            return np.array(out.convert('L'),float),stats[0]
        # Supply a known two-wave fit so small changes in detection cannot
        # turn this test of the white correction into a flat-mode test.
        with patch.object(adaptive_screen,'detect',return_value=grid):
            # Disable the fallback as well to retain the pre-corner baseline.
            with patch('paper_span.refine',side_effect=lambda p,*a:p), \
                 patch.object(paper_corner,'refine',side_effect=lambda p,*a:p):
                prev,_ = run()
            out,stats = run()
        diff = prev!=out
        assert not stats.get('side_paper_pixels')
        assert diff.sum()==stats['corner_paper_pixels']>0
        assert not diff[ink|dots|(cov<=0)].any()
        errors = [abs(z[diff]-truth[diff]).mean() for z in (prev,out)]
        assert errors[1]<.4*errors[0],errors
        print('Corner paper',p,angle,int(diff.sum()),np.round(errors,2))
    with patch.object(paper_corner,'refine',side_effect=AssertionError('unexpected path')):
        for kind,mode in [('edge',surfaces.GRID),('uniform','flat'),('edge','flat')]:
            repair.restore(im,[box],surface=mode,block_type=kind)


def main():
    for p,angle in [(2.98,0.),(3.46,-21.),(4.11,57.)]:
        for case in ('drop','stroke'):
            assert check(period=p,angle=angle,case=case)>0
        for case in ('clean','pale','ramp','step'):
            assert not check(period=p,angle=angle,case=case)
    for p in (2.98,3.,3.46,4.):
        updates,err = evaluate(p,outer_noise=11.)
        assert updates and err[1]<.5*err[0],err
        print('Near reference',p,np.round(err,2))
        for options in (dict(shift=1.6),dict(noise=2.5),dict(outer_noise=2.5),dict(votes=2)):
            assert not evaluate(p,**options)[0]
    pipeline()


if __name__=='__main__':
    main()
