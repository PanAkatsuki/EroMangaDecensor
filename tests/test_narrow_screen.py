"""Small strip controls for paper, phase agreement, lines and write limits."""
from unittest.mock import patch

import numpy as np
from PIL import Image

import adaptive_screen, clean_beta, engine55, narrow_screen, paper_corner, repair, surfaces


def sample(p=2.98,angle=4.,height=11.5,kind='mixed',seed=996,margin=6.,radius=21.):
    shape = (134,152)
    y,x = np.indices(shape)
    r = clean_beta.Region(76.,67.,62.,height,angle,override=.46)
    sides,_,cov = engine55.geometry(shape,r.rect())
    d = np.minimum.reduce(sides)
    t = sides[3]-31.
    v = sides[0]-.5*height
    fit = adaptive_screen.Lattice(((1/p,1/p),(1/p,-1/p)),2,25)
    f = 2.*np.pi/p
    stripe = np.abs(t)+.18*v
    ink = (abs(stripe-radius)<.94)&(abs(v)<.5*height+margin+1.)
    inside = (stripe<radius)&(abs(v)<.5*height+margin)
    shift = 1.68*(d>0.) if kind=='mismatch' else 0.
    dots = np.cos(f*x+.24+shift)*np.cos(f*y-.33)
    if kind=='single':
        dots = np.cos(f*(x+y))
    if kind=='external':
        dots = dots*(d<0.)
    if kind=='mixed_pitch':
        dots = np.where((d>0.)&(t>0.),np.cos(x*f*.81)*np.cos(y*f*.81),dots)
    truth = np.where(inside,185.+38.*dots,255.)
    if kind=='faint':
        truth[~inside] = (248.+7.*dots)[~inside]
    if kind=='step':
        truth[(d>0.)&~inside] = 240.
    if kind=='ramp':
        truth[~inside] = (251.+.38*v)[~inside].clip(0.,255.)
    if kind=='stroke':
        truth[(abs(t-26.+.15*v)<.65)&~inside] = 229.
    truth[ink] = 28.
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=d.shape)
    extra = 0. if kind=='clean' else 9.
    a = truth+noise*np.where(inside,2.8+extra*cov,.6)
    if kind in ('mixed','stroke'):
        a += np.where(~inside&~ink,cov*(-16.+7.*noise),0.)
    return a.clip(0.,255.).astype('f'),truth,fit,cov,d,inside,ink,r


def page(**kw):
    a,truth,fit,cov,d,dots,ink,r = sample(**kw)
    im = Image.fromarray(np.rint(a*(1.-r.override*cov)).astype('uint8')).convert('RGB')
    return im,r,truth,fit,cov,d,dots,ink


def evaluate(p=2.98,angle=4.,height=11.5,kind='mixed',seed=996,margin=6.):
    a,truth,fit,cov,d,dots,ink,r = sample(p,angle,height,kind,seed,margin)
    info = dict(surface_requested=surfaces.GRID)
    def process(limit=None):
        args = (cov,r.rect(),np.s_[:,:],fit,limit,info)
        b = narrow_screen.refine(a,*args)
        return b,paper_corner.refine(b,*args)
    b,out = process()
    grid = np.rint(b)!=np.rint(a)
    white = np.rint(out)!=np.rint(b)
    assert not (grid&(~dots|(d<=1.35))).any()
    assert not (white&dots).any()
    assert not ((grid|white)&(ink|(cov<=0))).any()
    limit = np.ones_like(a)
    limit[:,:76] = 0.
    _,clipped = process(limit)
    assert np.array_equal(a[limit==0.],clipped[limit==0.])
    def errors(mask):
        return (np.round([abs(arr[mask]-truth[mask]).mean() for arr in (a,out)],2)
                if mask.any() else np.zeros(2))
    return grid.sum(),white.sum(),errors(grid),errors(white)

def pipeline():
    im,r,truth,fit,cov,d,dots,ink = page(radius=15.,angle=-25.)
    def solve():
        out,stats = repair.restore(im,[r],surface=surfaces.GRID,block_type='uniform')
        return np.array(out.convert('L'),float),stats[0]
    with patch.object(narrow_screen,'refine',side_effect=lambda a,*args:a), \
         patch('paper_span.refine',side_effect=lambda a,*args:a), \
         patch.object(paper_corner,'refine',side_effect=lambda a,*args:a):
        old,base = solve()
    new,info = solve()
    diff = old!=new
    assert base['period_fallback'] and not info['period_fallback']
    assert info['opacity_used']==base['opacity_used']==r.override
    assert info['screen_votes']<4 and abs(info['strip_period_px']-2.98)<.03
    assert diff[dots].sum()==info['phase_regular_pixels']>0
    # The opposite side may have a separate white patch. Verify the
    # total against both disjoint adjustments and check each one's error.
    with patch('paper_span.refine',side_effect=lambda a,*args:a):
        corner,_ = solve()
    added = new!=corner
    assert added.sum()==info['side_paper_pixels']>0
    assert not (added & (old!=corner)).any()
    assert abs(new[added]-truth[added]).mean()<.5*abs(corner[added]-truth[added]).mean()
    assert info['strip_paper_pixels']>0
    assert diff[~dots].sum()==info['strip_paper_pixels']+info['side_paper_pixels']
    assert not diff[ink|(cov<=0.)].any()
    for mask in (diff&dots,diff&~dots):
        errors = [float(abs(im[mask]-truth[mask]).mean()) for im in (old,new)]
        print('Narrow box MAE',int(mask.sum()),np.round(errors,2))
        assert errors[1]<.75*errors[0]
    with patch.object(narrow_screen,'refine',side_effect=AssertionError('unexpected path')), \
         patch.object(paper_corner,'refine',side_effect=AssertionError('unexpected paper')):
        for kind,mode in [('edge',surfaces.GRID),('uniform','flat'),('edge','flat')]:
            repair.restore(im,[r],surface=mode,block_type=kind)



def main():
    for p,angle,h in [(2.98,4.,11.5),(3.44,21.,13.),(4.,-10.,14.),(2.97,76.,10.)]:
        def run(case):
            return evaluate(p,angle,h,case,margin=9.)
        for case in ('mixed','stroke'):
            n,w,e,q = run(case)
            print('Pitch',p,angle,case,n,w,e,q)
            assert n and w and e[1]<.68*e[0] and q[1]<.45*q[0]
        for case in ('clean','mismatch','external','mixed_pitch','single'):
            assert run(case)[:2]==(0,0),case
        for case in ('faint','ramp','step'):
            assert run(case)[1]==0,case
    for case in ('mixed','clean','step','ramp','faint'):
        a,truth,fit,cov,d,dots,ink,r = sample(kind=case)
        out = paper_corner.refine(a,cov,r.rect(),np.s_[:,:],None,None,{})
        assert np.array_equal(out[ink|dots],a[ink|dots])
        assert (not np.array_equal(a,out))==(case=='mixed')
    pipeline()


if __name__=='__main__':
    main()
