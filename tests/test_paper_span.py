"""Reference patches for short sections of white paper away from corners."""
from unittest.mock import patch

import numpy as np
from PIL import Image

import adaptive_screen, clean_beta, engine55, inner_tone, paper_span, repair, surfaces
from rim_geometry import Contour


def sample(angle=57.,period=2.98,kind='loss',width=14.,height=25.,polygon=False,seed=131):
    shape = (170,194)
    y,x = np.indices(shape)
    box = clean_beta.Region(97.,85.,101.,height,angle,override=.47)
    sides,_,cov = engine55.geometry(shape,box.rect())
    t,z = sides[3]-48.,sides[2]
    grid = adaptive_screen.Lattice(((1/period,1/period),(1/period,-1/period)),15,25)
    if polygon:
        q = tuple(tuple(box.point(i,j)) for i,j in ((-1,-1),(.15,-.6),(1,-1),(1,1),(-1,1)))
        d,cov,_ = inner_tone.geometry(q,np.s_[0:shape[0],0:shape[1]])
        contour = Contour(shape,np.s_[:,:],None,grid,q,d)
    else:
        contour = Contour(shape,np.s_[:,:],box.rect(),grid)
    f = 2.*np.pi/period
    pattern = np.cos(f*x+.37)*np.cos(f*y-.6)
    ink = (abs(abs(t)-width*.5)<.85)|(abs(z-7.)<.85)
    paper = (abs(t)<=width*.5)&(z<7.)&~ink
    truth = np.where(paper,255.,180.+48.*pattern)
    if kind=='pale':
        truth[paper] = (247.+7.*pattern)[paper]
    if kind=='ramp':
        truth[paper] = np.clip(251.-1.8*z[paper],215.,255.)
    if kind=='step':
        truth[paper&(z>0.)] = 242.
    if kind=='line':
        truth[paper&(abs(z-.7)<.48)] = 229.
    pencil = paper&(abs(t+.15*z)<.7)
    if kind=='pencil':
        truth[pencil] = 229.
    truth[ink] = 20.
    noise = np.random.default_rng(seed).normal(size=shape)
    a = truth+.75*noise
    if kind in ('loss','pencil'):
        a[paper] += ((-13.+6.*noise)*cov-17.*np.exp(-.5*(z/.52)**2))[paper]
    elif kind=='rim':
        a[paper] -= 20.*np.exp(-.5*(z[paper]/.62)**2)
    return a.clip(0.,255.).astype('f'),box,grid,contour,cov,truth,paper,pencil,z


def evaluate(with_grid=True,**kw):
    a,box,grid,contour,cov,truth,paper,pencil,z = sample(**kw)
    if not with_grid:
        grid = None
    info = {}
    out = paper_span.refine(a,cov,grid,contour,info)
    diff = np.rint(out)!=np.rint(a)
    assert not diff[~paper|(cov<=0.)].any() and (out>=a).all()
    assert diff.sum()==info.get('side_paper_pixels',0)
    if diff.any():
        write = np.zeros_like(cov)
        write[:,:97] = 1.
        clipped = paper_span.refine(a,cov,grid,contour,{},write)
        assert np.array_equal(clipped,np.where(write,out,a))
    area = paper&(z>-.5)&(z<4.2)
    err = [float(abs(arr[area]-truth[area]).mean()) for arr in (a,out)]
    return int(diff.sum()),np.round(err,2),round(float(out[pencil&area].mean()),2)


def page(**kw):
    a,box,grid,contour,cov,truth,paper,pencil,z = sample(**kw)
    raw = np.rint(a*(1.-cov*box.override)).clip(0.,255.).astype('uint8')
    return Image.fromarray(raw).convert('RGB'),box,truth,paper,cov,z


def pipeline(angle,period):
    im,box,truth,paper,cov,z = page(angle=angle,period=period)
    def solve():
        out,info = repair.restore(im,[box],surface=surfaces.GRID,block_type='uniform')
        return np.asarray(out.convert('L'),float),info[0]
    with patch.object(paper_span,'refine',side_effect=lambda a,*args:a):
        before,old = solve()
    after,new = solve()
    diff = before!=after
    assert diff.sum()==new['side_paper_pixels']>0
    assert new['opacity_used']==old['opacity_used']==box.override
    assert not diff[~paper|(cov<=0.)].any() and np.all(after>=before)
    errors = [abs(a[diff]-truth[diff]).mean() for a in (before,after)]
    assert errors[1]<.4*errors[0]
    print('Edge patch',angle,period,int(diff.sum()),np.round(errors,2))
    with patch.object(paper_span,'refine',side_effect=AssertionError('unexpected paper correction')):
        for kind,mode in [('edge',surfaces.GRID),('uniform','flat'),('edge','flat')]:
            repair.restore(im,[box],surface=mode,block_type=kind)


def dim_patch(angle,kind='loss',polygon=False):
    """White ends around a screened middle, with no usable deep paper sample."""
    shape = (146,174)
    y,x = np.indices(shape)
    b = clean_beta.Region(87.,73.,86.,26.,angle,override=.48)
    sides,_,cov = engine55.geometry(shape,b.rect())
    z = np.minimum(sides[1],sides[3])
    t = sides[0]
    if polygon:
        import frame_edit
        q = tuple(tuple(b.point(i,j)) for i,j in ((-1,-1),(0,-.6),(1,-1),(1,1),(-1,1)))
        b = frame_edit.inner_shape(b,q)
        d,cov,_ = inner_tone.geometry(q,np.s_[0:shape[0],0:shape[1]])
        contour = Contour(shape,np.s_[:,:],None,None,q,d)
    else:
        contour = Contour(shape,np.s_[:,:],b.rect(),None)
    grid = adaptive_screen.Lattice(((1/3.44,1/3.44),(1/3.44,-1/3.44)),15,25)
    phase = np.cos(2.*np.pi*x/3.44)*np.cos(2.*np.pi*y/3.44)
    paper = (z<7.3)&(t>6.)&(t<21.)
    a = np.where(paper,254.,158.+52.*phase)
    rng = np.random.default_rng(31)
    noise = rng.uniform(-7.5,7.5,shape)
    loss = np.full(shape,19.)
    if kind=='single':
        loss[sides[1]<10.]=0.
    if kind=='mismatch':
        loss[sides[1]<10.]=27.
    if kind=='dots':
        noise = 13.*phase
    dip = 0. if kind=='step' else 22.*np.exp(-.5*((z-.28)/.68)**2)
    a[paper] -= ((loss+noise)*cov+dip)[paper]
    ink = (abs(z-7.9)<.6)|(abs(t-5.25)<.75)|(abs(t-21.8)<.75)
    a[ink] = 28.
    return a.clip(0.,255.).astype('f'),b,grid,contour,cov,paper,ink,z



def paired_paper():
    import halftone_steps as steps
    import pixel_trace
    for polygon in (False,True):
        for angle in (0.,18.,-41.,68.,90.):
            for kind in ('loss','single','mismatch','step','dots'):
                a,b,grid,contour,cov,paper,ink,z=dim_patch(angle,kind,polygon)
                report={}
                out=paper_span.refine(a,cov,grid,contour,report)
                # With no frequency to check, a pale screen could pass as gray paper.
                assert paper_span.refine(a,cov,None,contour,{}) is a
                if kind!='loss':
                    assert out is a,(angle,polygon,kind)
                    continue
                changed=np.rint(out)!=np.rint(a)
                assert not changed[ink|~paper|(cov<=0.)].any()
                assert np.all(out>=a) and changed.sum()==report['side_paper_pixels']
                assert np.median(out[changed])>=250. and np.median(a[changed])<240.
                write=np.zeros_like(cov)
                write[:,:88]=1.
                partial=paper_span.refine(a,cov,grid,contour,{},write)
                assert np.array_equal(partial,np.where(write,out,a))
                if angle==18.:
                    raw=np.rint(a*(1.-cov*b.override)).astype('uint8')
                    im=Image.fromarray(raw).convert('RGB')
                    trace=pixel_trace.inspect(im,[b],0,block_type='uniform',surface=surfaces.GRID)
                    assert trace.count('span')==trace.report['side_paper_pixels']>0
                    assert trace.facts['span_paired']==trace.facts['span_candidates']==2
                    for group in ('span','paper'):
                        assert steps.word('span_pairs',2,2) in steps.details(trace,group)[-1]
                    before,after=trace.pair('span')
                    assert np.array_equal(before[~trace.owned],after[~trace.owned])


def main():
    paired_paper()
    for angle,period in [(57.,2.98),(-67.,3.46),(0.,4.),(13.,3.08)]:
        def run(**options):
            return evaluate(period=period,angle=angle,**options)
        for polygon,width in ((False,14.),(True,12.),(True,20.)):
            n,err,_ = run(polygon=polygon,width=width)
            assert n>0 and err[1]<.35*err[0],(n,err)
        for kind in ('clean','step','ramp','line','rim','pale'):
            assert run(kind=kind)[0]==0,(angle,period,kind)
            assert run(kind=kind,with_grid=False)[0]==0,(angle,period,kind)
        assert run(with_grid=False)[0]>0
        assert run(kind='pencil')[2]<235.
        pipeline(angle,period)
    print('Local paper, slanted and polygon edges, clipping, strokes and shadows OK')


if __name__=='__main__':
    main()
