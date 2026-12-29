"""Synthetic controls for small rectangular masks and phase validation."""
import numpy as np
import cv2
from PIL import Image
import adaptive_screen, clean_beta, engine55, phase_match, surfaces, repair, thin_strip
import test_page_screen as page
import fallback_paper
from rim_geometry import Contour
from unittest.mock import patch


def texture(kind='both',angle=30.,p=2.98,height=7.,length=27.,amplitude=35.,noise=2.):
    y,x = np.indices((128,128))
    box = clean_beta.Region(64.,64.,length,height,angle,override=.48)
    sides,_,coverage = engine55.geometry(x.shape,box.rect())
    d = np.minimum.reduce(sides)
    grid = adaptive_screen.Lattice(((1/p,1/p),(1/p,-1/p)),3,25)
    tone = amplitude*np.cos(x*2*np.pi/p+.2)*np.cos(y*2*np.pi/p-.4)
    if kind=='flat':
        tone[d>=0.] = 0.
    elif kind=='line':
        tone[d>=0.] = -70.*(abs(y[d>=0.]-64)<1.)
    elif kind=='reverse':
        tone[d>=0.] *= -1.
    elif kind=='half':
        tone[(d>=0.)&(sides[3]>length*.5)] = 0.
    truth = 180.+tone
    raw = np.rint(truth*(1.-.48*coverage)+np.random.default_rng(42).normal(size=d.shape)*noise)
    im = Image.fromarray(raw.astype('uint8')).convert('RGB')
    return im,box,d,coverage,grid,truth


def tip(kind='marks',angle=30.,width=7.,length=26.):
    shape = 92,92
    bar = (46.,46.,angle,length,width)
    sides,_,active = engine55.geometry(shape,bar)
    d,t = sides[1],sides[0]
    outer = d<4.
    src = np.where(outer,254.,169.).astype('f')
    rim = (d>-.8)&(d<2.7)&(t>=0.)&(t<width)
    if kind=='marks':
        src[rim] -= np.random.default_rng(14).choice([0.,11.,16.],int(rim.sum()),p=[.38,.42,.2])
    if kind=='line':
        src[rim&(abs(d-.4)<.6)]-=21.
    if kind=='slope':
        src[rim] -= (d[rim]+1.2)*6.
    if kind=='dots':
        y,x=np.indices(shape)
        src[outer] -= (1.+np.cos(y[outer]*2*np.pi/2.98)*np.cos(x[outer]*2*np.pi/2.98))*12.
    contour=Contour(shape,np.s_[:,:],bar,None)
    return src,active,contour,bar,d


def pipeline():
    im,box,*_ = texture(p=3.44,noise=3.5)
    return im,box


def check_phase():
    for angle in (0.,14.,30.,52.,88.):
        for name in ('both','flat','line','reverse','half'):
            im,b,d,c,g,_ = texture(name,angle)
            raw = np.asarray(im.convert('L'))
            match = phase_match.detect(raw,d,c>.95,c<=0.,[g],sides=b.rect()[3:])
            assert (match is not None)==(name=='both'),(angle,name)
            # A full match still requires both halves. A one-sided pattern
            # can now authorize writes only within its confirmed section.
            def propose(*args,proposals=None,**kwargs):
                if proposals is not None:
                    proposals.append(g)
            with patch.object(adaptive_screen,'detect',propose):
                out,(report,) = page.solve(im,(b,))
                if name=='half':
                    with patch('strip_phase.retry',return_value=None):
                        prev,_ = page.solve(im,(b,))
                    assert report['strip_phase_sections']==[True,False]
                    sides = engine55.geometry(d.shape,b.rect())[0]
                    target = (sides[3]<b.rect()[3]*.5)&(d>1.5)
                    assert np.array_equal(out[~target],prev[~target])
                    assert int((out!=prev).sum())==report['phase_pixels']>0
            expected = name in ('both','half')
            assert (report.get('screen_route')=='phase_match')==expected
            assert (report.get('phase_pixels',0)>0)==expected
    # Exercise actual detection, inversion, compositing and both the short
    # local pass and the regular primary path. The paired pass takes priority.
    errors=[]
    for p,h in ((3.44,7.),(2.98,6.38),(2.98,7.)):
        for a in (0.,30.,77.):
            im,b,d,_,_,truth = texture('both',a,p,h,noise=3.5)
            out,(report,) = page.solve(im,(b,))
            # Disable both fallback paths for the no-strip baseline. Mocking
            # compact() alone makes these boxes appear to lack deep samples.
            assert not report.get('micro_phase_pixels')
            with (patch.object(thin_strip,'compact',return_value=False),
                  patch('micro_strip.eligible',return_value=False)):
                old,_ = page.solve(im,(b,))
            if (p,h)==(2.98,7.):
                assert report['strip_phase_pixels']>0 and np.array_equal(old,out)
                continue
            assert report['phase_pixels']>0 and report['opacity_used']==.48
            core = d>1.5
            assert np.array_equal(old[~core],out[~core])
            err = [float(abs(v[core]-truth[core]).mean()) for v in (old,out)]
            assert err[1]<.8*err[0],(p,h,a,err)
            errors.append(err)
    print('Noisy strip MAE, before and after',np.mean(errors,axis=0).round(3))


def check_tips():
    for a in range(0,180,3):
        for k in ('line','slope','dots','blank'):
            src,active,contour,bar,_ = tip(k,float(a))
            lift,n = thin_strip.end_lift(src,active,contour,bar,None)
            assert not n and not np.any(lift),(a,k)
    for a in (12.,30.,47.,105.):
        src,active,contour,bar,d = tip('marks',a)
        # A disconnected highlight contributes to the bright sample count
        # but cannot itself serve as a paper anchor or get whitened.
        src[(d>8.)&(d<10.)&(active>.9)] = 250.
        report = {}
        out = fallback_paper.refine(src,src,active,contour,bar,.48,None,report)
        changed = out!=src
        assert report['fallback_edge_pixels']==changed.sum()>0
        assert ((active>0.)&(d<1.7)&(d>-.85))[changed].all()
        assert 0.<=np.min(out-src) and np.max(out-src)<=8.
        limit = np.ones_like(src)
        limit[changed] = 0.
        restricted = fallback_paper.refine(src,src,active,contour,bar,.48,limit,{})
        assert np.array_equal(restricted,src)
        previous = src.copy()
        previous[changed] -= 1.
        prior = fallback_paper.refine(previous,src,active,contour,bar,.48,None,{})
        assert np.array_equal(prior[changed],src[changed])


def checks():
    cv2.setNumThreads(1)
    assert thin_strip.compact((26.,7.)) and thin_strip.compact((7.,26.))
    assert not any(thin_strip.compact(s) for s in ((26.,8.),(7.,7.),(8.,3.),(16.,4.)))
    assert thin_strip.phase_budget((25.,7.),3.) is not None
    assert thin_strip.phase_budget((25.,7.),4.) is None
    assert thin_strip.bright_budget(86)==14 and thin_strip.bright_budget(240)==20
    check_phase()
    check_tips()
    im,box = pipeline()
    for mode,kind in [('flat','uniform'),(surfaces.GRID,'edge')]:
        with patch.object(thin_strip,'end_lift',side_effect=AssertionError), \
             patch.object(phase_match,'verify_raw',side_effect=AssertionError):
            repair.restore(im,[box],surface=mode,block_type=kind)
    print('Thin strip phase, paired precedence, tip guards and mode isolation OK')


if __name__=='__main__':
    checks()
