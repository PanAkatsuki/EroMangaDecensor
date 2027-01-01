"""Synthetic signed fringe, contrast and transmission controls for adaptive halftones."""
from types import SimpleNamespace
from restoration.strategy import ScreenState
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from adaptive_screen import Lattice
from rim_geometry import Contour
import clean_beta
import engine55
import finish_restore
import halftone_steps
import phase_rim
import pixel_trace
import repair
import surfaces


def sample(period=4.8,angle=13.,case='pair',seed=91,local=False):
    box=clean_beta.Region(107.3,96.8,136.,52.,angle,override=.46,independent=False)
    y,x=np.indices((196,216))
    sides,_,coverage=engine55.geometry(x.shape,box.rect())
    d=np.minimum.reduce(sides)
    dots=54.*np.cos(2.*np.pi*(x+.2)/period)*np.cos(2.*np.pi*(y-.33)/period)
    truth=155.+.025*x+.02*y+dots
    halo=np.exp(-.5*((d-.72)/.62)**2)
    partner=np.exp(-.5*((d+.68)/.55)**2)
    if case=='shadow':
        truth-=19.*halo
    elif case=='highlight':
        truth+=22.*halo
    elif case=='step':
        truth+=28.*(d>=0.)
    elif case=='line':
        truth-=39.*np.exp(-.5*((d-.2)/.28)**2)
    elif case=='blank':
        truth.fill(164.)
    ink=(abs(x-.28*y-101.)<1.3)|(abs(y+.09*x-75.)<.85)
    truth[ink]=18.
    residual=np.zeros_like(d)
    if case in ('pair','reverse'):
        residual=(1 if case=='pair' else -1)*(.105*halo-.088*partner)*truth
    elif case in ('bright','dark'):
        residual=(1 if case=='bright' else -1)*.135*halo*truth
    elif case in ('faint','strong'):
        residual=(1 if case=='strong' else -1)*.36*halo*dots
    if local:
        residual*=((x>75)&(x<130)&(y<85))
    residual[ink]=0.
    noise=np.random.default_rng(seed).normal(0.,1.5,d.shape)
    data=truth+noise+residual
    grid=Lattice(((1./period,1./period),(1./period,-1./period)),0,0)
    return box,truth,data,d,coverage,ink,grid


def direct(*args,**kw):
    box,truth,data,d,coverage,ink,grid=sample(*args,**kw)
    full=np.s_[:,:]
    contour=Contour(d.shape,full,box.rect(),grid)
    report={}
    out=phase_rim.refine(data,data,coverage,box.rect(),full,box.override,grid,None,report,contour=contour)
    rim=(d>=-1.45)&(d<2.12)&~ink
    err=np.array([np.abs(a-truth)[rim].mean() for a in (data,out)])
    return out,data,ink,rim,report,err


CASES=((2.98,0.),(3.44,45.),(4.,72.),(4.813,13.))


def test_response():
    for case in ('pair','reverse','bright','dark','faint','strong'):
        errors=[]
        for p,angle in CASES:
            out,data,ink,rim,r,err=direct(p,angle,case)
            diff=np.rint(out)-np.rint(data)
            assert err[1]<.85*err[0],(case,p,angle,err)
            assert not diff[ink].any() and not np.any(diff[~rim & (diff<0)])
            assert r['phase_signed_windows']>0
            assert r['phase_edge_pixels']==np.count_nonzero(diff)
            assert r['phase_edge_up']==(diff>0).sum()
            assert r['phase_edge_down']==(diff<0).sum()
            if case in ('pair','reverse'):
                assert min(r['phase_edge_up'],r['phase_edge_down'])>0
            if case=='dark':
                with patch('phase_response.correct',return_value=(0,0,0)):
                    old=direct(p,angle,case)[-1]
                assert err[1]<=old[1],(p,angle,err,old)
            errors.append(err)
        print(case,'MAE',np.mean(errors,axis=0).round(3))


def test_controls():
    for case in ('clean','step','highlight','blank','shadow','line'):
        for p,angle in CASES:
            # Check the signed estimator on its own, then with the older
            # dark-only fallback for all image geometries.
            with patch.object(phase_rim,'_edge',return_value=None):
                out,data,*_=direct(p,angle,case)
                assert np.array_equal(out,data),(case,p,angle)
            out,data,ink,rim,r,err=direct(p,angle,case)
            assert np.array_equal(out[ink],data[ink])
            if case not in ('shadow','line'):
                assert np.array_equal(out,data),(case,p,angle)
            else:
                with patch('phase_response.correct',return_value=(0,0,0)):
                    old=direct(p,angle,case)[-1]
                assert err[1]<old[1],(case,err,old)


def test_late():
    box,truth,data,d,mask,ink,grid=sample()
    # A prior correction and an outer mask each own a portion of the fringe.
    write=np.indices(data.shape)[1]<153
    locked=(np.indices(data.shape)[1]<64)&(abs(d)<1.8)
    earlier=data.copy()
    earlier[locked]+=3.
    block=SimpleNamespace(pixels=earlier,coverage=mask,opacity=box.override)
    f=SimpleNamespace(report={},grid=None,verified_grid=grid,rim_contour=None,screen=ScreenState(),
                      raw=data,bar=box.rect(),keep=np.s_[:,:],writable=lambda c:write)
    actual=finish_restore.final_edges(f,block,data,mask,[])
    assert f.report['phase_edge_up'] and f.report['phase_edge_down']
    assert np.array_equal(actual[locked|~write],earlier[locked|~write])
    allowed=write & (mask>0) & ~locked
    expected=phase_rim.refine(earlier,earlier,mask,f.bar,f.keep,box.override,grid,allowed,{},
                              contour=Contour(data.shape,f.keep,f.bar,grid))
    changed=expected!=earlier
    assert np.array_equal(actual[changed],expected[changed])


def test_diagnostics():
    for case in ('pair','reverse'):
        box,truth,v,d,mask,ink,grid=sample(case=case,local=True)
        raw=np.rint(v*(1.-box.override*mask)).clip(0,255).astype('uint8')
        im=Image.fromarray(raw)
        opts=dict(block_type='uniform',surface=surfaces.GRID)
        t=pixel_trace.inspect(im,[box],0,**opts)
        result,(r,)=repair.restore(im,[box],**opts)
        assert np.array_equal(t.image[:,:,0],np.array(result.convert('L'))[t.region])
        up,down=r['phase_edge_up'],r['phase_edge_down']
        assert min(up,down)>0 and t.count('phase_rim')==up+down
        label=halftone_steps.word('signed_counts',up,down)
        assert label in halftone_steps.details(t,'phase_rim')[2]
        assert label in halftone_steps.stage_details(t,'rim')[2]


if __name__=='__main__':
    cv2.setNumThreads(1)
    test_response()
    test_controls()
    test_late()
    test_diagnostics()
    print('Signed phase fringes, contrast, controls, ownership and preview OK')
