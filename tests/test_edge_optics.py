"""Ground-truth controls for the optical inverse and the diagnostics."""
import numpy as np
from PIL import Image
import engine55, repair, pixel_trace, edge_optics, halftone_steps
from test_transmission import fixture, OPTS

def sample(poly=False, width=1.1, kind='dark', angle=19.5):
    _,r,d,_ = fixture(poly=poly, angle=angle)
    y,x=np.indices(d.shape)
    base=204.+.04*x+.015*y
    opacity=r.override
    shift, sigma = .07, .48
    mask=engine55.cdf((d-shift)/sigma)
    trans=1.-opacity*mask
    if kind=='dark':
        trans-=.117*(mask-engine55.cdf((d-shift-width)/sigma))
    if kind=='shadow':
        base-=31.*np.exp(-.5*((d-.59)/.98)**2)
    if kind=='ink':
        base[abs(d-1.)<.7]=15.
    if kind=='ring':
        trans+=.05*np.exp(-.5*((d+1.04)/.42)**2)-.063*np.exp(-.5*((d-1.13)/.42)**2)
    raw=np.rint(base*trans).clip(0,255).astype('uint8')
    return Image.fromarray(raw).convert('RGB'),r,d,base


def test_profiles():
    # Exposure, width, shift and blur must be estimated independently, not
    # all fitted as a change in the global opacity.
    d = np.linspace(-1.8,2.8,49)
    for kind in ('dark','ring'):
        for shift, blur, width in [(-.16,.38,1.15),(.22,.56,1.44)]:
            model = edge_optics.Fit(kind, shift, blur, width, .105)
            obs = edge_optics._predict(d,.62,model)
            fit = edge_optics._solve(d,obs,.62,kind,np.ones_like(d))
            assert abs(fit.sigma-blur)<.04 and abs(fit.offset-shift)<.08, fit
            assert abs(fit.width-width)<.20 and abs(fit.extra-.105)<.03, fit
            assert np.mean(abs(edge_optics._predict(d,.62,fit)-obs))<.003


def test_pipeline(poly, kind):
    page,r,d,truth = sample(poly,kind=kind)
    out,(report,) = repair.restore(page,[r],**OPTS)
    audit = pixel_trace.inspect(page,[r],0,**OPTS)
    assert np.array_equal(np.asarray(out)[audit.region],audit.image)
    assert len(report['transmission_edges'])==(5 if poly else 4)
    assert report['transmission_pixels']==audit.count('transmission')
    assert report['side_response_pixels']==audit.count('side_response')
    assert report['opacity_used']==r.override
    edges = report['transmission_edges']
    fits = [e['fit'] for e in edges if 'fit' in e]
    for e in edges:
        if 'fit' in e:
            f=e['fit']
            assert 0<=f['confidence']<=1 and f['pixels']<=e['pixels']
            assert f['width']>=0 and f['sigma']>0 and f['extra']>=0
    if kind in ('clean','shadow','ink'):
        assert not report['transmission_pixels'] and not report['side_response_pixels']
        return
    assert sum(f['kind']==kind for f in fits)>=3
    assert halftone_steps.details(audit,'transmission')[-1]
    if kind=='dark':
        assert any(f['pixels']>0 and f['kind']=='dark' for f in fits)
    pre,post = audit.pair('transmission')
    mask = np.any(pre!=post,2)
    depth = d[audit.region]
    assert not np.any(mask & ((depth<=-1.65)|(depth>=2.1)))
    error=lambda a:np.mean(abs(a[:,:,0][mask]-truth[audit.region][mask]))
    assert error(post)<error(pre)


if __name__=='__main__':
    test_profiles()
    for polygon in (False,True):
        for pattern in ('dark','ring','clean','ink','shadow'):
            test_pipeline(polygon,pattern)
    print('Adaptive optical profiles, polygons, shadow and ink controls OK')
