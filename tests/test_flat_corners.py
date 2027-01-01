"""Tip recovery on known ramps, including small rotated rectangles."""
import numpy as np
from PIL import Image
import engine55
import clean_beta as app
import flat_corners, pixel_trace, repair
from rim_geometry import Contour


def fixture(angle,w,h,case):
    y,x=np.indices((172,182))
    box=app.Region(91.3,86.3,w,h,angle,override=.56)
    sides,_,cov=engine55.geometry(y.shape,box.rect())
    distance=np.sort(np.array(sides),axis=0)
    d=distance[0]
    truth=205.+.07*x-.04*y
    ink=abs(sides[3]-.31*sides[0]-w*.5)<1.3
    truth[ink]=28.
    extra=.04*np.exp(-.5*((d+.8)/.41)**2)-.052*np.exp(-.5*((d-1.1)/.41)**2)
    if case=='clean':
        extra=0.
    if case=='half':
        extra*=sides[3]<w*.5
    observed=truth*(1.-box.override*cov+extra)
    im=Image.fromarray(np.rint(observed).clip(0,255).astype('uint8'))
    pic,(r,)=repair.restore(im,[box],algorithm='flat')
    err=abs(np.asarray(pic.convert('L'),float)-truth)
    assert r['flat_corners_checked']>=r['flat_corners_windows']
    if case=='clean':
        assert r['flat_corners_pixels']==0
    else:
        trace=pixel_trace.inspect(im,[box],0,algorithm='flat')
        assert np.array_equal(trace.image,np.array(pic)[trace.region])
        assert trace.count('flat_corners')==r['flat_corners_pixels']
        if trace.count('flat_corners'):
            ids=trace.layers['flat_corners'].indices
            assert not ink[trace.region].ravel()[ids].any()
            if case=='half':
                assert (sides[3][trace.region].ravel()[ids]<w*.5+2).all()
    ring=(d>.4)&(d<1.7)&~ink
    groups=(distance[1]<=2.5,(distance[1]>2.5)&(sides[1]==d))
    return [np.mean(err[mask&ring]) for mask in groups]


def ownership():
    shape=(81,123)
    b=app.Region(54.,39.,77.,13.,27.,override=.56)
    sides,_,cov=engine55.geometry(shape,b.rect())
    d=np.minimum.reduce(sides)
    contour=Contour(shape,np.s_[:,:],b.rect(),None)
    y,x=np.indices(shape)
    protect=x%4==1
    write=(x%4!=2)&~protect&(cov>0)
    extra=.04*np.exp(-.5*((d+.8)/.41)**2)-.052*np.exp(-.5*((d-1.1)/.41)**2)
    raw=204.*(1.-b.override*cov+extra)
    base=raw/(1.-b.override*cov)
    report={}
    out=flat_corners.refine(raw,base,base,d,cov,b.override,contour,write,protect,report)
    assert np.array_equal(out[~write],base[~write])
    assert report['flat_corners_pixels']==np.count_nonzero(out!=base)>0


if __name__=='__main__':
    ownership()
    for w,h in ((104,28),(44,11)):
        for case in ('clean','ring'):
            a=np.array([fixture(j,w,h,case) for j in (0,7,21,36,45,53,77,90)])
            print(case,w,h,'tip/short side MAE',a.mean(0).round(2))
            assert a.mean(0)[0]<(2. if case=='ring' else 1.)
            assert a.mean(0)[1]<1.
        fixture(27,w,h,'half')
