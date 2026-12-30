"""Synthetic transmission tests for v2 automatic per-side border estimates."""
import numpy as np
import cv2
from PIL import Image
from dataclasses import replace
import algorithms
import pixel_trace
import repair
import finish_restore
import clean_beta
import engine55
import inner_tone
import frame_edit
import adaptive_border
from adaptive_screen import Lattice
from rim_geometry import Contour


def fixture(angle=13.,period=0.,case='border',poly=False,seed=22):
    rng=np.random.default_rng(seed)
    box=clean_beta.Region(105.3,87.7,144.,58.,angle,override=.47)
    y,x=np.indices((182,222))
    full=np.s_[0:182,0:222]
    sides,_,mask=engine55.geometry(y.shape,box.rect())
    d=np.minimum.reduce(sides)
    polygon=None
    if poly:
        polygon=tuple(tuple(box.point(u,v)) for u,v in
                      ((-1,-1),(-.24,-1),(-.23,-.35),(.25,-.35),(.31,-.9),(1,-.8),(1,1),(-1,.8)))
        box=frame_edit.inner_shape(box,polygon)
        d,mask,_=inner_tone.geometry(polygon,full)
    grid=None
    truth=207.+.09*x-.06*y
    if period:
        truth=truth-40.+52.*np.cos(2*np.pi*(x+.3)/period)*np.cos(2*np.pi*(y-.3)/period)
        grid=Lattice(((1/period,1/period),(1/period,-1/period)),8,10)
    contour=Contour(d.shape,full,box.rect(),grid,polygon,d if poly else None)
    ink=(abs(x-122.-.35*(y-80.))<1.22)
    border=engine55.cdf(d/.53)-engine55.cdf((d-1.9)/.53)
    covered=np.full_like(d,case=='border',bool)
    if case=='partial':
        covered=(sides[0]<3.4)&(sides[-1]>12.)&(sides[-1]<82.)
    if case=='shadow':truth-=24.*np.exp(-.5*((d-1.1)/1.8)**2)
    if case=='line':truth-=38.*np.exp(-.5*((d-.9)/.32)**2)
    if case=='step':truth-=24.*(d>.15)
    truth[ink]=18.
    trans=1.-box.override*mask-.138*border*covered
    raw=np.rint(truth*trans+rng.normal(0.,.92,d.shape)).clip(0,255)
    inverse=np.minimum(raw/(1.-box.override*mask),255.)
    return raw,inverse,mask,contour,box,truth,d,grid,ink,covered


def test_measurement():
    for a,p,poly in ((0.,0.,False),(45.,2.98,False),(13.,3.44,True),(75.,4.81,True)):
        for case in ('clean','line','step','shadow','border'):
            raw,inv,mask,contour,box,truth,d,grid,ink,area=fixture(a,p,case,poly)
            report={}
            fixed=adaptive_border.analyze_contour(raw,inv,mask,contour,box.override,report,
                                                   grid=grid,edge_hint='edge')
            change=fixed!=inv
            assert report['border_checked']>0
            if case!='border':
                assert not change.any(),(a,p,case,change.sum())
                continue
            assert not np.any(change & (ink|(abs(d)>3.4)|(mask<=0)))
            assert len(report['border_sides'])==contour.count
            assert report['border_pixels']==change.sum()
            sel=(abs(d-.89)<1.3)&~ink
            err=[abs(v-truth)[sel].mean() for v in (inv,fixed)]
            assert err[1]<.45*err[0],(a,p,err)


def test_partial():
    raw,inv,mask,contour,box,truth,d,grid,ink,area=fixture(17.,3.44,'partial')
    report={}
    fixed=adaptive_border.analyze_contour(raw,inv,mask,contour,box.override,report,
                                          grid=grid,edge_hint='uniform')
    changed=fixed!=inv
    assert report['border_sides']==[0] and changed.sum()>90
    assert changed[~area].sum()<.1*changed.sum() and not changed[ink].any()
    writable=finish_restore.available(contour,np.ones_like(changed))
    assert np.array_equal(writable,~changed)
    cut=np.indices(inv.shape)[1]<84
    cropped=adaptive_border.analyze_contour(raw,inv,mask,contour,box.override,{},grid=grid,write=cut)
    assert np.array_equal(cropped[~cut],inv[~cut])
    assert np.array_equal(cropped[cut],fixed[cut])


def test_competing_estimates():
    raw,inv,mask,contour,box,truth,d,grid,ink,area=fixture(13.,3.44)
    # The global screen and the local segment disagree on a clear grid.
    # Each candidate is formed on the same source. Never add their lifts.
    s=contour.sides[0]
    test=(s.d>.4)&(s.d<1.7)&(s.t>13)&(s.t<44)
    q=s.y[test],s.x[test]
    prior=truth.copy()
    prior[q]-=26.
    for first,second in ((8.,26.),(26.,8.)):
        a,b=prior.copy(),prior.copy()
        a[q]+=first
        b[q]+=second
        counts={}
        out=finish_restore._choose(contour,grid,prior,a,b,[],counts)
        assert counts['phase_edge_pixels']+counts['segment_pixels']==len(q[0])
        assert counts['rim_contested']==len(q[0])
        assert np.max(out-truth)<.01
        assert np.mean(abs(out[q]-truth[q]))<2.


def test_pipeline():
    for poly in (False,True):
        for period,algo in ((0.,algorithms.FLAT),(3.44,algorithms.GRID)):
            raw,inv,mask,contour,box,truth,d,grid,ink,area=fixture(13.,period,'border',poly)
            im=Image.fromarray(raw.astype('uint8'))
            t=pixel_trace.inspect(im,[box],0,algorithm=algo)
            out,(r,)=repair.restore(im,[box],algorithm=algo)
            img=np.array(out.convert('L'),float)
            assert np.array_equal(t.image[:,:,0],img[t.region])
            assert t.count('border')==r['border_pixels']>0
            assert not np.any(t.layers['border'].indices<0)
            for name in ('segment','phase_rim','balance_rim','dark_rim'):
                if t.count(name):
                    assert not np.intersect1d(t.layers['border'].indices,t.layers[name].indices).size
            use=(abs(d-.89)<1.3)&~ink
            err=[abs(v-truth)[use].mean() for v in (inv,img)]
            assert err[1]<.55*err[0],(poly,algo,err)
            if poly:
                alt=replace(box,inner_vertices=box.inner_vertices[::-1])
                reverse,_=repair.restore(im,[alt],algorithm=algo)
                assert np.array_equal(out,reverse)
            print('Automatic border',poly,algo,np.round(err,2))


if __name__=='__main__':
    cv2.setNumThreads(1)
    test_measurement()
    test_partial()
    test_competing_estimates()
    test_pipeline()
    print('Per-side transmission, crossing ink, arbitration, polygons and diagnostics OK')
