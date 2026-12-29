from ui_locale import tr
"""合成底色、网纹和邻近墨线。只比较灰度信号，包含无残留对照。"""
from dataclasses import replace
from unittest.mock import patch
import cv2
import numpy as np
from PIL import Image
import clean_beta as api
import segment_rim,surfaces,inner_tone,frame_edit,polyshape,modes
from test_adaptive_screen import solve


def fixture(angle=5.,pitch=3.44,tone=245.,defect=True,inside=True,pattern=False,shape=False,case='plain',seed=31):
    y,x=np.mgrid[:158,:192]
    r=api.Region(96.,79.,80.,21.,angle,override=.46,independent=True)
    q=((-1,-1),(1,-1),(1,1),(-1,1))
    if shape:
        q=((-1,-1),(-.6,-1),(-.12,-.4),(.3,-.8),(1,-1),(1,1),(-1,1))
    q=tuple(tuple(r.point(i,j)) for i,j in q)
    if shape:r=frame_edit.inner_shape(r,q)
    depth,mask,_=inner_tone.geometry(q,np.s_[0:158,0:192])
    u,v=r.axes()
    t=u[0]*(x+.5-r.x)+u[1]*(y+.5-r.y)
    z=.5*r.h-v[0]*(x+.5-r.x)-v[1]*(y+.5-r.y)
    wave=np.cos(2*np.pi*(x+.11)/pitch)*np.cos(2*np.pi*(y+.37)/pitch)
    ref=158.+78.*wave
    if not pattern:
        ref=np.where(abs(t)<17.,tone+.07*t,ref)
    distance=4.95+.38*np.cos(t/5.)
    ink=(abs(z-(distance if inside else -distance))<.92)&(abs(t)<20.)
    ink|=(abs(t-14+.3*z)<1.05)&(abs(z)<12)
    if case=='line':
        ref-=48.*np.exp(-.5*((z-.22)/.32)**2)
    if case=='shadow':
        ref-=15.*np.exp(-.5*((z-.24)/1.12)**2)
    if case=='step':
        ref=np.where(z>0.,ref-31.,ref)
    ref[ink]=11.
    noise=np.random.default_rng(seed).normal(0.,1.1,size=t.shape)
    halo=.185*np.exp(-.5*((z-.88)/.72)**2)*(abs(t)<14.) if defect else 0.
    raw=ref*(1.-mask*r.override)*(1.-halo)+noise
    im=Image.fromarray(np.clip(np.rint(raw),0,255).astype('uint8'))
    band=(abs(t)<11.)&(z>=.25)&(z<=1.75)
    return im,r,ref,band,ink,depth

CASES=((4.,3.44,247.,True,False),(29.,3.08,210.,True,False),(-35.,4.52,246.,False,False),
       (0.,3.,245.,True,False),(12.,3.6,219.,True,True),(65.,3.44,245.,False,True))


def compare():
    for angle,period,tone,inside,shape in CASES:
        kwargs=dict(angle=angle,pitch=period,tone=tone,inside=inside,shape=shape)
        im,r,ref,band,ink,d=fixture(**kwargs)
        with patch.object(segment_rim,'_local_estimate',return_value=None):
            a,_=solve(im,r,surfaces.GRID)
        b,n=solve(im,r,surfaces.GRID)
        err=[abs(z-ref)[band].mean() for z in (a,b)]
        assert n['segment_pixels'] and err[1]<err[0] and err[1]<8.,(angle,err)
        assert np.array_equal(a[ink],b[ink])
        assert np.array_equal(a[abs(d)>3.],b[abs(d)>3.])
        assert np.all(b>=a)
        print('mixed edge MAE',angle,np.round(err,3),flush=True)
        if angle==4.:
            assert n['phase_edge_pixels'] and modes.preview_label('uniform',report=n)==tr('网点 · 自适应边缘采样')
        im,r,ref,band,ink,d=fixture(**kwargs,pattern=True)
        z,meta=solve(im,r,surfaces.GRID)
        if inside:
            assert meta['phase_edge_pixels'] and abs(z-ref)[band].mean()<9.
        for case in ('plain','shadow','line','step'):
            im,r,_,_,_,_=fixture(**kwargs,defect=False,case=case)
            with patch.object(segment_rim,'_local_estimate',return_value=None):
                old,_=solve(im,r,surfaces.GRID)
            fixed,info=solve(im,r,surfaces.GRID)
            assert np.array_equal(fixed,old),(angle,case)


def guards():
    im,r,*_=fixture()
    with patch.object(segment_rim,'_local_estimate',side_effect=AssertionError('unexpected sampling')):
        for kind,mode in (('uniform','flat'),('edge','flat'),('edge',surfaces.GRID),
                          ('uniform',surfaces.V15),('uniform',surfaces.V16)):
            solve(im,r,mode,kind)
        assert np.array_equal(solve(im,replace(r,override=0.),surfaces.GRID)[0],im)
    im,r,*_=fixture(12.,3.6,219.,shape=True)
    expected,_=solve(im,r,surfaces.GRID)
    clipped=replace(r,vertices=((10.,12.),(97.,12.),(97.,131.),(10.,131.)))
    active=polyshape.raster(clipped.outline(),np.s_[0:im.height,0:im.width])
    out,_=solve(im,clipped,surfaces.GRID)
    assert np.array_equal(out[~active],np.asarray(im)[~active])
    assert np.array_equal(out[active],expected[active])


if __name__=='__main__':
    cv2.setNumThreads(1)
    with np.errstate(invalid='raise',divide='raise'):
        compare()
        guards()
    print('Adaptive sampling and line protection OK',flush=True)
