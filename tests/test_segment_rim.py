"""模拟局部压暗、穿过边界的线稿和真实的轮廓阴影。"""
import numpy as np
import cv2,engine55,clean_beta, surfaces
from PIL import Image
from dataclasses import replace
from test_adaptive_screen import solve
cv2.setNumThreads(1)
def fixture(kind='halo',angle=7.,pitch=3.16,seed=51,alpha=.53):
    y,x=np.indices((184,356))
    rng=np.random.default_rng(seed)
    r=clean_beta.Region(178,92,274.,48.,angle,override=alpha)
    sides,_,cov=engine55.geometry(x.shape,r.rect())
    d=np.minimum.reduce(sides)
    u=sides[-1]
    ph=np.cos(2*np.pi*x/pitch+.3)*np.cos(2*np.pi*y/pitch+1.)
    level=214.+13.*np.sin(x/51.)+3.*np.sin(y/12.)
    dots=(37.+9.*np.cos(x/60.))*ph
    # 每条长边既有浅网点也有深色网纹和笔画。
    patch=(x<80)|(abs(x-188)<19)|(x>289)
    level[patch]=162.
    dots[patch]=92.*ph[patch]
    ink=(abs(x-115-.2*y)<1.4)|(abs(x-240+.15*y)<1.)
    if kind=='shadow':level-=13.*np.exp(-.5*((d-.4)/1.2)**2)
    if kind=='line':level-=22.*np.exp(-.5*((d-.7)/.58)**2)
    if kind=='ramp':level-=22.*np.tanh((y-80.)/22.)
    if kind=='dense':dots=69.*ph
    ref=np.rint(np.clip(level+dots,0.,255.))
    ref[ink]=19.
    if kind in ('halo','bright','mixed'):
        width=.56+.10*np.cos(u/50.)
        amplitude=.072+.018*np.sin(u/35.)
        if kind=='mixed':amplitude*=u<140.
        if kind=='bright':amplitude*=-1.
        cov=cov+amplitude*np.exp(-.5*((d-1.3)/width)**2)
    raw=ref*(1.-alpha*cov)+rng.normal(0.,1.1,ref.shape)*(1.+cov*4.)
    return Image.fromarray(np.rint(raw).clip(0,255).astype('uint8')),r,ref,d,ink,u

import polyshape, segment_rim, adaptive_screen
from unittest.mock import patch


def regression():
    for kind in ('clean','bright','line','shadow','ramp','dense','mixed','halo'):
        hits=0
        for angle,pitch in ((7.,3.16),(0.,2.97),(-15.,3.443),(12.,4.1)):
            im,r,truth,d,ink,u=fixture(kind,angle,pitch)
            a,old=solve(im,r,surfaces.V13)
            b,new=solve(im,r,surfaces.V15)
            assert old['opacity_used']==new['opacity_used']==r.override
            assert 'white_pixels' not in new
            changed=(a!=b)
            assert not changed[(d< -1.451)|(d>=3.001)|ink].any()
            assert np.array_equal(a,b) or kind in ('halo','mixed'), (kind,angle)
            if not changed.any():
                continue
            hits+=1
            assert new['segment_pixels']==int(changed.sum())
            assert new['segment_windows'] and new['segment_sides']
            if kind=='mixed':
                assert not changed[u>160.].any()
            err=[np.abs(arr[changed]-truth[changed]).mean() for arr in (a,b)]
            print('halo error',kind,angle,pitch,changed.sum(),np.round(err,3),flush=True)
            assert err[1]<err[0],(kind,angle,err)
        if kind in ('halo','mixed'):
            assert hits>=1


def compare():
    im,r,truth,d,ink,u=fixture('mixed',0.,2.97)
    rc=replace(r,surface_override='flat')
    a,b=(clean_beta.repair.restore(im,[r],block_type='uniform',surface=mode) for mode in (surfaces.V13,surfaces.V15))
    for (out,report),mode in zip((a,b),(surfaces.V13,surfaces.V15)):
        pixels,meta=solve(im,r,mode)
        assert meta==report[0] and np.array_equal(out.convert('L'),pixels)
    assert not np.array_equal(a[0],b[0]) and rc.surface_override=='flat'
    with patch.object(segment_rim,'refine',side_effect=AssertionError('unexpected segment pass')):
        for mode in ('flat','screen',surfaces.V13,surfaces.V14):
            solve(im,r,mode)
        solve(im,rc,surfaces.V15)
        solve(im,r,surfaces.V15,'edge')
        solve(im,replace(r,override=0.),surfaces.V15)
    clip=replace(r,independent=True,vertices=((68.,31.),(184.,31.),(184.,152.),(68.,152.)))
    mask=polyshape.raster(clip.outline(),np.s_[0:im.height,0:im.width])
    out,_=solve(im,clip,surfaces.V15)
    assert np.array_equal(out[~mask],np.asarray(im)[~mask])
    assert not np.array_equal(out,solve(im,clip,surfaces.V13)[0])


def profile():
    # 已知剩余覆盖误差，分离验证分段模块，不依赖先前各级滤波器产生多少残差。
    for pitch,angle in ((2.97,0.),(3.44,7.),(4.1,-15.)):
        _,r,truth,d,ink,u=fixture('clean',angle,pitch)
        sides,_,win=engine55.geometry(d.shape,r.rect())
        fit=adaptive_screen.detect(truth.astype('f'))
        assert fit is not None
        dark=10.*np.exp(-.5*((d-1.3)/.61)**2)*(u<150.)*(~ink)
        src=truth-dark
        alpha=r.override
        obs=src*(1.-alpha*win)
        report={'edge_fit_px':[(0.,.535)]*4,'period_detected_px':pitch}
        corrected=segment_rim.refine(obs,src,win,r.rect(),np.s_[:,:],alpha,fit,None,report)
        use=(d>.7)&(d<1.9)&(u>55.)&(u<125.)&(~ink)
        errors=[np.abs(t-truth)[use].mean() for t in (src,corrected)]
        print('known dip',pitch,np.round(errors,3),flush=True)
        assert errors[1]<.85*errors[0]
        assert np.array_equal(src[ink],corrected[ink])
        assert not np.any((corrected!=src)&(u>200.))


if __name__=='__main__':
    with np.errstate(invalid='raise',divide='raise'):
        profile()
        compare()
        regression()
        print('Segmented edge, clipping, v1.5, bright edges, shadows, ramps, ink and legacy routes OK')
