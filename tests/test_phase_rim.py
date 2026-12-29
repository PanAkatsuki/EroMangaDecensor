"""合成可控边界误差，验证同相位修正、阴影保护、历史路径和双栏像素。"""
from dataclasses import replace
import cv2
import numpy as np
from PIL import Image
import clean_beta, engine55, surfaces, phase_rim, adaptive_screen,polyshape
from test_adaptive_screen import solve
cv2.setNumThreads(1)

def fixture(period,angle,case='halo',seed=113):
    y,x = np.indices((234,296))
    box = clean_beta.Region(148.,117.,204.,47.,angle,override=.48)
    sides,_,mask = engine55.geometry(x.shape,box.rect())
    along,d = sides[-1],np.minimum.reduce(sides)
    y0,x0 = y+.11,x+.37
    pattern = np.cos(2*np.pi*x0/period)*np.cos(2*np.pi*y0/period)
    light = abs(along-142.)<24.
    tone = 149.+14.*np.sin(x/74.)
    ref = np.where(light,246.,tone+102.*np.tanh(2.4*pattern))
    ink = (abs(along-92.)<1.5)|(abs(x+.4*y-248.)<1.)
    if case=='shadow':
        ref -= 19.*np.exp(-.5*((d-.55)/.83)**2)
    if case=='line':
        ref -= 51.*np.exp(-.5*((d-.2)/.31)**2)
    ref[ink] = 16.
    ref = ref.clip(0.,255.)
    noise = np.random.default_rng(seed).normal(size=ref.shape)
    offset = np.exp(-.5*((d-.58)/.66)**2)
    residual = (.21 if case=='halo' else 0.)*offset
    raw = ref*(1.-box.override*mask)*(1.-residual)+noise*(1.+mask*4.)
    return Image.fromarray(np.rint(raw).clip(0,255).astype('uint8')),box,ref,d,ink,light

from unittest.mock import patch

CASES=((3.,0.),(3.44,-37.),(4.,17.),(3.23,-26.))


def known_signal():
    # 在分段算法输出端注入已知的覆盖率残差，单独测量密网纹处的误差。
    for p,ang in CASES:
        im,r,ref,d,ink,light=fixture(p,ang)
        _,_,win=engine55.geometry(ref.shape,r.rect())
        grid=adaptive_screen.detect(ref.astype('f'))
        report={'edge_fit_px':[(0.,.535)]*4,'period_detected_px':p}
        old=ref*(1.-.18*np.exp(-.5*((d-.58)/.68)**2))
        new=phase_rim.refine(old,old,win,r.rect(),np.s_[:,:],.48,grid,None,report)
        use=(d>-.1)&(d<1.5)&~ink&~light
        err=[float(abs(t-ref)[use].mean()) for t in (old,new)]
        assert err[1]<err[0]*.6,(p,err)
        assert not np.any((new!=old)&(ink|(d< -1.451)|(d>=3.001)))
        assert report['phase_edge_pixels']==np.count_nonzero(np.rint(new)!=np.rint(old))
        print('known dense band',p,ang,np.round(err,2),flush=True)


def compare():
    for p,ang in CASES:
        for kind in ('halo','line','shadow','clean'):
            im,r,ref,d,ink,light=fixture(p,ang,kind)
            a,m=solve(im,r,surfaces.V15)
            b,n=solve(im,r,surfaces.V16)
            change=a!=b
            assert m['opacity_used']==n['opacity_used']==r.override
            assert not change[ink|(d< -1.451)|(d>=3.001)].any()
            assert 'white_pixels' not in n and 'phase_edge_pixels' not in m
            if kind!='halo':
                assert not change.any(),(p,kind,change.sum())
                continue
            assert n['phase_edge_pixels']==change.sum()>0 and n['phase_edge_windows']
            err=[float(abs(t-ref)[change].mean()) for t in (a,b)]
            assert err[1]<err[0],(p,err)
            print('end-to-end band',p,int(change.sum()),np.round(err,2),flush=True)


def routes():
    im,r,ref,d,ink,light=fixture(3.23,-26.)
    box=replace(r,surface_override='flat')
    old,new=(clean_beta.repair.restore(im,[r],block_type='uniform',surface=mode) for mode in (surfaces.V15,surfaces.V16))
    for (img,reports),mode in zip((old,new),(surfaces.V15,surfaces.V16)):
        pixels,m=solve(im,r,mode)
        assert reports==[m] and np.array_equal(np.asarray(img.convert('L')),pixels)
    assert not np.array_equal(old[0],new[0]) and box.surface_override=='flat'
    assert surfaces.current(surfaces.V16)==surfaces.GRID
    with patch.object(phase_rim,'refine',side_effect=AssertionError('unexpected pass')):
        for mode in ('flat','screen',surfaces.V13,surfaces.V14,surfaces.V15):
            solve(im,r,mode)
        solve(im,box,surfaces.V16)
        solve(im,r,surfaces.V16,'edge')
        solve(im,replace(r,override=0.),surfaces.V16)
    clipped=replace(r,independent=True,vertices=((54.,10.),(232.,10.),(232.,210.),(54.,210.)))
    mask=polyshape.raster(clipped.outline(),np.s_[0:im.height,0:im.width])
    result,_=solve(im,clipped,surfaces.V16)
    assert np.array_equal(result[~mask],np.asarray(im)[~mask])
    assert not np.array_equal(result,solve(im,clipped,surfaces.V15)[0])
    # 图片被截断时边缘不可绕回采样。
    crop=im.crop((116,40,im.width,im.height))
    cut=replace(r,x=r.x-116,y=r.y-40)
    left=solve(crop,cut,surfaces.V15)[0]
    right=solve(crop,cut,surfaces.V16)[0]
    assert np.array_equal(left[d[40:,116:]>=3.01],right[d[40:,116:]>=3.01])


if __name__=='__main__':
    with np.errstate(invalid='raise',divide='raise'):
        known_signal()
        compare()
        routes()
        print('Adaptive phase edge, legacy v1.6, line art, shadows and clipping OK',flush=True)
