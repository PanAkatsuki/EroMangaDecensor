"""测试不同噪声的纸面、弱网点、线条与没有白底参照的选框。"""
from dataclasses import replace
from unittest.mock import patch
import cv2
import numpy as np
import test_render, noisy_paper, polyshape, surfaces
from test_white import make, solve
from test_phase_rim import fixture

cv2.setNumThreads(1)


def white(**kw):
    im,r,truth,d,blank,line = make(**kw)
    kind = 'edge' if kw.get('edge') else 'uniform'
    a,old = solve(im,r,surfaces.V16,kind)
    b,m = solve(im,r,surfaces.GRID,kind)
    mask = blank & (d>5.)
    assert old['opacity_used']==m['opacity_used'] and old['period_px']==m['period_px']
    assert old.get('phase_edge_pixels')==m.get('phase_edge_pixels')
    assert np.array_equal(a[~blank],b[~blank]) and np.array_equal(a[d< -1.56],b[d< -1.56])
    assert not (a>b).any()
    # Count earlier white-area changes separately from the last rim pass.
    if m.get('paper_halo_pixels'):
        with patch('paper_halo.refine',side_effect=lambda ref,px,*args:px):
            first,_ = solve(im,r,surfaces.GRID,kind)
        extra = first!=b
        assert extra.sum()==m['paper_halo_pixels']
        assert not extra[~blank|(abs(d)>3.)].any()
        assert abs(b[extra]-truth[extra]).mean()<abs(first[extra]-truth[extra]).mean()
    else:
        first = b
    assert m.get('white_pixels',0)==np.count_nonzero(a!=first)
    code = kw.get('code','paper')
    if code in ('dots','isolated') or kw.get('drop')==0.:
        assert np.array_equal(a,b),kw
        return
    ink = mask & line
    if code=='ink':
        assert np.array_equal(a[ink],b[ink])
    if code=='faint':
        assert np.mean(b[mask&~line])-np.mean(b[ink])>6.
    if code=='band':
        # 灰色条带仍须和白底有明显的灰度差。
        assert b[mask & (truth>245.)].mean()-b[mask & (truth<240.)].mean()>15.
    use = mask & ~line
    err = [float(abs(z[use]-truth[use]).mean()) for z in (a,b)]
    assert err[1]<err[0]*.8,(kw,err)
    if kw.get('noise',0.)>=8.:
        assert m['noisy_white_pixels']>0
        if code in ('paper','plain'):
            assert np.std(b[use])<np.std(a[use])
    print('paper MAE',kw,np.round(err,2),flush=True)


def compare():
    im,r,*_ = make(noise=9.,drop=18.)
    box = replace(r,surface_override='flat')
    prev,now = test_render.render(im,[box],'uniform',100,True)
    for (img,reports),mode in zip((prev,now),(surfaces.V16,surfaces.GRID)):
        z,m = solve(im,r,mode)
        assert np.array_equal(z,img.convert('L')) and reports==[m]
    assert not np.array_equal(prev[0],now[0]) and box.surface_override=='flat'
    old = solve(im,r,surfaces.V14)[0]
    assert not np.array_equal(old,now[0].convert('L'))
    clip=replace(r,independent=True,vertices=((79.,48.),(163.,48.),(163.,127.),(79.,127.)))
    usable=polyshape.raster(clip.outline(),np.s_[0:im.height,0:im.width])
    result,_=solve(im,clip,surfaces.GRID)
    assert np.array_equal(result[~usable],np.asarray(im)[~usable])
    assert not np.array_equal(result,solve(im,clip,surfaces.V16)[0])
    with patch.object(noisy_paper,'restore',side_effect=AssertionError('unexpected white pass')):
        for mode in ('flat','screen',surfaces.V13,surfaces.V14,surfaces.V15,surfaces.V16):
            solve(im,r,mode)
        solve(im,box,surfaces.GRID)
        solve(im,replace(r,override=0.),surfaces.GRID)
    assert np.array_equal(solve(im,replace(r,h=8.),surfaces.GRID)[0],
                          solve(im,replace(r,h=8.),surfaces.V16)[0])
    im,r,*_=fixture(3.23,-26.)
    result,m=solve(im,r,surfaces.GRID)
    assert m['phase_edge_pixels']>0 and np.array_equal(result,solve(im,r,surfaces.V16)[0])


if __name__=='__main__':
    with np.errstate(invalid='raise',divide='raise'):
        for pitch in (2.98,3.44,4.,5.35):
            white(p=pitch,noise=9.,drop=18.,seed=11009)
            white(p=pitch,noise=9.,drop=18.,seed=11009,code='dots')
        for example in ('ink','faint','band','isolated','plain'):
            white(noise=9.,drop=18.,code=example)
        white(noise=9.,drop=18.,edge=True)
        white(noise=1.1,drop=6.)
        white(noise=1.1,drop=0.)
        compare()
        print('Adaptive paper, tones, line protection, masks, legacy and module guards OK',flush=True)
