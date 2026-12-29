"""同相位回归。用已知的二维点阵和一条斜线检查误差、边界与保护条件。"""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from PIL import Image

import adaptive_screen
import engine55
import test_render
import phase_screen
import surfaces
from test_adaptive_screen import fixture, solve


def light(pitch, tilt):
    _, r, _, depth, line = fixture(period=pitch, phase=3, alpha=.48, stroke=True,
                                    tilt=tilt, angle=18)
    y,x = np.indices(depth.shape)
    c,s = np.cos(np.radians(tilt)),np.sin(np.radians(tilt))
    u,v = x*c-y*s,x*s+y*c
    ref = np.rint(234+14*np.cos(2*np.pi*u/pitch)*np.cos(2*np.pi*v/pitch))
    ref[line] = 21
    mask = engine55.geometry(depth.shape,r.rect())[2]
    noise = np.random.default_rng(164).normal(size=depth.shape)
    raw = ref*(1-.48*mask)+noise*(1.4+3.2*mask)
    im = Image.fromarray(np.rint(raw.clip(0,255)).astype('uint8'))
    return im,r,depth,line,ref


def test_offsets():
    for pitch,distance in [(2.978,3),(3.442,7),(4.5,9)]:
        grid = adaptive_screen.Lattice(((1/pitch,1/pitch),(1/pitch,-1/pitch)),9,12)
        pairs = phase_screen.offsets(grid)
        assert (distance,0) in [(x,y) for x,y,_ in pairs]
        for dx,dy,phase in pairs:
            cycles = np.array(grid.waves) @ [dx,dy]
            assert np.allclose(cycles-np.rint(cycles),phase)
            assert max(map(abs,phase))<=.115
    # 图像最右列不能从最左列取样。
    assert not phase_screen._shift(np.ones((4,8)),3,0)[:,-3:].any()


def test_texture():
    for pitch in (2.978,3.442,4.5):
        for tilt in (0,15):
            im,r,d,line,ref = light(pitch,tilt)
            a,_ = solve(im,r,surfaces.V26)
            b,m = solve(im,r,surfaces.V11)
            assert m['phase_pixels']>0 and m['phase_grids']
            assert np.array_equal(a[(d<=3)|line],b[(d<=3)|line])
            core = (d>6)&~line
            old,new = [abs(t-ref)[core].mean() for t in (a,b)]
            print('light',pitch,tilt,'MAE',round(old,3),round(new,3))
            assert new < old*.8
    for pitch,tilt in ((3.,0),(3.44,0),(4.25,17),(5.35,30)):
        im,r,truth,d,line = fixture(period=pitch,phase=3,alpha=.52,stroke=True,
                                    angle=18,tilt=tilt)
        a,_ = solve(im,r,surfaces.V26)
        b,_ = solve(im,r,surfaces.GRID)
        core = (d>6)&~line
        assert abs(b-truth)[core].mean() <= abs(a-truth)[core].mean()+.05
        assert np.array_equal(b[line],a[line])


def test_guards():
    im,r,d,_,_ = light(3.442,0)
    for kind in ('uniform','edge'):
        for box in (replace(r,override=0.),replace(r,h=6.)):
            a,_ = solve(im,box,surfaces.V26,kind)
            b,_ = solve(im,box,surfaces.GRID,kind)
            assert np.array_equal(a,b)
        old,new = test_render.render(im,[replace(r,surface_override='flat')],kind,100,phase=True)
        for (out,reports),mode in zip((old,new),(surfaces.V16,surfaces.GRID)):
            assert reports[0]['surface_requested']==mode
            assert np.array_equal(out.convert('L'),solve(im,r,mode,kind)[0])
        assert np.array_equal(np.asarray(old[0])[d<=-2],np.asarray(new[0])[d<=-2])
    with patch.object(phase_screen,'refine',side_effect=AssertionError('unexpected pass')):
        for mode in ('flat','screen',surfaces.V26):
            solve(im,r,mode)
        _,m = solve(Image.new('L',im.size,188),r,surfaces.GRID)
        assert m['surface_used']=='flat'
    assert surfaces.current('adaptive26')==surfaces.GRID
    assert surfaces.current('adaptive_phase')==surfaces.GRID
    assert surfaces.current('adaptive_continuous')==surfaces.GRID
    assert surfaces.current('adaptive_lite')==surfaces.GRID
    assert surfaces.current('flat')=='flat'
    print('offsets, thin strokes, edge bands, fallback, old paths and module guards OK')


if __name__=='__main__':
    test_offsets()
    test_texture()
    test_guards()
