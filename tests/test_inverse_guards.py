"""在确实启用新反算的网纹上验证边界、自动回退与对比。"""
from dataclasses import replace
from unittest.mock import patch
import numpy as np
import edge_inverse as inverse
import engine55, test_render, polyshape
from test_screen_tone import signal,solve
from test_surface import bend


def check():
    im,r,truth,d,_=signal('narrow',81100)
    old,prev=solve(im,r,'adaptive25')
    new,meta=solve(im,r,'adaptive26')
    assert np.any(old!=new) and meta['inverse_pixels']==int((old!=new).sum())
    assert 0<meta['inverse_sides']==len(meta['inverse_profiles'])<=4
    assert all(min(p['holdout'])>0 for p in meta['inverse_profiles'])
    assert np.array_equal(new[(d>=3)|(d<=-2)],old[(d>=3)|(d<=-2)])
    assert prev['opacity_used']==meta['opacity_used']
    assert np.array_equal(solve(im,bend(r,0.),'adaptive26')[0],new)
    with patch.object(inverse,'refine',side_effect=AssertionError('unexpected inversion')):
        for mode,box in [('edge',r),('uniform',bend(r,2.7)),('uniform',replace(r,override=0.))]:
            a=solve(im,box,'adaptive25',mode)[0]
            b=solve(im,box,'adaptive26',mode)[0]
            assert np.array_equal(a,b)
        solve(im,r,'flat')
    cropped=replace(r,independent=True,vertices=((65.,7.),(183.,7.),(183.,125.),(101.,96.),(65.,125.)))
    allowed=polyshape.raster(cropped.outline(),np.s_[0:im.height,0:im.width])
    a=solve(im,cropped,'adaptive25')[0]
    b=solve(im,cropped,'adaptive26')[0]
    assert np.array_equal(a[~allowed],b[~allowed])
    assert np.any(a[allowed]!=b[allowed])
    small=im.crop((55,28,im.width,im.height))
    moved=replace(r,x=r.x-55,y=r.y-28)
    (a,_),(b,_)=test_render.render(small,[moved],'uniform',80)
    band=np.minimum.reduce(engine55.geometry((small.height,small.width),moved.rect())[0])
    far=(band>=3)|(band<=-2)
    assert np.array_equal(np.asarray(a)[far],np.asarray(b)[far])
    print('active inverse, reports, border bands, collinear points, modified frames, fallback, polygon and image clipping OK')


if __name__=='__main__':check()
