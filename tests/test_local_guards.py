"""验证网点阴性样本、裁剪、边缘保护和局部候选。只使用数学信号。"""
from dataclasses import replace
import numpy as np
from PIL import Image
import engine55, test_render, polyshape
from test_surface import bend
from test_local_screen import sample,solve,api


def checks():
    y,x=np.mgrid[:112,:157]
    r=api.Region(78,56,115,44,8,override=.51)
    mask=engine55.geometry(x.shape,r.rect())[2]
    for mode in ('uniform','edge'):
        for pattern in (x*.55+95.,170.+40.*np.sin(1.84*x+.65*y),np.where(x>90,125.,206.)):
            im=Image.fromarray(np.rint(pattern*(1-.51*mask)).astype('uint8'))
            old,_=solve(im,r,'adaptive25',mode)
            new,info=solve(im,r,'adaptive26',mode)
            assert np.array_equal(old,new) and not info['screen_local_periods'],(mode,info)
        im,box,*_=sample('triple',19001,mode)
        out,info=solve(im,box,'adaptive26',mode)
        assert len(info['screen_local_periods'])>=2
        assert np.array_equal(solve(im,bend(box,0.),'adaptive26',mode)[0],out)
        cropped=replace(bend(box,6.),vertices=((30.,47.),(193.,47.),(193.,93.),(148.,77.),(30.,93.)))
        old,_=solve(im,cropped,'adaptive25',mode)
        new,info=solve(im,cropped,'adaptive26',mode)
        sl=np.s_[0:im.height,0:im.width]
        include=polyshape.raster(cropped.outline(),sl)&polyshape.raster(cropped.inner_vertices,sl)
        assert np.array_equal(old[~include],new[~include]),mode
        for box2 in (replace(box,override=0.),replace(box,h=4.)):
            old,_=solve(im,box2,'adaptive25',mode)
            new,info=solve(im,box2,'adaptive26',mode)
            assert np.array_equal(old,new)
        other=replace(box,x=box.x+22.,y=box.y+17.,w=65.,h=14.)
        (a,_),(b,_)=test_render.render(im,[box,other],mode,80)
        same,counts=test_render.differences(a,b,(box,other))
        diff=np.any(np.asarray(a)!=np.asarray(b),axis=2)
        assert same==(not diff.any())
        assert counts==tuple(np.sum(diff & polyshape.raster(o.outline(),sl)) for o in (box,other))
        print(mode,'negative controls, local evidence, polygon, zero alpha, narrow, overlap OK',flush=True)


if __name__=='__main__':
    checks()
