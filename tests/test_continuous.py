"""合成带留白、渐变、笔画的旋转网纹。对照 v1.1 逐项验证 v1.2。"""
import numpy as np
from PIL import Image
from dataclasses import replace
import engine55
import surfaces
import polyshape
from test_adaptive_screen import fixture, solve


def sample(pitch, tilt=0, noise=3., ink=20., paper_texture=0., exterior=1.):
    alpha=.49
    _,r,_,d,_=fixture(period=pitch,phase=3,alpha=alpha,angle=-18)
    y,x=np.indices(d.shape)
    c,s=np.cos(np.radians(tilt)),np.sin(np.radians(tilt))
    u,v=x*c-y*s,x*s+y*c
    wave=np.cos(2*np.pi*u/pitch)*np.cos(2*np.pi*v/pitch)
    paper=(x>82)&(x<138)
    ref=np.where(paper,246+paper_texture*wave+.033*(x-110),220.+23.*wave)
    line=abs(x-116-.19*(y-88))<.75
    ref[line]=ink
    ref=np.rint(ref)
    mask=engine55.geometry(d.shape,r.rect())[2]
    n=np.random.default_rng(1234).normal(size=d.shape)
    src=ref*(1-alpha*mask)+n*(exterior+(noise-exterior)*mask)
    im=Image.fromarray(np.rint(src.clip(0,255)).astype('uint8'))
    return im,r,ref,((d>6)&(x>89)&(x<108)),(d>=-1.5)&(d<=3)&~paper,line&(d>0)


def compare(pitch,kind='uniform',**params):
    im,r,ref,white,rim,ink=sample(pitch,**params)
    old,_=solve(im,r,surfaces.V11,kind)
    new,m=solve(im,r,surfaces.V12,kind)
    assert np.isfinite(new).all()
    assert m['surface_requested']==surfaces.V12
    def mae(zone):
        return np.array([abs(a-ref)[zone].mean() for a in (old,new)])
    print(kind,pitch,params,'paper, edge, stroke',*(mae(z).round(3) for z in (white,rim,ink)))
    return mae(white),mae(rim),mae(ink),m


def check():
    for p in (2.978,3.442,4.5):
        for kind in ('uniform','edge'):
            paper,rim,ink,report=compare(p,kind)
            assert report['phase_paper_pixels']>0 and report['phase_rim_pixels']>0
            assert paper[1]<paper[0]*.9 and rim[1]<rim[0]
            assert ink[1]<=ink[0]+.05
    paper,rim,ink,m=compare(3.44,tilt=15)
    assert paper[1]<paper[0]*.6 and rim[1]<=rim[0]+.05
    for level,noise in ((230,3.),(225,2.)):
        white,rim,ink,m=compare(3.44,ink=level,noise=noise)
        assert ink[1]<=ink[0]+.3 and white[1]<white[0]*.6
    for amplitude in (6.,25.):
        paper,_,_,_=compare(3.44,paper_texture=amplitude)
        assert paper[1]<=paper[0]+.08
    paper,_,_,_=compare(3.,noise=0.,exterior=0.)
    assert abs(paper[1]-paper[0])<.02
    im,r,*_=sample(3.44)
    clipped=replace(r,independent=True,vertices=((58.,42.),(143.,40.),(140.,123.),(55.,111.)))
    inside=polyshape.raster(clipped.outline(),np.s_[0:im.height,0:im.width])
    for kind in ('uniform','edge'):
        a,_=solve(im,clipped,surfaces.V11,kind)
        b,_=solve(im,clipped,surfaces.V12,kind)
        assert np.array_equal(a[~inside],b[~inside])
        assert np.any(a[inside]!=b[inside])
    print('v1.2 continuity, light areas, ink, clean gradients and clipping OK')


if __name__=='__main__':
    with np.errstate(invalid='raise', divide='raise'):
        check()
