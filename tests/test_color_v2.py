"""Synthetic RGB gradients and ink edges with a known unmasked reference."""
from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import clean_beta as api
import color_chroma
import color_restore as color
import color_transmission
import engine55
import halftone_steps
import inner_tone
import pixel_trace
import polyshape
import repair
import ui_locale


def fixture(angle=22.,alpha=.61,width=.57,seed=7,offset=.27,noise=.45,neutral=False):
    y,x=np.indices((180,256),dtype='f')
    box=api.Region(128.,90.,164.,40.,angle,color_override=True)
    d,_,_=inner_tone.geometry(color.shape(box),np.s_[0:180,0:256])
    truth=np.stack((62.+.62*x+.16*y,202.-.51*x+.13*y,97.+.07*x+.60*y),axis=-1)
    stroke=(abs(x-.26*y-88.)<1.5)|(abs(y+.41*x-123.)<.9)
    truth[stroke]=(34.,28.,45.)
    tint=np.array([26.,53.,17.]) if not neutral else np.zeros(3)
    mask=engine55.cdf((d-offset)/width)
    observed=truth+(tint-truth)*(mask[...,None]*alpha)
    observed+=np.random.default_rng(seed).normal(size=observed.shape)*noise
    im=Image.fromarray(observed.round().clip(0,255).astype('uint8'))
    return im,box,truth,d,stroke


def compare(angle,alpha=.61,**opts):
    im,box,truth,d,stroke=fixture(angle,alpha,**opts)
    with patch.object(color_transmission,'measure',side_effect=lambda a,b,initial,report:(initial,())):
        prior,(old,)=repair.restore(im,[box])
    updated,(info,)=repair.restore(im,[box])
    def error(image):
        e=abs(np.asarray(image)-truth)
        return np.array([np.mean(e[m]) for m in (d>3.,abs(d)<1.8,stroke&(d>0.))])
    return error(prior),error(updated),old,info


def ink_page(angle=20.,alpha=.63,subsample=True,seed=751):
    box=api.Region(128.,90.,164.,36.,angle,color_override=True)
    y,x=np.indices((180,256),dtype='f')
    d,_,_=inner_tone.geometry(color.shape(box),np.s_[0:180,0:256])
    ink=np.array([142.,42.,155.])
    light=.72+.001*(x-120.)+.0017*(y-80.)
    light[x<28.]=0.
    light[x>216.]=1.
    line=(abs(x-.26*y-87.)<1.15)
    light[line]=.1
    def render(level):
        rgb=ink+(255.-ink)*level[...,None]
        if subsample:
            lum=color.luma(rgb)
            rgb=lum[...,None]+cv2.GaussianBlur(rgb-lum[...,None],(0,0),1.)
        return rgb.clip(0.,255.)
    truth=render(light)
    mask=engine55.cdf((d+.32)/.61)
    orig=render(light*(1.-alpha*mask))
    orig+=np.random.default_rng(seed).normal(size=d.shape)[...,None]*.23
    im=Image.fromarray(np.rint(orig).clip(0,255).astype('uint8'))
    return im,box,truth,d,line


def test_gradients():
    cases=[]
    for angle in (0.,12.,-33.,45.,71.,90.):
        for alpha in (.4,.68):
            old,new,_,r=compare(angle,alpha)
            assert r['color_gradient_valid']>=8
            assert r['color_gradient_sides']
            assert r['color_model']=='direct'
            assert r['opacity_used']>0.
            assert np.all(new<old+.1),(angle,alpha,new,old)
            cases.append([old,new])
    old,new=np.mean(cases,axis=0)
    assert np.all(new<old*np.array([.72,.62,.48]))
    print('RGB gradient MAE (core, rim, strokes)',old.round(3),new.round(3))


def test_chroma():
    cases=[]
    for angle in (0.,22.,-33.,45.,71.,90.):
        for subsample in (False,True):
            im,box,truth,d,line=ink_page(angle,subsample=subsample)
            with patch.object(color_chroma,'align',side_effect=lambda raw,y,f,z,m,*args:(f,m)):
                old,_=repair.restore(im,(box,))
            new,(report,)=repair.restore(im,(box,))
            if not subsample:
                assert 'color_chroma_sigma' not in report
                assert np.array_equal(old,new)
                continue
            assert report['color_chroma_sigma']==1.
            old,new=np.asarray(old),np.asarray(new)
            stroke=line&(abs(d)<2.)
            assert np.max(abs(color.luma(old)[stroke]-color.luma(new)[stroke]))<1.1
            err=[abs(a-truth)[abs(d)<1.8].mean() for a in (old,new)]
            assert err[1]<.65*err[0],(angle,err)
            cases.append(err)
    print('Local ink chroma MAE',np.mean(cases,axis=0).round(3))


def test_controls():
    im,box,*_=fixture()
    pixels=im.tobytes()
    output,(r,)=repair.restore(im,(box,))
    assert r['color_gradient_fit'] and im.tobytes()==pixels
    assert repair.restore(im,(box,box))[0].tobytes()==output.tobytes()
    assert repair.restore(im,(replace(box,override=0.),))[0].tobytes()==pixels
    marked=replace(box,override=.38)
    assert repair.restore(im,(marked,))[1][0]['opacity_used']==.38
    clipped=replace(box,vertices=((8.,15.),(120.,15.),(120.,165.),(8.,165.)))
    partial,_=repair.restore(im,(clipped,))
    inside=np.asarray(polyshape.mask(im.size,[clipped]))>0
    assert np.array_equal(np.asarray(partial)[~inside],np.asarray(im)[~inside])
    # No gradient can be inferred from a single background color.
    blank=Image.new('RGB',im.size,(112,124,159))
    plain,(report,)=repair.restore(blank,(box,))
    assert plain.tobytes()==blank.tobytes() and report['color_skip']=='reference'
    assert color_transmission._fit(np.ones((50,3))*172.,np.ones((50,3))*75.) is None


def test_inspector():
    for (im,box,*_),step in ((fixture(),'rgb_align'),(ink_page(),'rgb_ink_edge')):
        out,(r,)=repair.restore(im,[box])
        t=pixel_trace.inspect(im,[box],0)
        assert t.color and r==t.report
        assert np.array_equal(t.image,np.asarray(out)[t.region])
        assert t.count(step)>0
        before,after=t.pair(step)
        assert np.array_equal(before[~t.owned],after[~t.owned])
        assert np.array_equal(after,t.pair('final')[1])
        for language in ('en','ja','zh'):
            with patch.object(ui_locale,'LANG',language):
                for name in ('rgb_gradient','rgb_align','rgb_ink_edge'):
                    assert halftone_steps.word(name)
                    assert all(halftone_steps.details(t,name))


if __name__=='__main__':
    cv2.setNumThreads(1)
    test_gradients()
    test_chroma()
    test_controls()
    test_inspector()
    print('Gradient fit, ink chroma, negative controls and RGB replay OK')
