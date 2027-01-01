"""Synthetic RGB signals for visible sampling, dispatch and write isolation."""
from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import clean_beta as api
import color_decode
import color_measure
import color_response
import color_restore as color
import engine55
import polyshape
from test_color_inspector import sample as screened_response
from test_color_small import fixture as small_box
from test_color_v2 import fixture as gradient


def strip(width, clipped=False):
    rows,cols=100,232 if clipped else width+80
    y,x=np.indices((rows,cols),dtype='f')
    r=api.Region(cols/2.,rows/2.,width,24 if clipped else 20,book_color=True)
    d=np.minimum.reduce(engine55.geometry((rows,cols),r.rect())[0])
    if clipped:
        base=np.stack((40.+.60*x+.32*y,183.-.48*x+.38*y,80.+.46*x+.47*y),axis=2)
    else:
        base=np.stack((50.+.13*x+.32*y,183.-.10*x+.38*y,85.+.12*x+.47*y),axis=2)
    mask=engine55.cdf((d-.32)/(.65 if clipped else .62))
    tint=np.array([36.,64.,13.])
    rgb=base+(tint-base)*mask[...,None]*.68
    return Image.fromarray(np.rint(rgb).astype('uint8')),r,d,base


def test_visible_segments():
    # Every other physical bin survives the 64-window sampling limit on these
    # lengths. The two validation folds must still cover each long side.
    for width in (1018,1022,1026):
        im,box,d,truth=strip(width)
        for transpose in (False,True):
            if transpose:
                im=im.transpose(Image.Transpose.TRANSPOSE)
                box=replace(box,x=box.y,y=box.x,angle=90.)
                d,truth=d.T,truth.transpose(1,0,2)
            out,(r,)=color.restore(im,[box])
            assert r['color_gradient_valid']>=120 and len(r['color_gradient_sides'])==2
            edge=abs(np.asarray(out)-truth)[abs(d)<1.8].mean()
            assert edge<.9,(width,transpose,edge)
    # Only 232 pixels of each long side are visible. Non-contiguous side IDs
    # remain valid for both retained and replaced exposure estimates.
    for width in (1400,6400):
        im,box,d,truth=strip(width,clipped=True)
        before=im.tobytes()
        with patch.object(color_response,'restore',side_effect=AssertionError('validated RGB')):
            out,(r,)=color.restore(im,[box])
        assert r['color_gradient_valid']>=50 and r['color_gradient_sides']==[0,2]
        assert r['color_model']=='direct' and im.tobytes()==before
        assert bool(r.get('color_gradient_fit'))==(width==6400)
        delta=abs(np.asarray(out)-truth)
        assert delta[abs(d)<1.8].mean()<.8 and delta[d>3.].mean()<1.5
        allowed=np.asarray(polyshape.mask(im.size,(box,)))>0
        assert np.array_equal(np.asarray(out)[~allowed],np.asarray(im)[~allowed])
        print('Visible RGB strip',width,'rim MAE',round(float(delta[abs(d)<1.8].mean()),3))


class WriteOnly(dict):
    def read(self,*args):
        raise AssertionError('A diagnostic field affected recovery')

    __getitem__=get=__contains__=read


def test_reports():
    cases=(gradient(),screened_response(True),small_box(),small_box(subsample=False))
    for im,box,*_ in cases:
        expected,notes=color.restore(im,[box])
        with patch.object(color,'dict',WriteOnly,create=True):
            out,(report,)=color.restore(im,[box])
        assert isinstance(report,WriteOnly) and report==notes[0]
        assert out.tobytes()==expected.tobytes()
    # A failed RGB retry on an ink page may not fall through to direct RGB.
    im,box,*_=small_box()
    pal=color.Palette(np.asarray(im))
    trial=color_measure.Reading(.6,pal.ink,6,None,True,())
    assert color_decode.models(pal,trial)==('response',)
    with patch.object(color_measure,'meter',return_value=trial), \
         patch.object(color_response,'restore',return_value=None):
        out,(report,)=color.restore(im,[box])
    assert report['color_skip']=='reference' and out.tobytes()==im.tobytes()


def test_rejected_ink():
    # Two narrow swatches have a coherent hue, but too few levels to learn
    # a curve. A manual reading must use the neutral full-colour fallback.
    rgb=np.full((11,164,3),255,dtype='uint8')
    rgb[:,:45]=(110,32,170)
    pal=color.Palette(rgb)
    assert not pal.toned and pal.floor==0. and not pal.ink.any()
    box=api.Region(21.,5.5,15.,5.,book_color=True,override=.25)
    out,(report,)=color.restore(Image.fromarray(rgb),[box])
    assert report['color_ink']==[0,0,0] and report['opacity_used']==.25
    assert np.array_equal(np.asarray(out)[5,21],np.rint(rgb[5,21]/.75))


def test_conflicting_exposures():
    # Half the pairs indicate 25% opacity, half 75%. No pair supports 50%.
    box=api.Region(60.,40.,60.,20.,book_color=True)
    y,x=np.indices((80,120))
    interior=(x>=30)&(x<90)&(y>=30)&(y<50)
    light=np.where(interior,np.where(x<60,50,150),200)
    im=Image.fromarray(light.astype('uint8')).convert('RGB')
    out,(r,)=color.restore(im,[box])
    assert r['color_skip']=='reference' and not r['color_pixels']
    assert out.tobytes()==im.tobytes()
    manual,(r,)=color.restore(im,[replace(box,override=.25)])
    assert r['opacity_used']==.25 and not r['color_samples']
    assert manual.getpixel((70,40))==(200,200,200)


if __name__=='__main__':
    cv2.setNumThreads(1)
    test_visible_segments()
    test_reports()
    test_rejected_ink()
    test_conflicting_exposures()
    print('Visible contours, held-out gradients, decoder decisions and diagnostic isolation OK')
