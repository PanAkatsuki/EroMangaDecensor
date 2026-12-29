'''精简网点的单次降噪、补偿条件、兼容性与选框边界测试。'''
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from PIL import Image

import adaptive_screen
import app_info
import clean_batch
import test_render
import phase_screen
import polyshape
import screen_balance
import surfaces
from test_adaptive_screen import solve, wave
from test_continuous import sample
from test_local_screen import sample as mixed


def check_path():
    for pitch in (2.978,3.443,4.5):
        im,r,ref,white,rim,ink=sample(pitch)
        for kind in ('uniform','edge'):
            old,prev=solve(im,r,surfaces.V12,kind)
            assert prev['screen_filtered_pixels']>0
            with patch.object(adaptive_screen,'filter_tone',side_effect=AssertionError('spectral pass')), \
                 patch.object(screen_balance,'_stationary',side_effect=AssertionError('second pass')), \
                 patch.object(phase_screen,'refine',wraps=phase_screen.refine) as phase:
                new,m=solve(im,r,surfaces.V13,kind)
                assert phase.call_count==1 and phase.call_args.kwargs['lite']
            assert m['screen_route']=='lite'
            assert m['screen_filtered_pixels']==m['screen_stationary_pixels']==m['screen_local_pixels']==0
            assert m['phase_paper_pixels'] and m['phase_rim_pixels']
            assert m['opacity_used']==prev['opacity_used']==r.override
            assert np.isfinite(new).all() and np.array_equal(old[ink],new[ink])
            for area in (white,rim):
                assert abs(new-ref)[area].mean()<abs(old-ref)[area].mean(),(kind,pitch)
            print('MAE',kind,pitch,*(np.mean(abs(x-ref)[z]).round(3) for z in (white,rim) for x in (old,new)))
    im,r,*_=mixed('double',133)
    out,m=solve(im,r,surfaces.V13)
    assert len(m['screen_local_periods'])>=2 and m['screen_gain_pixels']==0
    assert m['phase_pixels']>0
    blank=Image.new('L',im.size,183)
    for kind in ('uniform','edge'):
        assert np.array_equal(solve(blank,r,surfaces.GRID,kind)[0],solve(blank,r,'flat',kind)[0])
        assert np.array_equal(solve(im,replace(r,override=0.),surfaces.GRID,kind)[0],np.array(im))


def check_frames():
    im,r,*_=sample(3.443,tilt=15)
    box=replace(r,surface_override='flat',independent=True,
                vertices=((58.,42.),(143.,40.),(140.,123.),(55.,111.)))
    inside=polyshape.raster(box.outline(),np.s_[0:im.height,0:im.width])
    for kind in ('uniform','edge'):
        versions=test_render.render(im,[box],kind,100,phase=True)
        for (out,reports),mode in zip(versions,(surfaces.V16,surfaces.GRID)):
            pixel,m=solve(im,replace(box,surface_override=None),mode,kind)
            assert reports==[m] and np.array_equal(np.asarray(out.convert('L')),pixel)
            assert np.array_equal(pixel[~inside],np.asarray(im)[~inside])
        assert box.surface_override=='flat'


def check_contrast():
    ref=wave(3.443)
    fit=adaptive_screen.detect(ref)
    mask=np.zeros_like(ref)
    mask[30:120,30:160]=1.
    for deficit in (0.,.05,.25):
        src=160+(ref-160)*(1-mask*deficit)
        report={}
        out=screen_balance.finish_contrast(src,mask,fit,report)
        assert np.array_equal(src[mask==0],out[mask==0])
        assert report['screen_stationary_pixels']==0
        if deficit<.08:
            assert np.array_equal(src,out)
        else:
            assert 1.<report['screen_gain']<=1.12 and report['screen_gain_pixels']>0
            assert abs(out-ref).mean()<abs(src-ref).mean()


def check_legacy():
    assert set(surfaces.CHOICES)=={'flat','adaptive_paper'}
    for title,method in [('Decensor175 1.3','v13'),('1.3.0','v13'),('Decensor175 1.30','local'),
                         ('MangaDecensor v1.2','local'),('MangaDecensor v1.3','local'),(app_info.TITLE,'local')]:
        doc=dict(version=title,recovery_method='local',surface='adaptive_continuous',source='.',pages=[])
        batch=clean_batch.Batch('.',doc)
        assert batch.method==method and batch.surface==surfaces.V12
        assert surfaces.current(batch.surface)==surfaces.GRID


if __name__=='__main__':
    with np.errstate(invalid='raise',divide='raise'):
        check_legacy()
        check_contrast()
        check_path()
        check_frames()
    print('v1.3 single phase pass, weak and strong contrast, multiple grids, clipping and legacy versions OK')
