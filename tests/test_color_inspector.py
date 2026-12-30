"""Separate-channel recovery, RGB audit parity and live inspector checks."""
import tkinter as tk
import time
from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import clean_beta as api
import color_response as response
import color_restore as color
import engine55
import halftone_steps as steps
import inner_tone
import pixel_inspector as ui
import pixel_trace
import polyshape
import repair
import surfaces
import ui_locale


def sample(grid=False,angle=24.,width=33.,seed=731):
    y,x=np.mgrid[:192,:280].astype('f')
    box=api.Region(140.,95.,194.,width,angle,book_color=False,color_override=True)
    d,_,_=inner_tone.geometry(color.shape(box),np.s_[0:192,0:280])
    t=x*np.cos(np.radians(angle))+y*np.sin(np.radians(angle))
    base=159.+42.*np.sin(t/27.)+.03*x
    base-=60.*np.exp(-.5*((t-174.)/1.6)**2)
    if grid:
        base+=23.*np.sin(x*2.*np.pi/6.35)*np.cos(y*2.*np.pi/6.35)*(t>160.)
    red=25.+5.*np.cos(t/16.)
    blue=-19.+6.*np.sin(t/16.)
    chroma=np.stack([red,(-.299*red-.114*blue)/.587,blue],axis=-1)
    chroma[:, :40, :]*=-.6
    chroma[:, 242:, :]*=-.75
    truth=(base[...,None]+chroma).clip(0.,255.)
    shaded=(base[...,None]-36.)/2.95+chroma/1.8
    shaded+=np.sin(t[...,None]/16.)*np.array([5.,3.,-4.])
    mask=engine55.cdf(d/.49)
    edge=.044*(np.exp(-((d-1.4)/.54)**2)-.65*np.exp(-((d+1.4)/.59)**2))
    observed=truth+(shaded-truth)*(mask+edge)[...,None]
    observed+=np.random.default_rng(seed).normal(size=observed.shape)*.7
    return Image.fromarray(np.rint(observed).clip(0,255).astype('uint8')),box,d,truth


def check_accuracy():
    for screen,angle in ((False,24.),(False,-35.),(True,24.),(True,5.)):
        im,b,d,truth=sample(screen,angle)
        out,(note,)=repair.restore(im,[b])
        assert note['color_local_samples']>=5 and note['color_seam']
        assert bool(note['period_px'])==screen
        # Compare with the same channel fit without either refinement.
        with patch.object(response,'_local',new=lambda raw,core,*a:core), \
             patch.object(response,'_ring_profile',return_value=None):
            base,_=repair.restore(im,[b])
        a,before=abs(np.asarray(out)-truth),abs(np.asarray(base)-truth)
        for area in (d>3.,abs(d)<2.5):
            assert a[area].mean()<.80*before[area].mean()
        allowed=np.asarray(polyshape.mask(im.size,[b]))>0
        assert np.array_equal(np.asarray(im)[~allowed],np.asarray(out)[~allowed])
    print('Color calibration, mild seams and screen detail OK')


def check_trace(im,boxes,index=0):
    kw=dict(block_type='uniform',surface='flat')
    out,notes=repair.restore(im,boxes,**kw)
    t=pixel_trace.inspect(im,boxes,index,**kw)
    assert t.color and t.report==notes[index]
    assert np.array_equal(t.image,np.array(out)[t.region])
    previous=t.original
    for key in t.history:
        a,b=t.pair(key)
        assert np.array_equal(previous,a),key
        mask=np.any(a!=b,axis=2)
        assert not (mask&~t.owned).any() and mask.sum()==t.count(key)
        if mask.any():
            assert ui.render(t,key,'weights') and ui.render(t,key,'lit')
        previous=b
    assert np.array_equal(previous,t.pair('final')[1])
    for lang in ('zh','ja','en'):
        with patch.object(ui_locale,'LANG',lang):
            for key in (*t.groups,*t.owner,'final'):
                assert steps.word(key) and all(steps.details(t,key))
    assert pixel_trace.current.get() is None
    return t


def check_routes():
    from test_color import sample as toned
    from test_color_small import fixture as small
    from test_color_response import fixture
    im,box,*_=sample(True)
    trace=check_trace(im,[box])
    assert all(trace.count(k)>0 for k in ('rgb_response','rgb_local','rgb_join','rgb_screen','rgb_detail'))
    assert not check_trace(im,[box,box],1).owned.any()
    assert not check_trace(im,[replace(box,override=0.)]).count('final')
    white=Image.new('RGB',im.size,'white')
    assert check_trace(white,[box]).report['color_skip']=='reference'
    bw=replace(box,color_override=False,x=box.x+74.,surface_override=surfaces.GRID)
    check_trace(im,[box,bw])
    check_trace(im,[bw,box],1)
    for case in [small(),toned(),fixture(ringing=False),fixture(neutral=True,ringing=False)]:
        check_trace(case[0],[case[1]])
    print('Color inspector, mixed overlaps, manual zero, skips and exact RGB replay OK')


def gui():
    root=tk.Tk()
    root.attributes('-alpha',0.)
    errors=[]
    root.report_callback_exception=lambda *ex: errors.append(ex)
    def wait(test):
        end=time.monotonic()+25.
        while not test():
            root.update()
            if errors or time.monotonic()>end:raise AssertionError(errors)
            time.sleep(.02)
    try:
        ed=api.Editor(root,block_type='uniform',surface='flat')
        root.geometry('880x580')
        root.update()
        im,box,*_=sample(True)
        bw=replace(box,color_override=False,x=box.x+74.,surface_override=surfaces.GRID)
        ed.im,ed.regions,ed.sel=im,(box,bw),0
        ed.rebuild()
        ed.select_ui()
        root.update()
        assert ui.supported(ed) and str(ed.buttons['inspect']['state'])=='normal'
        ed.buttons['inspect'].invoke()
        window=ed.pixel_inspector
        window.win.attributes('-alpha',0.)
        wait(lambda:window.trace is not None)
        window.set_filter('all')
        assert window.trace.color and 'rgb_edges' in window.rows
        window.set_layout('timeline')
        window.pick('rgb_detail')
        assert window.comparison
        window.set_view('weights')
        t=window.trace
        y,x=divmod(int(t.layers['rgb_detail'].indices[0]),t.shape[1])
        window.describe((x,y))
        assert steps.word('rgb_detail') in window.history.get('1.0','end')
        assert 'rgb_join' in window.rows
        window.step(1)
        wait(lambda:window.trace is not None and window.trace.index==1)
        assert not window.trace.color and 'rgb_join' not in window.rows
        window.step(-1)
        wait(lambda:window.trace is not None and window.trace.index==0)
        assert window.trace.color and window.trace.history==window.rows[:len(t.history)]
        window.close()
        assert not errors
    finally:
        root.destroy()
    print('Live inspector switching between color and B&W OK')


if __name__=='__main__':
    cv2.setNumThreads(1)
    check_accuracy()
    check_routes()
    gui()
