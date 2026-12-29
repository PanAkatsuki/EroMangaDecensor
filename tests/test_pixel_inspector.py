"""Pixel audit parity, stage masks, overlap ownership and native inspector controls."""
import os
import tempfile
import time
import tkinter as tk
import traceback
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import clean_beta as cb
from dataclasses import replace
import cv2
import numpy as np
import pixel_trace as audit
import pixel_inspector as ui
from halftone_pipeline import GROUPS
import repair, surfaces
from test_phase_match import small, mixed
from test_fallback_paper import page
from test_chroma import fixture as cast_page
from test_polygon_initial import sample as polygon
from test_narrow_rim import page as rim

opts=dict(surface=surfaces.GRID,block_type='uniform')
def check(im,regions,idx):
    a=audit.inspect(im,regions,idx,**opts)
    result,stats=repair.restore(im,regions,**opts)
    assert a.report==stats[idx] and np.array_equal(a.image,np.asarray(result)[a.region])
    assert len(a.history)==len(set(a.history))
    assert set(a.history)<=set(ui.MODULES)
    assert np.array_equal(a.layers['final'].indices,np.flatnonzero(np.any(a.original!=a.image,axis=2)&a.owned))
    touched=np.zeros(a.shape,bool)
    assert np.count_nonzero(a.owned)>=a.count("final")
    gray=np.asarray(im.convert('L'))[a.region].copy().ravel()
    for name in a.history:
        layer=a.layers.get(name)
        if layer is None:continue
        at=layer.indices
        assert (np.diff(at)>0).all() and a.owned.ravel()[at].all()
        touched.ravel()[at]=True
        if layer.before.ndim==1:
            assert np.array_equal(gray[at],layer.before),name
            gray[at]=layer.after
    assert touched.ravel()[a.layers['final'].indices].all()
    assert audit.current.get() is None
    for k in ('final',*a.history):
        color=np.array(ui.render(a,k,'mask'))
        assert (np.any(color!=[12,19,28],axis=2)).sum()==a.count(k)
    return a

def numeric():
    cv2.setNumThreads(1)
    im,boxes,*_=small(angle=47.)
    t=check(im,boxes,0)
    assert t.count('verify')==t.report['phase_pixels']>0
    assert t.count('inverse') and 'detect' in t.checks
    duplicate=check(im,(boxes[0],*boxes),1)
    assert not duplicate.owned.any()
    moved=replace(boxes[0],x=boxes[0].x+12.)
    check(im,(boxes[0],moved,boxes[1]),0)
    im,boxes,*_=mixed()
    t=check(im,boxes,0)
    assert t.count('secondary')==t.report['secondary_phase_pixels']>100
    assert t.count('phase')+t.count('secondary')==t.report['phase_pixels']
    for make in (lambda:page(kind='mottled'),lambda:page(kind='speck'),
                 lambda:polygon(0),lambda:polygon(3),cast_page,rim):
        im,r,*_=make()
        t=check(im,(r,),0)
        if t.report.get('fallback_pixels'):
            assert sum(t.count('fallback_'+k) for k in ('tone','spot','edge'))==t.report['fallback_pixels']

    im,boxes,*_=small(angle=47.)
    with ThreadPoolExecutor(2) as pool:
        traces=list(pool.map(lambda i:audit.inspect(im,boxes,i,**opts),(0,1)))
        assert traces[0].count('verify')>0 and traces[1].count('verify')==0
    assert audit.current.get() is None
    print('Pixel ownership, masks, raw values, mixed screens, paper, polygons and thread isolation OK')


def gui():
 root=tk.Tk()
 root.attributes('-alpha',0.)
 errors=[]
 def capture(*a):
    errors.append(''.join(traceback.format_exception(*a)))
 root.report_callback_exception=capture
 ed=cb.Editor(root,block_type='uniform',surface=surfaces.GRID)
 root.geometry('880x580')
 def wait(fn):
    start=time.monotonic()
    while not fn():
        root.update()
        if errors or time.monotonic()-start>18:raise RuntimeError(errors)
        time.sleep(.015)
 try:
    root.update()
    ed.im,ed.regions,*_=small(angle=47.)
    ed.sel=0
    ed.rebuild()
    ed.select_ui()
    root.update()
    b=ed.buttons['inspect']
    assert str(b['state'])=='normal' and b.winfo_width()>=b.winfo_reqwidth()
    b.invoke()
    ui=ed.pixel_inspector
    ui.win.attributes('-alpha',0.)
    ui.win.geometry('810x550')
    wait(lambda:ui.trace is not None)
    root.update()
    print('ready',ui.selected,ui.rows,ui.info['text'],ui.canvas.winfo_width(),ui.canvas.winfo_height(),flush=True)
    assert ui.view=='split' and ui.tab=='rules'
    assert ui.rows==list(GROUPS) and ui.selected=='texture'
    ui.choose_row(SimpleNamespace(y=ui.row_y['texture']+12))
    assert 'verify' in ui.rows
    ui.views['weights'].invoke()
    assert ui.image and ui.view=='weights'
    ui.describe((1,1))
    ui.set_view('split')
    ui.set_filter('ran')
    ui.set_layout('timeline')
    assert ui.selected=='verify'
    assert ui.comparison and ui.explanation.get('1.0','end').count('\n')>=3
    edge=SimpleNamespace(x=round(ui.divider*ui.canvas.winfo_width()),y=33)
    dest=SimpleNamespace(x=round(ui.canvas.winfo_width()*.74),y=33)
    ui.press(edge)
    ui.move(dest)
    ui.release(dest)
    assert .73<ui.divider<.75 and ui.pin is None
    ui.navigate(-1)
    assert ui.selected!='verify'
    ui.navigate(1)
    assert ui.selected=='verify'
    for name in ('orig','out','pre','post','split','mask','lit'):
        ui.set_view(name)
        root.update()
        assert ui.image is not None and not errors
    a=ui.trace
    y,x=divmod(int(a.layers['verify'].indices[0]),a.shape[1])
    p=np.rint(ui.pan+(np.array([x,y])+.5)*ui.scale)
    e=SimpleNamespace(x=int(p[0]),y=int(p[1]))
    ui.press(e);ui.release(e)
    print(ui.pin,ui.history.get('1.0','end'),flush=True)
    assert ui.pin==(x,y) and '→' in ui.history.get('1.0','end')
    assert {key for key,_ in a.pixel(x,y)} >= {'verify','inverse'}
    ui.show_final()
    assert ui.selected=='final'
    ui.zoom(1);ui.reset()
    ui.set_filter('all')
    ui.set_view('split')
    ui.choose('strip')
    assert ui.image is None and ui.comparison is None
    ui.choose('chroma')
    assert 'strip' in ui.rows
    root.update()
    ui.set_filter('changed')
    assert 'strip' not in ui.rows
    ui.step(1)
    wait(lambda:ui.trace is not None and ui.trace.index==1)
    print('next',ui.selected,ui.trace.count('final'),ui.count['text'],flush=True)
    assert ui.pin is None
    ui.set_filter('all')
    ui.set_layout('stage_view')
    ui.pick('phase_strength')
    assert ui.view=='weights' and ui.image and ui.comparison is None
    t=ui.trace
    y,x=np.unravel_index(t.phase_weights.sum(axis=0).argmax(),t.shape)
    ui.describe((x,y))
    assert '%' in ui.history.get('1.0','end')
    ui.pick('adaptive')
    assert ui.view=='split' and ui.comparison
    ui.views['weights'].invoke()
    assert ui.view=='weights'
    ui.show_final()
    assert ui.view=='split'
    ui.close()
    root.update()
    assert not errors and ed.pixel_inspector is None,errors
 finally:
    root.destroy()


if __name__=='__main__':
    numeric()
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(MANGADECENSOR_PREFS_DIR=tmp+'/prefs',LOCALAPPDATA=tmp)
        gui()
    print('Inspector selection, controls and pixel history OK')
