"""Bordered halftone inspector. Only synthetic screens, contours and stroke patterns."""
from types import SimpleNamespace
import tempfile
import time
import tkinter as tk
import os
from unittest.mock import patch

import clean_beta
import v2_steps
import edge_steps
import pixel_inspector as ui
import ui_locale
import halftone_steps as h
from test_release import sample as mixed
import cv2,numpy as np
from dataclasses import replace
from PIL import Image
import repair,pixel_trace,surfaces
from test_white import make
from test_foreground import sample
from test_polygon_initial import sample as poly


def cases():
    im,r,*_=make(code='plain',noise=9.,drop=18.,edge=True)
    for opts in ({},{'override':0.},{'override':.12},{'blend_strength':0},{'edge_strength':65},{'method':'classic'},{'line_strength':0},{'method':'adaptive'}):
        yield im,replace(r,**opts)
    raw,r,*_=sample()
    yield Image.fromarray(raw.astype('uint8')).convert('RGB'),r
    for p,a in ((2.985,.48),(4.,.56),(5.3,.78)):
        raw,r,*_=sample(period=p,alpha=a)
        yield Image.fromarray(raw.astype('uint8')).convert('RGB'),replace(r,blend_strength=55)
    for n in (0,3):
        im,r,*_=poly(n)
        yield im,r


def check(im,boxes,i,kind='edge',mode=surfaces.GRID):
    opts=dict(block_type=kind,surface=mode)
    expected,reports=repair.restore(im,boxes,**opts)
    a=pixel_trace.inspect(im,boxes,i,**opts)
    assert a.edged and a.report==reports[i]
    assert np.array_equal(a.image,np.asarray(expected)[a.region])
    assert len(a.history)==len(set(a.history)) and set(a.history)<=set(a.owner)
    assert len(a.groups)==7 and len(a.owner)==sum(map(len,a.groups.values()))==33
    assert np.array_equal(a.pair(a.history[-1])[1],a.pair('final')[1])
    state=a.original.copy()
    for n in a.history:
        before,after=a.pair(n)
        assert np.array_equal(before,state),n
        state=after
        mask=np.any(before!=after,axis=-1)
        assert not np.any(mask&~a.owned)
        assert a.count(n)==mask.sum(),n
    for lang in ('en','zh','ja'):
        with patch.object(ui_locale,'LANG',lang):
            for n in (*a.groups,*a.owner,'adaptive','final'):
                assert h.word(n) and all(h.details(a,n)),(lang,n)
    for n in a.groups:
        if not a.ran[n]:continue
        before,after=a.pair(n)
        assert np.any(before!=after,axis=2).sum()==a.count(n)
    return a


def numeric():
    seen=set()
    for im,r in cases():
        a=check(im,[r],0)
        seen.update(a.history)
        for name in ('edge_transition','edge_clean','edge_halo','edge_profile'):
            if a.count(name) and not a.facts['custom']:
                assert sum(edge_steps.side_counts(a,name))<=a.count(name)
    assert {'edge_fit','edge_mix','split_band','split_lines','edge_transition',
            'edge_protect','detail_model','edge_halo','edge_profile','edge_clean',
            'edge_release','phase','edge_shape','edge_amount','split_amount'}<=seen
    im,r=next(cases())
    a=check(im,[r,r],1)
    assert not a.owned.any() and a.count('final')==0
    check(im,[r,replace(r,x=r.x+21.)],0)
    q=tuple(tuple(r.point(*pt)) for pt in ((-1.,-1.),(1.16,-1.),(1.16,1.),(-1.,1.)))
    ext=check(im,[replace(r,vertices=q,independent=False)],0)
    assert ext.count('edge_extend')
    im,rs=mixed()
    check(im,rs,3,'uniform','flat')
    opts=dict(algorithm='flat',block_type='uniform',surface='flat')
    expected,reports=repair.restore(im,rs,**opts)
    for index in range(4):
        t=pixel_trace.inspect(im,rs,index,**opts)
        assert t.flat==(index<2) and not t.edged
        assert t.groups==(v2_steps.FLAT if t.flat else v2_steps.GRID)
        assert t.report==reports[index] and t.report['edge_hint']==rs[index].block_type_override
        assert np.array_equal(t.image,np.asarray(expected)[t.region])
        assert 'border' in t.history and 'edge_mix' not in t.history
        assert t.count('inverse') and t.count('final')
        if t.flat:
            assert 'flat_smooth' in t.history and 'flat_paper' in t.history
            assert 'detect' not in t.history and 'phase' not in t.history
            assert np.array_equal(pixel_trace.inspect(im,rs,index,block_type='uniform',
                                  surface='flat').image,t.image)
    assert pixel_trace.current.get() is None


def gui():
    root=tk.Tk()
    root.attributes('-alpha',0.)
    errors=[]
    root.report_callback_exception=lambda *err:errors.append(err)
    def wait(fn):
        until=time.monotonic()+28.
        while not fn():
            root.update()
            if errors or time.monotonic()>until:raise AssertionError(errors)
            time.sleep(.02)
    try:
        ed=clean_beta.Editor(root,block_type='uniform',surface='flat')
        root.geometry('880x580')
        root.update()
        ed.im,ed.regions=mixed()
        ed.sel=3
        ed.rebuild()
        ed.select_ui()
        root.update()
        assert ui.supported(ed) and str(ed.buttons['inspect']['state'])=='normal'
        ed.buttons['inspect'].invoke()
        window=ed.pixel_inspector
        window.win.attributes('-alpha',0.)
        window.win.geometry('810x550')
        wait(lambda:window.trace is not None)
        window.set_filter('all')
        assert window.rows==list(v2_steps.GRID)
        window.choose_row(SimpleNamespace(y=window.row_y['rim']+12))
        assert 'border' in window.rows and 'balance_rim' in window.rows
        window.pick('edge_inverse')
        assert window.trace.count('edge_inverse') and window.comparison
        window.set_view('weights')
        assert window.image
        t=window.trace
        y,x=divmod(int(t.layers['edge_inverse'].indices[0]),t.shape[1])
        window.describe((x,y))
        assert h.word('edge_inverse') in window.history.get('1.0','end')
        window.set_layout('timeline')
        assert window.rows[:len(t.history)]==t.history
        window.step(-1)
        wait(lambda:window.trace is not None and window.trace.index==2)
        assert not window.trace.edged and 'balance_rim' in window.rows and 'edge_mix' not in window.rows
        window.step(1)
        wait(lambda:window.trace is not None and window.trace.index==3)
        assert window.trace.report['edge_hint']=='edge' and 'border' in window.rows
        assert 'edge_mix' not in window.rows and window.trace.groups==v2_steps.GRID
        window.step(-1)
        wait(lambda:window.trace is not None and window.trace.index==2)
        window.step(-1)
        wait(lambda:window.trace is not None and window.trace.index==1)
        assert ui.supported(ed) and window.trace.flat and 'flat_smooth' in window.rows
        assert 'phase' not in window.rows and window.trace.groups==v2_steps.FLAT
        window.pick('inverse')
        assert window.image and window.comparison
        window.step(-1)
        wait(lambda:window.trace is not None and window.trace.index==0)
        assert window.trace.flat and window.trace.report['edge_hint'] is None
        window.close()
        assert not errors
    finally:
        root.destroy()


if __name__=='__main__':
    cv2.setNumThreads(1)
    numeric()
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(MANGADECENSOR_PREFS_DIR=tmp+'/prefs',LOCALAPPDATA=tmp)
        gui()
    print('Bordered inspector parity, ownership, multilingual rules, mixed mode switching and replay OK')
