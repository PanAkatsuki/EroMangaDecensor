"""双击在编辑画布补框，自动检测和重新贴合不走手工兜底。"""
import os
from pathlib import Path
import tempfile
import time
import tkinter as tk
from unittest.mock import patch
import numpy as np
from PIL import Image,ImageDraw
import clean_beta as app
import manual_pick as manual
import frame_edit as frames


def sheet():
    im=Image.new('RGB',(360,270),'white')
    d=ImageDraw.Draw(im)
    d.rectangle((54,50,140,63),fill=(83,)*3)
    d.rectangle((206,124,292,130),fill=(219,)*3)
    return im


def verify():
    im=sheet()
    region=app.Region
    old=manual.original(im,np.array([95.,56.]),region)
    assert old is not None
    with patch.object(manual,'fit_local',side_effect=AssertionError('不应替换已有定位')):
        assert manual.pick(im,(95.,56.),region)==(old,'original')
    with patch('bar_review.classify',side_effect=AssertionError('手动补框不能受整页复核限制')):
        r,source=manual.pick(im,(250.,127.),region)
        assert source=='local' and r.inside((250.,127.)) and abs(r.h-7)<1.6 and abs(r.w-87)<2
    blank=Image.new('RGB',im.size,'white')
    for xy in [(0.,0.),(180.,180.),(359.8,269.8)]:
        r,source=manual.pick(blank,xy,region)
        assert source=='manual' and r.inside(xy) and r.origin=='manual' and frames.usable(r,blank.size)
        assert min(r.w,r.h)>=3 and max(r.w,r.h)<50
    for xy in [(-1.,10.),(360.,270.)]:
        assert manual.pick(im,xy,region)[0] is None
    with patch.object(manual,'starter',side_effect=AssertionError('自动检测不应补手动框')):
        assert app.detect_page(blank)[1:]==((),())
        assert app.scan_more(blank,(),'modern')==((),())
    print('legacy fit, pale thin strip, starter near corners, independent auto scan OK',flush=True)


def ui(folder):
    os.environ['MANGADECENSOR_PREFS_DIR']=str(folder/'prefs')
    path=folder/'page.png'
    sheet().save(path)
    root=tk.Tk()
    root.attributes('-alpha',0.)
    errors=[]
    root.report_callback_exception=lambda *e:errors.append(e)
    ed=app.Editor(root)
    root.geometry('1150x750')
    root.update()
    def wait():
        start=time.monotonic()
        while True:
            root.update()
            if errors:raise errors[0][1]
            if not(ed.busy or ed.live_job or ed.live_wait or ed.pending or ed.save_timer):return
            if time.monotonic()-start>30:raise TimeoutError
            time.sleep(.01)
    def event(seq,xy,t,mask=0):
        x,y=ed.screen(np.asarray(xy))
        ed.canvas.event_generate(seq,x=round(x),y=round(y),time=t,state=mask)
        root.update()
    def tap(xy,t):
        event('<ButtonPress-1>',xy,t)
        event('<ButtonRelease-1>',xy,t+20)
    def double(xy,t):
        tap(xy,t)
        assert not ed.busy
        tap(xy,t+130)
        wait()
    try:
        ed.load(path)
        wait()
        assert ed.mode=='edit' and not ed.regions
        tap((95,56),1000)
        wait()
        assert not ed.regions
        old_origin=ed.origin.copy()
        event('<ButtonPress-1>',(140,210),2000)
        event('<Motion>',(154,230),2040,256)
        event('<ButtonRelease-1>',(140,210),2080)
        assert not ed.regions and not np.allclose(ed.origin,old_origin)
        double((95,56),3000)
        assert len(ed.regions)==1 and ed.sel==0 and ed.regions[0].inside((95,56))
        tap((179,185),4000)
        assert ed.sel is None and len(ed.regions)==1
        tap((95,56),5000)
        assert ed.sel==0
        double((95,56),6000)
        assert len(ed.regions)==1
        r=ed.regions[0]
        q=np.asarray(r.outline())
        double((q[0]+q[1])*.5,7000)
        assert len(ed.regions)==1 and len(ed.regions[0].vertices)==5
        double((250,127),8000)
        assert len(ed.regions)==2 and ed.regions[-1].inside((250,127))
        double((80,182),9000)
        assert len(ed.regions)==3 and ed.regions[-1].origin=='manual'
        ed.history(False)
        wait()
        assert len(ed.regions)==2
        ed.buttons['add'].invoke()
        event('<ButtonPress-1>',(120,175),10000)
        event('<Motion>',(222,196),10040,256)
        assert len(ed.canvas.find_withtag('inner_guide'))==2
        event('<ButtonRelease-1>',(222,196),10080)
        wait()
        assert len(ed.regions)==3 and not ed.draw
        manual_box=ed.regions[-1]
        assert abs(manual_box.w-102)<2 and abs(manual_box.h-21)<2
        assert manual_box.margin>0 and manual_box.outline()!=frames.inner(manual_box)
        moved=frames.move(manual_box,np.array([1.,2.]),ed.im.size,'inner')
        assert moved.outline()==manual_box.outline() and moved.rect()!=manual_box.rect()
        assert not errors
        print('canvas real clicks, drag, edge insert, undo and spaced hand-drawn frames OK',flush=True)
    finally:
        root.destroy()


if __name__=='__main__':
    verify()
    with tempfile.TemporaryDirectory() as d:
        ui(Path(d))
