from ui_locale import tr
"""单色印刷网点、渐变、彩色覆层和编辑器状态回归。仅使用合成数据。"""
from pathlib import Path
from dataclasses import replace
import os,sys,tempfile,json,time
import numpy as np
from PIL import Image
import clean_beta as app,repair,color_restore as cr,engine55,polyshape as poly

def sample(tone=True):
    y,x=np.mgrid[0:196,0:320].astype('f')+.5
    r=app.Region(161,96,164,29,0 if tone else -22.,book_color=True)
    u,v=r.axes()
    a=(x-r.x)*u[0]+(y-r.y)*u[1]
    b=(x-r.x)*v[0]+(y-r.y)*v[1]
    d=np.minimum(r.w*.5-abs(a),r.h*.5-abs(b))
    ink=np.array([162.,58.,184.] if tone else [253.,103.,68.])
    grey=.74+.045*np.sin(a/14.)
    if tone:grey+=.2*np.sin(2*np.pi*x/2.86)*np.cos(2*np.pi*y/2.86)
    grey=np.where((x<28)|(abs(a-3.)<1.),0.,grey)
    grey=np.where(x>278,1.,grey)
    base=ink+(255.-ink)*grey[...,None]
    alpha=.57
    raw=ink+(base-ink)*(1.-alpha*engine55.cdf(d/.45))[...,None]
    return Image.fromarray(np.rint(raw).astype('uint8')),r,base,d

def pixels(folder):
    for pattern in (True,False):
        im,r,base,d=sample(pattern)
        before=im.tobytes()
        out,notes=repair.restore(im,(r,))
        assert len(notes)==1
        info=notes[0]
        assert info['color_toned'] and abs(info['opacity_used']-.57)<.015
        assert (abs(info['period_px']-2.86)<.04) if pattern else info['period_px']==0
        allowed=np.asarray(poly.mask(im.size,[r]))>0
        assert np.array_equal(np.asarray(out)[~allowed],np.asarray(im)[~allowed])
        err=np.abs(np.asarray(out)-base).mean(2)
        print('pattern',pattern,'core and boundary RGB MAE',err[d>3].mean(),err[abs(d)<1.6].mean(),flush=True)
        assert err[d>3].mean()<2 and err[abs(d)<1.6].mean()<3
        assert im.tobytes()==before
        assert repair.restore(im,(r,r))[0].tobytes()==out.tobytes()
        assert repair.restore(im,(replace(r,override=0.),))[0].tobytes()==before
        assert repair.restore(im,(replace(r,book_color=False),))[1][0]['algorithm']!='color'
        file=folder/('a.png' if pattern else 'b.png')
        im.save(file)
        target=folder/file.stem
        app.save(file,im,(r,),target,fmt='webp')
        doc=json.loads((target/'detections.json').read_text('utf8'))
        assert doc['book_color'] and app.decode_marks(doc,im.size)==(r,)
        with Image.open(target/'clean.webp') as f:assert f.convert('RGB').tobytes()==out.tobytes()
    blank=Image.new('RGB',(320,196),'white')
    same,infos=repair.restore(blank,(r,))
    assert infos[0]['color_skip']=='reference' and same.tobytes()==blank.tobytes()
    # 多色、黑色透明叠层。
    y,x=np.mgrid[:196,:320]
    orig=np.stack([105+x*.4,170+np.cos(x/17.)*45,190+70*np.sin(x/31.)],axis=2).clip(0,255)
    region=app.Region(160,96,160,32,book_color=True)
    in_box=(x>=80)&(x<240)&(y>=80)&(y<112)
    arr=np.where(in_box[...,None],orig*.48,orig).round().astype('uint8')
    out,info=repair.restore(Image.fromarray(arr),(region,))
    assert not info[0]['color_toned'] and abs(np.asarray(out)-orig)[84:108,84:236].mean()<3

def ui(folder):
    import tkinter as tk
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
    try:
        ed.load(folder/'a.png')
        wait()
        assert not ed.book_color and not ed.regions
        book=(ed.block_type,ed.surface)
        buttons=ed.typebar.surface_buttons
        assert all(b.winfo_ismapped() for b in buttons.values())
        buttons['color'].invoke()
        wait()
        assert ed.book_color and not ed.regions
        ed.auto_select()
        wait()
        assert ed.regions and all(t.color_page and t.color_override is None for t in ed.regions)
        assert (ed.block_type,ed.surface)==book and tr('彩色') in ed.current_preview_label()
        assert ed.results[ed.regions][1][0]['algorithm']=='color'
        def menu(index):
            from unittest.mock import patch
            b=ed.buttons['fine']
            assert b.winfo_ismapped() and b['state']=='normal'
            with patch.object(tk.Menu,'tk_popup',lambda m,*args:root.after_idle(lambda:m.invoke(index))):
                b.invoke()
            wait()
        # 三个框依次指定黑白、彩色、随书。
        ed.commit((ed.regions[0],app.Region(197,96,57,26),app.Region(235,96,19,25)),0)
        wait()
        menu(2)
        assert ed.regions[0].color_override is False and not ed.active_color()
        ed.sel=1
        ed.select_ui()
        menu(4)
        assert ed.regions[1].color_override is True and ed.active_color()
        assert [r.color_page for r in ed.regions]==[False,True,True]
        buttons['flat'].invoke()
        wait()
        assert [r.color_page for r in ed.regions]==[False,True,False]
        assert [i['algorithm']=='color' for i in ed.results[ed.regions][1]]==[False,True,False]
        ed.history(False)
        wait()
        assert not ed.book_color and [r.color_override for r in ed.regions]==[False,None,None]
        assert not any(r.color_page for r in ed.regions)
        ed.history(True)
        wait()
        menu(1)
        assert ed.regions[1].color_override is None
        ed.history(False)
        wait()
        buttons['color'].invoke()
        wait()
        ed.sel=2
        ed.select_ui()
        assert ed.algorithm=='color' and ed.active_color()
        root.geometry('880x580')
        wait()
        assert not {'frame_color','frame_type'} & ed.buttons.keys()
        for b in (*buttons.values(),ed.buttons['fine']):
            assert b.winfo_ismapped() and b.winfo_width()+1>=b.winfo_reqwidth(),(b['text'],b.winfo_width(),b.winfo_reqwidth())
        orig=ed.regions
        assert ed.flush_draft(force=True)
        ed.load(folder/'b.png')
        wait()
        assert ed.book_color and (ed.block_type,ed.surface)==book
        ed.commit((app.Region(110,77,31,9),),0)
        assert ed.regions[0].color_page and ed.regions[0].color_override is None
        buttons['flat'].invoke()
        wait()
        ed.load(folder/'a.png')
        wait()
        assert not ed.book_color and [r.color_override for r in ed.regions]==[False,True,None]
        assert [r.color_page for r in ed.regions]==[False,True,False]
        buttons['color'].invoke()
        wait()
        assert ed.regions==orig
        other=folder/'other'
        other.mkdir()
        sample()[0].save(other/'else.png')
        ed.load(other/'else.png')
        wait()
        assert not ed.book_color and not ed.regions
        ed.load(folder/'a.png')
        wait()
        assert ed.book_color and ed.regions==orig
    finally:
        root.destroy()

if __name__=='__main__':
    from unittest.mock import patch
    with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,MANGADECENSOR_PREFS_DIR=tmp):
        folder=Path(tmp)
        pixels(folder)
        ui(folder)
    print('Color ink, grid, gradient, RGB, clipping, undo, restart and book isolation OK',flush=True)
