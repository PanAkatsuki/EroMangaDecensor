from ui_locale import tr
"""离线发布回归。只使用临时文件和已知几何图样。"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from PIL import Image
from test_adaptive_screen import fixture
import app_info as product
import clean_beta as api
import clean_batch as batch
import annotations
import algorithms
import bookmode
import page_export
import repair
import test_render
import surfaces


def sample():
    pictures=[]
    items=[]
    for k in range(4):
        im,r,*_=fixture(phase=k,stroke=True,angle=12,alpha=.49+.008*k)
        pictures.append(np.asarray(im))
        items.append(replace(r,x=r.x+k*im.width,override=None,
                     block_type_override='edge' if k in (1,3) else None,
                     surface_override=surfaces.GRID if k>=2 else None))
    return Image.fromarray(np.hstack(pictures)),tuple(items)


def results(im,items,kind='uniform',mode='flat'):
    return repair.restore(im,items,block_type=kind,surface=mode)


def assert_types(reports):
    assert [m['block_type_used'] for m in reports]==['uniform','edge','uniform','edge']
    assert [m['surface_requested'] for m in reports]==['flat','flat',surfaces.GRID,surfaces.GRID]


def assert_auto(reports):
    assert [m['block_type_used'] for m in reports]==['auto']*4
    assert [m['edge_hint'] for m in reports]==[None,'edge',None,'edge']
    assert [m['v2_algorithm'] for m in reports]==['flat','flat',surfaces.GRID,surfaces.GRID]
    assert [m['surface_requested'] for m in reports]==['flat','flat',surfaces.GRID,surfaces.GRID]


def mixed(im,items):
    expected,info=results(im,items)
    assert_types(info)
    # 两类交错的框，分别按类别求解后拼回，应与一次混合渲染完全相同。
    combined=np.asarray(im).copy()
    for kind in bookmode.TYPES:
        group=[replace(r,block_type_override=None) for r in items if bookmode.requested(r,'uniform')==kind]
        rendered,meta=results(im,group,kind)
        for r,report in zip(group,meta):
            k=int(r.x//216)
            assert info[k]==report
            sl=slice(216*k,216*(k+1))
            combined[:,sl]=np.asarray(rendered)[:,sl]
    assert np.array_equal(expected,combined)
    both=results(im,items,'edge',surfaces.GRID)[1]
    assert all(x['block_type_used']=='edge' and x['surface_requested']==surfaces.GRID for x in both)
    locked=tuple(replace(r,block_type_override=bookmode.requested(r,'uniform'),
                                 surface_override=surfaces.requested(r,'flat')) for r in items)
    assert np.array_equal(results(im,locked,'edge',surfaces.GRID)[0],expected)
    assert [p[0].size for p in test_render.render(im,items,'uniform',80)]==[im.size,im.size]
    r=items[1]
    with patch('pointbox.at_click',return_value=replace(r,block_type_override=None,surface_override=None)):
        fit=api.snap(im,replace(r,surface_override='flat'))
        assert fit.block_type_override=='edge' and fit.surface_override=='flat'
    doc=annotations.snapshot(api,im,items,(),'test')
    assert api.decode_marks(doc,im.size)==items
    for entry in doc['detections']:entry.pop('block_type_override')
    assert all(r.block_type_override is None for r in api.decode_marks(doc,im.size))
    doc['detections'][0]['block_type_override']='mystery'
    try:api.decode_marks(doc,im.size)
    except ValueError:pass
    else:raise AssertionError('invalid override accepted')
    print('mixed 4 combinations, same-type references, explicit selections, snap and legacy JSON OK',flush=True)


def gui(base,src,items):
    os.environ['MANGADECENSOR_PREFS_DIR']=str(base/'prefs')
    root=tk.Tk()
    root.attributes('-alpha',0.)
    ed=api.Editor(root,block_type='uniform',surface='flat')
    root.geometry('880x580')
    failures=[]
    root.report_callback_exception=lambda *args:failures.append(args)
    def wait():
        start=time.monotonic()
        while True:
            root.update()
            if failures:raise AssertionError(failures)
            if time.monotonic()-start>20:raise TimeoutError
            if not (ed.busy or ed.live_job or ed.live_wait or ed.pending or ed.save_timer):return
            time.sleep(.01)
    def menu(key,i):
        b=ed.buttons[key]
        assert b.winfo_ismapped() and b['state']=='normal'
        def popup(m,*args):root.after_idle(lambda:m.invoke(i))
        with patch.object(tk.Menu,'tk_popup',popup):b.invoke()
        wait()
        assert b['bg']==(api.MINT if i!=1 else api.BASE)
    try:
        wait()
        assert root.title()==product.TITLE
        ed.key(SimpleNamespace(keysym='F1',widget=ed.canvas,state=0))
        root.update()
        helpbox=root.grab_current()
        assert product.TITLE in helpbox.title() and helpbox.winfo_width()<root.winfo_width()
        button=next(w.children['license'] for w in helpbox.winfo_children() if 'license' in w.children)
        button.invoke()
        root.update()
        info=root.grab_current()
        assert info is not helpbox and tr('许可与声明 · ') in info.title()
        info.event_generate('<Escape>')
        root.update()
        assert root.grab_current() is helpbox
        helpbox.destroy()
        ed.load(src)
        wait()
        assert product.TITLE in root.title()
        ed.commit(tuple(replace(r,block_type_override=None,surface_override=None) for r in items),1)
        wait()
        assert [*ed.typebar.surface_buttons]==list(algorithms.KEYS)
        assert not {'frame_color','frame_type','ink'} & ed.buttons.keys()
        for w in (ed.buttons['fine'],ed.buttons['export'],*ed.typebar.surface_buttons.values(),ed.list):
            assert w.winfo_ismapped() and w.winfo_height()>12,(w,w.winfo_geometry())
        menu('fine',4)
        assert ed.active_color() and ed.algorithm=='flat'
        ed.history(False)
        wait()
        assert not ed.active_color() and algorithms.override(ed.regions[1],ed.surface) is None
        ed.history(True)
        wait()
        assert ed.active_color()
        ed.sel=2
        ed.select_ui()
        menu('fine',3)
        ed.sel=3
        ed.select_ui()
        menu('fine',3)
        fixed=ed.regions
        assert [algorithms.override(r,ed.surface) for r in fixed]==[None,'color',surfaces.GRID,surfaces.GRID]
        assert [m['algorithm']=='color' for m in ed.results[fixed][1]]==[False,True,False,False]
        expected,_=repair.restore(ed.im,fixed,algorithm='flat',block_type='uniform',surface='flat')
        ed.buttons['compare'].invoke()
        wait()
        assert ed.comparing() and ed.titles[0]['text']==tr('原图')
        assert np.array_equal(ed.results[fixed][0],expected)
        assert not np.array_equal(np.asarray(ed.im.convert('RGB')),expected)
        ed.switch('edit')
        menu('fine',1)
        assert algorithms.override(ed.regions[3],ed.surface) is None
        ed.choose_surface('color')
        wait()
        assert [r.color_page for r in ed.regions]==[True,True,False,True]
        menu('fine',3)
        ed.sel=0
        ed.select_ui()
        menu('fine',2)
        ed.choose_surface(surfaces.GRID)
        wait()
        assert not ed.active_color() and ed.algorithm==surfaces.GRID
        assert [algorithms.effective(r,ed.surface) for r in ed.regions]==['flat','color',surfaces.GRID,surfaces.GRID]
        assert ed.results[ed.regions][1][0]['surface_requested']=='flat'
        before=ed.regions
        ed.turn_page(1)
        wait()
        ed.turn_page(-1)
        wait()
        assert ed.regions==before
        ed.sel=None
        ed.select_ui()
        assert ed.method_label['text']==tr('多种恢复方式')
        print(f'{product.VERSION} F1, 880x580, three algorithms, mixed overrides, undo, redo, book defaults, comparison and draft reload OK',flush=True)
    finally:ed.close()


def atomic(base,src,im,items):
    sha=batch.digest(src)
    dest=base/'new-export'
    def save():
        return api.save(src,im,items,dest,fmt='png',source_hash=sha)
    with patch.object(api.poly,'mask',side_effect=OSError('interrupted')):
        try:save()
        except OSError as exc:assert 'interrupted' in str(exc)
        else:raise AssertionError
    assert not dest.exists()
    with patch.object(batch,'digest',return_value='changed'):
        try:save()
        except ValueError as exc:assert tr('编辑期间原图已改变，请重新打开后再导出。') in str(exc)
        else:raise AssertionError
    assert not dest.exists()
    dest.mkdir()
    unrelated=dest/'notes.txt'
    unrelated.write_text('keep')
    put=page_export._put_new
    def fail(p,q,owned):
        if owned:raise OSError('publish failed')
        put(p,q,owned)
    with patch.object(page_export,'_put_new',fail):
        try:save()
        except OSError as exc:assert 'publish failed' in str(exc)
        else:raise AssertionError
    assert list(dest.iterdir())==[unrelated] and unrelated.read_text()=='keep'
    save()
    check=json.loads((dest/'detections.json').read_text('utf8'))
    assert check['plan']=='flat'
    assert_auto(check['detections'])
    assert check['version']==product.TITLE and check['source_sha256']==sha
    assert api.decode_marks(check,im.size)==algorithms.bind(items,'flat',False)
    before={p:batch.digest(p) for p in dest.iterdir()}
    try:save()
    except FileExistsError:pass
    else:raise AssertionError
    assert before=={p:batch.digest(p) for p in dest.iterdir()}
    assert not list(base.rglob('.manga-export-*'))
    print('single-page staged export, failure rollback, source mismatch and existing file protection OK',flush=True)


def exported(base,folder,im,items,exe=None):
    marks={p.name:annotations.snapshot(api,im,items,(),batch.digest(p)) for p in folder.iterdir()}
    job=batch.Batch.create(folder,base/'batch',fmt='png',block_type='uniform',marks=marks)
    stop=threading.Event()
    job.run(api,stop,lambda e,*args:stop.set() if e=='page' else None,workers=1)
    assert job.pages[1]['status']=='pending'
    job=batch.Batch.load(job.root)
    job.run(api,workers=2)
    expected=repair.restore(im,items,algorithm='flat',block_type='uniform',surface='flat')[0]
    def verify(j):
        for index,page in enumerate(j.pages):
            assert page['status'] in batch.DONE,page
            paths=j.paths(index)
            doc=json.loads(paths['detections.json'].read_text('utf8'))
            assert_auto(doc['detections'])
            assert api.decode_marks(doc,im.size)==algorithms.bind(items,'flat',False) and doc['version']==product.TITLE
            with Image.open(paths['clean.'+j.fmt]) as pic:assert np.array_equal(pic.convert('RGB'),expected)
    verify(job)
    job.manual(api,0,im,items)
    verify(batch.Batch.load(job.root))
    print('mixed serial, pause, parallel resume and edit OK',flush=True)
    if exe:
        def launch(*args):
            subprocess.run([exe,'--export',*args],timeout=90,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
        target=base/'new-batch'
        launch(folder,'--marks',job.root/'batch.json','--format','webp','-j','2','-o',target)
        verify(batch.Batch.load(target))
        single=base/'single'
        launch(folder/'1.png','--marks',job.paths(0)['detections.json'],'--format','png','-o',single)
        with Image.open(single/'clean.png') as pic:assert np.array_equal(pic,expected)
        assert_auto(json.loads((single/'detections.json').read_text('utf8'))['detections'])
        print('Windows EXE mixed WebP batch and PNG single-page pixels OK',flush=True)


def main(exe=None):
    im,items=sample()
    with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ),patch.object(api.messagebox,'showerror',side_effect=AssertionError):
        base=Path(tmp)
        folder=base/'测试页'
        folder.mkdir()
        for i in range(1,4):im.save(folder/f'{i}.png')
        mixed(im,items)
        gui(base,folder/'1.png',items)
        atomic(base,folder/'1.png',im,items)
        exported(base,folder,im,items,exe)


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else None)
