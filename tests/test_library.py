from ui_locale import tr
"""实测标注库与窗口。仅使用临时目录内的几何测试图和独立本地库。"""
import os,sys,tempfile,time,threading,traceback,sqlite3
from pathlib import Path
from unittest.mock import patch
from dataclasses import replace
from contextlib import ExitStack
import tkinter as tk
from PIL import Image
import numpy as np
import clean_beta as api, clean_batch as cb, batch_window, bookstore, book_ui, annotations
from test_recovery import pattern

def run(base):
    os.environ['MANGADECENSOR_PREFS_DIR']=str(base/'library')
    source=base/'漫画 A'
    source.mkdir()
    for i in range(3):pattern(i%2).save(source/f'{i+1}.png')
    before={p:cb.digest(p) for p in source.iterdir()}
    r=api.Region(148,351,154,36,90,override=.74)
    poly=r.reshape([tuple(r.point(a,b)) for a,b in [(-1,-1),(1,-1),(1,1),(0,1),(0,-.1),(-1,0)]])
    def stage(label,reg):
        data={p.name:annotations.snapshot(api,api.open_rgb(p),() if p.stem=='3' else (reg,),(),h) for p,h in before.items()}
        j=cb.Batch.create(source,base/label,fmt='png',marks=data)
        j.run(api)
        assert all(p['status'] in cb.DONE for p in j.pages)
        return j
    old=stage('漫画 A_Clean5.5',r)
    other=stage('漫画 A_Decensor175_2',poly)
    errors=[]
    def show(self):
        self.top.attributes('-alpha',0.)
        self.top.geometry('860x590')
        self.top.deiconify()
        self.refresh()
    def launch():
        root=tk.Tk()
        root.attributes('-alpha',0.)
        root.report_callback_exception=lambda *exc:(errors.append(exc),traceback.print_exception(*exc))
        editor=api.Editor(root)
        root.geometry('884x584')
        root.update()
        return root,editor
    def wait(save=True):
        start=time.monotonic()
        while True:
            root.update()
            if errors or time.monotonic()-start>35:raise RuntimeError(errors)
            if not (ed.busy or ed.live_job or ed.live_wait or ed.pending or (save and ed.save_timer) or ed.batch_window and ed.batch_window.running):return
            time.sleep(.015)
    def find_window():
        w=ed.batch_window
        for win in w.top.winfo_children() if w else ():
            if isinstance(win,book_ui.SourceDialog):
                win.attributes('-alpha',0.)
                assert len(win.entries)==2
                idx=next(i for i,(kind,e) in enumerate(win.entries) if kind=='old' and e['path']==old.root/'batch.json')
                win.tree.selection_set(str(idx))
                win.accept()
                return
        root.after(30,find_window)
    def choose(i):
        w=ed.batch_window
        w.tree.selection_set(str(i))
        w.edit()
        wait()
    detect=api.detect_page
    with ExitStack() as stack:
        stack.enter_context(patch.object(batch_window.BatchWindow,'show',show))
        stack.enter_context(patch.object(api.messagebox,'showerror',side_effect=RuntimeError))
        stack.enter_context(patch.object(api.messagebox,'askyesno',side_effect=AssertionError('unexpected prompt')))
        stack.enter_context(patch.object(api,'detect_page',side_effect=AssertionError('unexpected scan')))
        root,ed=launch()
        for name in ('book','open','batch','import','export'):
            b=ed.buttons[name]
            assert b.winfo_ismapped() and b.winfo_reqwidth()<=b.winfo_width()+1,(name,b.winfo_reqwidth(),b.winfo_width())
        assert len(ed.catalog.discover(source))==2
        root.after(80,find_window)
        ed.open_book(source)
        wait()
        w=ed.batch_window
        assert w.inputs['1.png']['count']==1 and w.item(2)['count']==0
        assert not w.annotating and w.sid
        for name in ('recent','manage','marks','run','close','pick','load'):
            b=w.buttons[name]
            assert b.winfo_ismapped() and b.winfo_reqwidth()<=b.winfo_width()+1,(name,b.winfo_reqwidth(),b.winfo_width())
        assert w.algorithm=='flat' and not hasattr(w,'choose_type')
        w.choose_surface('screen')
        wait()
        assert w.typebar.surface_buttons['adaptive_paper'].winfo_ismapped()
        for child in w.typebar.surface_buttons.values():
            print('toolbar',child.winfo_width(),child.winfo_reqwidth(),flush=True)
            assert child.winfo_width()+1>=child.winfo_reqwidth()
        w.typebar.surface_buttons['color'].invoke()
        wait()
        assert w.algorithm=='color' and w.book_color and ed.catalog.latest(source)['settings']['book_color']
        w.typebar.surface_buttons['adaptive_paper'].invoke()
        wait()
        choose(0)
        assert ed.algorithm==w.algorithm=='adaptive_paper' and not ed.book_color
        assert ed.surface=='adaptive_paper'
        ed.select_ui()
        ed.sel=0
        ed.select_ui()
        ed.choose_region_surface('flat')
        wait()
        assert ed.results[ed.regions][1][0]['surface_used']=='flat'
        ed.history(False)
        wait()
        assert ed.results[ed.regions][1][0]['surface_requested']=='adaptive_paper'
        ed.choose_surface('auto')
        wait()
        assert ed.surface==ed.batch_page[0].surface==w.surface=='adaptive_paper'
        assert ed.catalog.latest(source)['settings']['surface']=='adaptive_paper'
        for key in ('color','adaptive_paper'):
            ed.typebar.surface_buttons[key].invoke()
            wait()
            assert w.algorithm==ed.algorithm==key
            assert w.book_color==ed.book_color==ed.batch_page[0].book_color
            assert ed.catalog.latest(source)['settings']['plan']==key
        print('book and draft algorithm sync OK',flush=True)
        assert ed.regions==(r,) and not ed.dirty
        ed.commit((poly,),0)
        wait()
        assert ed.catalog.page(w.sid,'1.png')[0]['detections'][0]['vertices_xy']
        ed.history(False)
        ed.turn_page(1)
        wait()
        assert ed.page_pos==1 and not ed.dirty
        assert not ed.catalog.page(w.sid,'1.png')[0]['detections'][0]['vertices_xy']
        ed.commit((poly,),0)
        ed.history(False)
        ed.history(True)
        wait()
        assert not ed.dirty
        ed.delete()
        assert ed.dirty
        ed.close()
        root,ed=launch()
        assert ed.recent_book and ed.recent_book['cursor']=='2.png'
        ed.continue_book()
        wait()
        w=ed.batch_window
        assert ed.surface==w.surface=='adaptive_paper'
        print('surface book, per-box undo and draft reload OK',flush=True)
        assert ed.path==source/'2.png' and not ed.regions
        assert w.inputs['2.png']['count']==0
        assert not w.annotating
        print('discovery, chosen source, edit, undo, redo, close flush, reopen at zero-box page OK',flush=True)
        ed.commit((poly,),0)
        ed.batch()
        wait()
        session=ed.catalog.latest(source)
        assert session['boxes']==2
        w.choose_surface('flat')
        assert not hasattr(w,'choose_scanner') and not hasattr(w.typebar,'scanner')
        w.parallel.current(1)
        with patch.object(api,'detect_page',wraps=detect) as called:
            w.use_source('auto',None)
            wait()
            assert called.call_count==len(w.names)
        assert len(w.inputs)==len(w.names) and not w.annotating and not w.job
        assert all(doc['input_kind']=='detected' for doc in w.inputs.values())
        auto_id=w.sid
        w.use_source('blank',None)
        wait()
        assert not w.inputs and not w.annotating and w.sid!=auto_id
        w.use_source('local',ed.catalog.list(source)[2])
        wait()
        assert w.algorithm=='flat' and w.scanner=='modern'
        assert w.sid==session['id']
        choose(1)
        assert ed.regions==(poly,)
        ed.batch()
        wait()
        w.open_job(old.root)
        wait()
        initial={f:cb.digest(f) for f in old.paths(0).values()}
        choose(0)
        ed.commit((poly,),0)
        ed.turn_page(1)
        wait()
        ed.turn_page(-1)
        wait()
        assert ed.regions==(poly,) and ed.saved==(r,)
        assert all(cb.digest(f)==h for f,h in initial.items())
        ed.export()
        wait()
        assert w.job.open_page(api,0)[1]==(poly,)
        print('selection history and review drafts isolated from results until explicit update OK',flush=True)
        ed.close()
        root,ed=launch()
        ed.load(source/'2.png')
        wait()
        assert ed.regions==(poly,)
        ed.commit((r,),0)
        wait()
        assert not ed.dirty and ed.save_badge['text']==tr('标注已保存')
        ed.load(source/'1.png')
        wait()
        ed.load(source/'2.png')
        wait()
        assert ed.regions==(r,)
        ed.commit((poly,),0)
        with patch.object(ed.catalog,'save',side_effect=OSError('test storage error')):
            assert not ed.flush_draft()
            assert ed.dirty and tr('未保存') in ed.save_badge['text']
        assert ed.flush_draft() and not ed.dirty
        doc,rev=ed.catalog.page(ed.sid,ed.path.name)
        try:ed.catalog.save(ed.sid,ed.path.name,doc,rev-1)
        except ValueError:pass
        else:raise AssertionError('stale update accepted')
        assert all(cb.digest(p)==h for p,h in before.items())
        pattern(0).save(source/'2.png')
        ed.load(source/'2.png')
        wait()
        assert not ed.regions
        ed.open_book(source)
        wait()
        w=ed.batch_window
        assert '2.png' in w.issues and '2.png' not in w.inputs
        assert set(source.iterdir())==set(before)
        print('single page autosave, failed save retry, concurrent writer guard and source change OK',flush=True)
        ed.close()

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:run(Path(tmp))

