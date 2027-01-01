from ui_locale import tr
"""从自动标注到人工调整再到统一导出。仅使用合成图片和临时标注库。"""
import os,threading,tempfile,time,tkinter as tk
from unittest.mock import patch
from pathlib import Path
from dataclasses import replace
import numpy as np
from PIL import Image
import clean_beta as api,clean_batch as cb,annotations,bookstore,batch_window,repair,draft_scan
from test_recovery import pattern

def workers(base):
    src=base/'workers'
    src.mkdir()
    for i in range(3):pattern(1).save(src/f'{i}.png')
    (src/'bad.png').write_bytes(b'bad')
    settings=dict(book_color=False,scanner='modern',recursive=False)
    catalog=bookstore.Catalog(base/'worker.sqlite3')
    sid=catalog.create(src,'test',settings=settings)
    todo=list(enumerate(['0.png','bad.png','1.png','2.png']))
    events=[]
    draft_scan.run(catalog,sid,src,todo,settings,2,threading.Event(),events.append)
    assert sorted(m[1] for m in events if m[0]=='saved')==[0,2,3]
    assert [m[1] for m in events if m[0]=='failed']==[1]
    assert not list(src.glob('*.json')) and not list(src.glob('*/'))
    doc,v=catalog.page(sid,'1.png')
    assert v==1 and doc['count']>=3
    try:draft_scan.run(catalog,sid,src,[(0,'1.png')],settings,1,threading.Event(),events.append)
    except ValueError:pass
    else:raise AssertionError('concurrent edit overwritten')
    assert catalog.page(sid,'1.png')==(doc,v)
    from test_color import sample
    sample()[0].save(src/'color.png')
    draft_scan.run(catalog,sid,src,[(0,'color.png')],dict(settings,book_color=True),1,threading.Event(),events.append)
    doc,v=catalog.page(sid,'color.png')
    assert doc['book_color'] and doc['count'] and all(r.color_page for r in api.decode_marks(doc,doc['image_size_wh']))
    print('Parallel drafts, per-page failure, concurrent edit guard and color OK',flush=True)

def ui(base):
    src=base/'book'
    src.mkdir()
    for n in range(5):pattern(1).save(src/f'{n}.png')
    before={p:cb.digest(p) for p in src.iterdir()}
    root=tk.Tk()
    root.attributes('-alpha',0)
    errors=[]
    root.report_callback_exception=lambda *args:errors.append(args[1])
    ed=api.Editor(root)
    def show(self):
        self.top.attributes('-alpha',0.)
        self.top.geometry('860x590')
        self.top.deiconify()
        self.refresh()
    def wait():
        limit=time.monotonic()+65
        while True:
            root.update()
            if errors:raise errors[0]
            if not (ed.busy or ed.pending or ed.save_timer or ed.live_job or ed.live_wait or ed.batch_window.running):return
            if time.monotonic()>limit:raise TimeoutError(ed.batch_window.info['text'])
            time.sleep(.012)
    def enter(i):
        w.tree.selection_set(str(i))
        w.edit()
        wait()
    try:
        with patch.object(batch_window.BatchWindow,'show',show),patch.object(api.messagebox,'showerror',side_effect=AssertionError):
            ed.open_book(src)
            wait()
            w=ed.batch_window
            w.parallel.current(1)
            dest=w.dest
            assert not dest.exists() and not w.job
            for name in ('run','annotate','stop','marks','manage'):
                b=w.buttons[name]
                assert b.winfo_ismapped() and b.winfo_width()>=b.winfo_reqwidth()-1,(name,b.winfo_width(),b.winfo_reqwidth())
            assert w.buttons['run']['state']=='disabled' and w.buttons['annotate']['state']=='normal'
            enter(0)
            ed.commit((api.Region(148,351,154,36,90,override=.71),),0)
            ed.batch()
            wait()
            enter(1)
            ed.save_batch_page()
            ed.batch()
            wait()
            originals={k:ed.catalog.page(w.sid,k) for k in ('0.png','1.png')}
            assert originals['1.png'][0]['count']==0
            first=threading.Event()
            proceed=threading.Event()
            real=draft_scan.detect_one
            def slow(*args):
                first.set()
                assert proceed.wait(20)
                return real(*args)
            with patch.object(repair,'restore',side_effect=AssertionError('render during scan')),patch.object(cb.Batch,'create',side_effect=AssertionError('output during scan')):
                with patch.object(draft_scan,'detect_one',side_effect=slow):
                    w.buttons['annotate'].invoke()
                    assert w.annotating and w.buttons['run']['state']=='disabled'
                    assert first.wait(15)
                    w.buttons['stop'].invoke()
                    proceed.set()
                    wait()
                assert len(w.inputs)==3 and not dest.exists() and not w.job,(w.info['text'],w.issues)
                sid=w.sid
                w.open_book(src)
                wait()
                assert w.sid==sid and len(w.inputs)==3
                real=api.detect_page
                with patch.object(api,'detect_page',wraps=real) as calls:
                    w.buttons['annotate'].invoke()
                    wait()
                    assert calls.call_count==2
                assert all(ed.catalog.page(w.sid,k)==v for k,v in originals.items())
                assert len(w.inputs)==5 and not dest.exists() and not w.job and w.inputs['2.png']['count']>=3
                assert w.buttons['run']['state']=='normal' and w.buttons['annotate']['state']=='disabled'
                assert w.item(2)['label'] in (tr('已自动标注'),tr('低评分'))
                assert ed.catalog.latest(src)['id']==sid
                assert not list(src.glob('*.json'))
            w.filter(tr('无框'))
            assert w.tree.get_children()==('1',)
            w.filter(tr('全部'))
            enter(2)
            assert len(ed.regions)>=3
            ed.sel=0
            ed.change_one(replace(ed.regions[0],override=.39))
            ed.batch()
            wait()
            assert w.inputs['2.png']['input_kind']=='manual'
            assert not dest.exists()
            w.open_book(src)
            wait()
            assert w.inputs['2.png']['detections'][0]['opacity_override']==.39
            # Compare batch output with the editor's v2 preview. Omitting
            # the algorithm here would exercise the legacy v1 Python API.
            expected=repair.restore(api.open_rgb(src/'2.png'),ed.regions,**ed.restore_options())[0]
            with patch.object(api,'detect_page',side_effect=AssertionError('export re-detected')):
                w.buttons['run'].invoke()
                wait()
            assert w.job and not w.job.auto_detect
            job=cb.Batch.load(w.job.root)
            assert all(p['status'] in cb.DONE for p in job.pages),job.pages
            assert [p['input_kind'] for p in job.pages]==['manual']*3+['detected']*2
            with Image.open(job.paths(2)['clean.'+job.fmt]) as out:
                assert np.array_equal(out.convert('RGB'),expected)
            assert all(cb.digest(p)==h for p,h in before.items())
            print('Draft-only scan, pause, resume, manual and zero-box pages, reopen, no detection at export OK',flush=True)
    finally:
        if ed.batch_window and ed.batch_window._paint:
            ed.batch_window.top.after_cancel(ed.batch_window._paint)
        root.destroy()

if __name__=='__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,MANGADECENSOR_PREFS_DIR=str(Path(tmp)/'prefs')):
        workers(Path(tmp))
        ui(Path(tmp))
