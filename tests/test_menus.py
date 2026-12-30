from ui_locale import tr
"""模拟 Windows 在菜单关闭后派发命令的行为，检查预览及整本标注的同步。"""
from pathlib import Path
import os,time
import tkinter as tk
import numpy as np
import clean_beta as api
import algorithms
import traceback,tempfile
from test_surface import example
import batch_window
from unittest.mock import patch
def run(base):
    os.environ['MANGADECENSOR_PREFS_DIR']=str(base/'prefs')
    src=base/'book'
    src.mkdir()
    im,r=example()
    page=src/'one.png'
    im.save(page)
    root=tk.Tk()
    root.geometry('880x580+12+12')
    root.attributes('-alpha',0.)
    errors=[]
    root.report_callback_exception=lambda *e:(errors.append(e),traceback.print_exception(*e))
    ed=api.Editor(root)
    def wait():
        start=time.monotonic()
        while True:
            root.update()
            if errors or time.monotonic()-start>15:raise RuntimeError(errors)
            if not (ed.busy or ed.live_job or ed.live_wait or ed.pending or ed.save_timer or ed.batch_window and ed.batch_window.running):return
            time.sleep(.015)
    def pick(button,idx):
        assert button.winfo_ismapped() and button['state']!='disabled',(button,button['text'])
        def defer(menu,*args):
            # 别只调用 choose_surface。若弹出菜单后执行 destroy，会丢失命令。
            root.after_idle(lambda:menu.invoke(idx))
        with patch.object(tk.Menu,'tk_popup',defer):
            button.invoke()
        wait()
        print('menu pick',idx,button['text'],ed.surface,ed.method_label['text'],flush=True)
    def report():
        return ed.results[ed.regions][1][0]
    try:
        ed.load(page)
        wait()
        ed.commit((r,),0)
        wait()
        assert 'method' not in ed.buttons
        assert ed.method_label['text']==tr('平涂')
        def set_mode(bar,key):
            button=bar.surface_buttons[key]
            assert button.winfo_ismapped() and str(button['state'])=='normal'
            button.invoke()
            wait()
            assert button['bg']==api.MINT
        assert list(ed.typebar.surface_buttons)==list(algorithms.KEYS)
        assert not hasattr(ed.typebar,'color_buttons') and not hasattr(ed.typebar,'choices')
        assert not {'frame_type','frame_color','ink'} & ed.buttons.keys()
        assert [b['text'] for b in ed.typebar.surface_buttons.values()]==[tr('平涂'),tr('网点'),tr('彩色')]
        for mode in ('adaptive_paper','flat','color','flat'):
            set_mode(ed.typebar,mode)
            assert ed.algorithm==mode and (report()['algorithm']=='color')==(mode=='color')
            if mode!='color':
                assert report()['surface_requested']==mode
                assert report()['surface_used']=='flat' and report()['period_fallback']==(mode=='adaptive_paper')
                assert tr('平涂') in ed.method_label['text']
        for idx,mode in [(3,'adaptive_paper'),(4,'color'),(2,'flat'),(1,None)]:
            pick(ed.buttons['fine'],idx)
            assert algorithms.override(ed.regions[0],ed.surface)==mode
            if mode=='color':
                assert report()['algorithm']=='color'
            else:
                assert report()['surface_requested']==(mode or 'flat')
            assert ed.buttons['fine'].choice_popup.index('end')==4
            if mode=='adaptive_paper':assert tr('平涂') in ed.fine_hint['text']
        assert len(ed.buttons['fine'].winfo_children())==1
        ed.buttons['fixed'].invoke()
        wait()
        set_mode(ed.typebar,'adaptive_paper')
        assert ed.mode=='fixed' and report()['period_fallback']
        ed.buttons['compare'].invoke()
        wait()
        assert ed.comparing() and ed.titles[0]['text']==tr('原图')
        for mode in ('flat','color','adaptive_paper','flat'):
            set_mode(ed.typebar,mode)
            assert ed.comparing() and ed.algorithm==mode
            assert (report()['algorithm']=='color')==(mode=='color')
            assert ed.titles[0]['text']==tr('原图')
        ed.switch('edit')
        wait()
        def show(w):
            w.top.attributes('-alpha',0.)
            w.top.geometry('860x590+12+12')
            w.top.deiconify()
            w.top.grab_set()
            w.refresh()
        with patch.object(batch_window.BatchWindow,'show',show):
            ed.open_book(src)
            wait()
            w=ed.batch_window
            assert not hasattr(w,'method_box')
            assert w.sid==ed.sid and w.top.grab_current()==w.top
            for active in [True,False]:
                set_mode(w.typebar,'color' if active else 'flat')
                wait()
                assert w.book_color==ed.book_color==active
                assert ed.catalog.latest(src)['settings']['book_color']==active
                assert all(b.winfo_ismapped() for b in w.typebar.surface_buttons.values())
            for mode in ('adaptive_paper','flat','adaptive_paper'):
                set_mode(w.typebar,mode)
                assert w.surface==mode==ed.surface and w.top.grab_current()==w.top
                assert ed.catalog.latest(src)['settings']['surface']==mode
                for widget in w.typebar.surface_buttons.values():
                    assert widget.winfo_width()+1>=widget.winfo_reqwidth()
            w.tree.selection_set('0')
            w.edit()
            wait()
            assert report()['surface_requested']=='adaptive_paper'
            set_mode(ed.typebar,'flat')
            assert report()['surface_used']=='flat' and w.surface==ed.surface=='flat'
            set_mode(ed.typebar,'adaptive_paper')
            assert w.surface==ed.surface=='adaptive_paper'
            assert ed.batch_page[0].surface=='adaptive_paper'
            for active in [True,False]:
                set_mode(ed.typebar,'color' if active else 'adaptive_paper')
                wait()
                assert w.book_color==ed.book_color==ed.batch_page[0].book_color==active
                assert ed.catalog.latest(src)['settings']['book_color']==active
                assert (report()['algorithm']=='color')==active
            ed.sel=0
            ed.select_ui()
            pick(ed.buttons['fine'],2)
            saved=ed.regions
            for mode in ('color','adaptive_paper','flat'):
                set_mode(ed.typebar,mode)
                assert w.algorithm==ed.algorithm==mode
                assert ed.catalog.latest(src)['settings']['plan']==mode
                assert algorithms.effective(ed.regions[0],ed.surface)=='flat'
                assert report()['surface_requested']=='flat'
            assert ed.regions==saved
            ed.batch()
            wait()
            set_mode(w.typebar,'color')
            assert ed.algorithm==w.algorithm=='color' and ed.batch_page[0].book_color
            assert algorithms.effective(ed.regions[0],ed.surface)=='flat'
            print('book algorithm two-way sync OK',flush=True)
            w.typebar.sync('flat',locked=True)
            assert all(str(b['state'])=='disabled' for b in w.typebar.surface_buttons.values())
            assert not errors
            print('deferred menu commands, labels, preview, list, draft, repeat and per-frame OK',flush=True)
    finally:
        ed.close()

def compare(base):
    from test_adaptive_screen import fixture
    im,r,*_=fixture(noise=3.)
    src=base/'dots'
    src.mkdir()
    im.save(src/'grid.png')
    root=tk.Tk()
    root.attributes('-alpha',0.)
    ed=api.Editor(root)
    errors=[]
    root.report_callback_exception=lambda *e:(errors.append(e),traceback.print_exception(*e))
    def wait():
        start=time.monotonic()
        while True:
            root.update()
            if errors or time.monotonic()-start>15:raise RuntimeError(errors)
            if not (ed.busy or ed.live_job or ed.live_wait or ed.pending or ed.save_timer):return
            time.sleep(.01)
    try:
        ed.load(src/'grid.png')
        wait()
        ed.commit((r,),0)
        wait()
        assert ed.surface=='flat'
        ed.typebar.surface_buttons['adaptive_paper'].invoke()
        wait()
        info=ed.results[ed.regions][1][0]
        assert ed.algorithm==algorithms.GRID and info['surface_requested']==algorithms.GRID
        assert ed.method_label['text']==api.preview_label('auto',report=info)
        assert '3.44' in ed.readout['text']
        from types import SimpleNamespace
        assert not hasattr(ed,'compare_menu')
        assert ed.buttons['compare']['text']==tr('对比')
        cache=ed.results[ed.regions]
        for key in ('F4','F5','F6','F7','F8'):
            ed.key(SimpleNamespace(keysym=key,state=0,widget=ed.canvas))
            wait()
            assert ed.mode=='edit' and ed.results[ed.regions] is cache
        new=api.repair.restore(im,[r],surface='adaptive_paper',block_type='uniform',algorithm=algorithms.GRID)[0]
        assert np.array_equal(ed.results[ed.regions][0],new)
        assert ed.regions==(r,) and ed.surface=='adaptive_paper'
        ed.choose_region_surface('flat')
        wait()
        assert ed.results[ed.regions][1][0]['surface_used']=='flat'
        ed.choose_region_surface('screen')
        wait()
        assert ed.regions[0].surface_override=='adaptive_paper'
        assert np.array_equal(ed.results[ed.regions][0],new)
        ed.choose_region_surface(None)
        wait()
        ed.buttons['compare'].invoke()
        wait()
        assert ed.comparing()
        assert np.array_equal(ed.results[ed.regions][0],new)
        assert ed.catalog.latest(src)['settings']['surface']=='adaptive_paper'
        print('new grid selector, retired shortcuts, overrides and export cache OK',flush=True)
    finally:
        ed.close()
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as temp,patch.object(api.messagebox,'showerror',side_effect=AssertionError):
        run(Path(temp))
        compare(Path(temp))
