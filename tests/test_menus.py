from ui_locale import tr
"""模拟 Windows 在菜单关闭后派发命令的行为，检查预览及整本标注的同步。"""
from pathlib import Path
import os,time
import tkinter as tk
import numpy as np
import clean_beta as api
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
        assert ed.method_label['text']==tr('平涂 · 反算')
        def set_mode(bar,key):
            button=bar.surface_buttons[key]
            assert button.winfo_ismapped() and str(button['state'])=='normal'
            button.invoke()
            wait()
            assert button['bg']==api.MINT
        assert [b['text'].strip() for b in ed.typebar.choices.values()]==[tr('无边缘'),tr('有边缘')]
        assert [b['text'] for b in ed.typebar.surface_buttons.values()]==[tr('平涂'),tr('网点')]
        for kind in ('uniform','edge'):
            ed.typebar.choices[kind].invoke()
            wait()
            for mode in ('adaptive_paper','flat'):
                set_mode(ed.typebar,mode)
                assert ed.block_type==kind and ed.surface==mode and report()['surface_requested']==mode
                assert report()['surface_used']=='flat' and report()['period_fallback']==(mode=='adaptive_paper')
                assert tr('平涂') in ed.method_label['text']
        for idx,mode in [(3,'adaptive_paper'),(2,'flat'),(1,None)]:
            pick(ed.buttons['fine'],idx)
            assert ed.regions[0].surface_override==mode and report()['surface_requested']==(mode or 'flat')
            assert ed.buttons['fine'].choice_popup.index('end')==3
            if mode=='adaptive_paper':assert tr('平涂') in ed.fine_hint['text']
        assert len(ed.buttons['fine'].winfo_children())==1
        ed.buttons['fixed'].invoke()
        wait()
        set_mode(ed.typebar,'adaptive_paper')
        assert ed.mode=='fixed' and report()['period_fallback']
        ed.typebar.choices['uniform'].invoke()
        wait()
        assert ed.mode=='fixed' and tr('平涂') in ed.titles[0]['text']
        ed.preview(True,kind='other')
        wait()
        set_mode(ed.typebar,'flat')
        assert ed.comparing() and ed.baseline and ed.method_label['text']==tr('平涂 · 反算')
        ed.typebar.choices['edge'].invoke()
        wait()
        assert ed.comparing() and ed.method_label['text']==tr('平涂 · 分区')
        print('single and compare in-place OK',flush=True)
        ed.switch('edit')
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
                w.typebar.color_buttons[active].invoke()
                wait()
                assert w.book_color==ed.book_color==active
                assert ed.catalog.latest(src)['settings']['book_color']==active
                assert all(b.winfo_ismapped() for b in w.typebar.color_buttons.values())
            for mode in ('adaptive_paper','flat','adaptive_paper'):
                set_mode(w.typebar,mode)
                assert w.surface==mode==ed.surface and w.top.grab_current()==w.top
                assert ed.catalog.latest(src)['settings']['surface']==mode
                for widget in (*w.typebar.surface_buttons.values(),w.typebar.clean_slider):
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
                ed.typebar.color_buttons[active].invoke()
                wait()
                assert w.book_color==ed.book_color==ed.batch_page[0].book_color==active
                assert ed.catalog.latest(src)['settings']['book_color']==active
                assert (report()['algorithm']=='color')==active
            saved=ed.regions
            for kind in ('uniform','edge'):
                ed.typebar.choices[kind].invoke()
                wait()
                assert ed.block_type==ed.batch_page[0].block_type==w.block_type==kind
                assert ed.catalog.latest(src)['settings']['block_type']==kind
                assert ed.regions==saved
                assert tr('平涂') in ed.method_label['text'] and report()['period_fallback']
            ed.batch()
            wait()
            w.typebar.choices['uniform'].invoke()
            wait()
            assert ed.block_type==w.block_type==ed.batch_page[0].block_type=='uniform'
            assert '降噪' not in ed.method_label['text']
            print('book type two-way sync OK',flush=True)
            w.typebar.sync('uniform',False,True,80,surface='flat')
            assert all(str(b['state'])=='disabled' for b in w.typebar.surface_buttons.values())
            assert all(b['state']=='disabled' for b in w.typebar.choices.values())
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
        assert ed.surface=='adaptive_paper' and ed.method_label['text'] ==tr('网点 · 精简同相位')
        assert '3.44' in ed.readout['text']
        from types import SimpleNamespace
        labels=[ed.compare_menu.entrycget(i,'label') for i in range(ed.compare_menu.index('end')+1)]
        assert tr('两种色块类型对比') in labels
        assert all(not any(t in s for t in ('历史算法','5.5','2.1','v1.','原版','反算对比 ·')) for s in labels)
        cache=ed.results[ed.regions]
        for key in ('F4','F5','F6','F7','F8'):
            ed.key(SimpleNamespace(keysym=key,state=0,widget=ed.canvas))
            wait()
            assert ed.mode=='edit' and ed.results[ed.regions] is cache
        new=api.repair.restore(im,[r],surface='adaptive_paper',block_type='uniform')[0]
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
        ed.compare_menu.invoke(tr('两种色块类型对比'))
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
