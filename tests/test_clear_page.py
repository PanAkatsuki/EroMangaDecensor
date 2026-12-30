"""Clear all active boxes on one page, undo, and retain the explicit empty draft."""
import os
from pathlib import Path
import tempfile
import time
import tkinter as tk
from unittest.mock import patch

import batch_window
import clean_beta as api
from test_manual_pick import sheet
from ui_locale import tr


def run(folder):
    src=folder/'book'
    src.mkdir()
    for n in range(2):
        sheet().save(src/f'{n}.png')
    original={p:p.read_bytes() for p in src.iterdir()}
    root=tk.Tk()
    root.attributes('-alpha',0.)
    errors=[]
    root.report_callback_exception=lambda *args:errors.append(args[1])
    ed=api.Editor(root)
    root.geometry('880x580')
    clear=ed.buttons['clear_page']

    def show(window):
        window.top.attributes('-alpha',0.)
        window.top.deiconify()
        window.refresh()

    def wait():
        until=time.monotonic()+30
        while True:
            root.update()
            if errors:raise errors[0]
            if not (ed.busy or ed.live_wait or ed.live_job or ed.pending or ed.save_timer
                    or ed.batch_window and ed.batch_window.running):return
            if time.monotonic()>until:raise TimeoutError
            time.sleep(.01)

    def enter(i):
        w.tree.selection_set(str(i))
        w.edit()
        wait()

    try:
        with patch.object(batch_window.BatchWindow,'show',show),patch.object(api.messagebox,'showerror',side_effect=AssertionError):
            wait()
            assert clear['text']==tr('清空本页') and clear['state']=='disabled'
            ed.heading.config(text=tr('选区   {0}','100'))
            root.update_idletasks()
            for b in (ed.heading,ed.buttons['inspect'],clear):
                assert b.winfo_ismapped() and b.winfo_width()>=b.winfo_reqwidth()-1,(b['text'],b.winfo_geometry(),b.winfo_reqwidth(),b.master.winfo_geometry())
            ed.open_book(src)
            wait()
            w=ed.batch_window
            enter(0)
            box=api.Region(96,56,86,14,override=.61)
            ed.commit((box,),0)
            ed.batch()
            wait()
            other=ed.catalog.page(w.sid,'0.png')
            enter(1)
            held=((api.Region(92,161,53,12),'check'),)
            ed.withheld=held
            ed.commit((box,api.Region(249,127,87,7,angle=1.,origin='manual')),1)
            prior=ed.snapshot()
            ed.switch('original')
            assert clear['state']=='disabled'
            ed.switch('edit')
            ed.drag={'op':'move'}
            clear.invoke()
            ed.drag=None
            assert ed.snapshot()==prior
            ed.toggle_draw()
            clear.invoke()
            assert ed.snapshot()==((),None) and not ed.draw and ed.withheld==held
            assert clear['state']=='disabled' and ed.list.curselection()==(0,)
            clear.invoke()
            ed.buttons['undo'].invoke()
            assert ed.snapshot()==prior and ed.withheld==held
            ed.buttons['redo'].invoke()
            assert ed.snapshot()==((),None)
            ed.buttons['undo'].invoke()
            ed.sel=None
            ed.select_ui()
            assert clear['state']=='normal'
            clear.invoke()
            wait()
            assert ed.saved==() and ed.withheld==held
            ed.batch()
            wait()
            w.open_book(src)
            wait()
            doc=w.inputs['1.png']
            assert doc['count']==0 and doc['detections']==[] and doc['input_kind']=='manual'
            assert len(doc['withheld'])==1 and w.buttons['annotate']['state']=='disabled'
            assert ed.catalog.page(w.sid,'0.png')==other
            enter(1)
            assert not ed.regions and ed.withheld and not ed.undo
            assert {p:p.read_bytes() for p in src.iterdir()}==original
    finally:
        root.destroy()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        with patch.dict(os.environ,MANGADECENSOR_PREFS_DIR=str(Path(tmp)/'prefs')):
            run(Path(tmp))
    print('One-page clear, undo, redo, explicit empty draft and other-page isolation OK')
