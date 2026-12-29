from ui_locale import tr
"""模拟 Windows 在 tk_popup 返回之后派发命令。本测试只使用合成图和临时偏好。"""
from pathlib import Path
import os
import tempfile
import time
import tkinter as tk
from unittest.mock import patch
import numpy as np
import angle_step
import clean_beta as app
from test_surface import example


def run(base):
    os.environ['MANGADECENSOR_PREFS_DIR']=str(base/'prefs')
    image,box=example(False)
    page=base/'sample.png'
    image.save(page)
    root=tk.Tk()
    root.attributes('-alpha',0.)
    root.geometry('880x580')
    errors=[]
    root.report_callback_exception=lambda *args:errors.append(args[1])
    ed=app.Editor(root)
    def wait():
        begin=time.monotonic()
        while True:
            root.update()
            if errors:raise errors[0]
            if not (ed.busy or ed.pending or ed.live_job or ed.live_wait or ed.save_timer):return
            if time.monotonic()-begin>25:raise TimeoutError
            time.sleep(.01)
    def choose(index,value=None):
        before=ed.regions
        def posted(menu,*args):
            assert menu.index('end')==11
            assert menu.entrycget(11,'label').startswith(tr('自定义角度…'))
            if index is not None:
                root.after_idle(lambda:menu.invoke(index))
        with patch.object(tk.Menu,'tk_popup',posted),patch.object(angle_step.simpledialog,'askstring',return_value=value):
            ed.buttons['step'].invoke()
            wait()
        assert ed.regions==before
    try:
        wait()
        ed.load(page)
        wait()
        ed.commit((box,),0)
        wait()
        assert ed.turn_step==1.
        for index,step in enumerate((.1,.25,.5,1,2,5,10,15,45,90)):
            choose(index)
            assert ed.turn_step==step and angle_step.read()==step
            for key in ['left','right']:
                assert ed.buttons[key]['text'].endswith(f'{step:g}°')
        choose(1)
        ed.buttons['right'].invoke()
        wait()
        assert np.isclose(ed.regions[0].angle,.25)
        ed.buttons['left'].invoke()
        wait()
        assert np.isclose(ed.regions[0].angle,0)
        ed.targets['inner'].invoke()
        choose(11,'0.37')
        before=ed.regions[0]
        ed.buttons['left'].invoke()
        wait()
        r=ed.regions[0]
        assert np.isclose(r.angle,-.37) and r.outline()==before.outline()
        ed.targets['outer'].invoke()
        ed.buttons['right'].invoke()
        wait()
        moved=ed.regions[0]
        assert moved.rect()==r.rect() and not np.allclose(moved.outline(),r.outline())
        edge=np.diff(np.asarray(moved.outline())[:2],axis=0)[0]
        assert np.isclose(np.degrees(np.arctan2(edge[1],edge[0])),.37)
        ed.history(False)
        wait()
        assert ed.regions[0]==r
        choose(11,None)
        choose(None)
        assert ed.turn_step==.37 and angle_step.read()==.37
        with patch.object(angle_step.simpledialog,'askstring',side_effect=['0','0.001','181','0.01']),patch.object(angle_step.messagebox,'showwarning') as warning:
            ed.ask_step()
            assert warning.call_count==3 and ed.turn_step==.01
        choose(11,'0.37')
    finally:
        root.destroy()
    other=tk.Tk()
    other.attributes('-alpha',0.)
    try:
        reopened=app.Editor(other)
        other.update()
        assert reopened.turn_step==.37 and reopened.buttons['right']['text'].endswith('0.37°')
    finally:
        other.destroy()
    print('step choices, custom value, restart and three edit targets OK',flush=True)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
