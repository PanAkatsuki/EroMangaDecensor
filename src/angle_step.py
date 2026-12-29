"""编辑器的旋转步长，独立于漫画和批次标注。"""
from ui_locale import tr
from decimal import Decimal, InvalidOperation
from pathlib import Path
import json, os, tempfile
from typebar import choice_menu, show_choices
from tkinter import simpledialog, messagebox
from bookstore import location
import app_info as product

def checked(value):
    text=str(value).strip().removesuffix('°').strip().replace('，','.').replace(',','.')
    try:
        angle=Decimal(text)
        if angle.is_finite() and Decimal('0.01')<=angle<=180 and angle==angle.quantize(Decimal('0.01')):
            return float(angle)
    except (InvalidOperation, ValueError):pass
    raise ValueError(tr('请输入 0.01 到 180 之间的角度，最多两位小数。'))

def read():
    try:
        file=location().with_name('rotation.json')
        if not file.exists() and not product.custom_data():
            file=product.previous_file(file.name) or file
        return checked(json.loads(file.read_text('utf8'))['degrees'])
    except (ValueError,TypeError,OSError,KeyError):return 1.

def write(step):
    path=location().with_name('rotation.json')
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',encoding='utf8',dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        json.dump({'degrees':checked(step)},f)
    try:os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)

class AngleStep:
    def set_step(self,step,persist=True):
        self.turn_step=checked(step)
        for name,sign in [('left','−'),('right','＋')]:
            self.buttons[name].config(text=f'{sign}{self.turn_step:g}°')
        if persist:
            try:write(self.turn_step)
            except OSError:
                self.msg(tr('旋转步长已生效，偏好写入失败，重启后可能重置。'))
                return
            self.msg(tr('每次旋转 {0}°。点击正负按钮旋转，拖动手柄可自由旋转。', f'{self.turn_step:g}'))

    def ask_step(self):
        value=f'{self.turn_step:g}'
        while True:
            value=simpledialog.askstring(tr('自定义旋转步长'),tr('每次点击旋转多少度？\n范围 0.01°～180°，最多两位小数。'),initialvalue=value,parent=self.root)
            if value is None:return
            try:self.set_step(value)
            except ValueError as e:
                messagebox.showwarning(tr('旋转步长'),str(e),parent=self.root)
                continue
            return

    def step_menu(self):
        b=self.buttons['step']
        # Windows 可能在弹窗返回后才派发命令。复用菜单，让选项在此时仍然有效。
        menu=choice_menu(b)
        for v in (.1,.25,.5,1,2,5,10,15,45,90):
            mark='✓  ' if v==self.turn_step else '     '
            menu.add_command(label=mark+f'{v:g}°',command=lambda x=v:self.set_step(x))
        menu.add_separator()
        menu.add_command(label=tr('自定义角度…'),command=lambda:self.root.after_idle(self.ask_step))
        show_choices(b,menu)
