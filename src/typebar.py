"""Three book defaults, shared by the page editor and the batch window."""
from ui_locale import tr
from collections import Counter
import algorithms
import sys
import tkinter as tk

FONT='Microsoft YaHei UI' if sys.platform=='win32' else 'TkDefaultFont'
MINT='#79e4ce'
INK='#eaf1f6'
PANEL='#19232e'
BASE='#2b3c4d'

def choice_menu(button):
    """Windows 在 tk_popup 返回后才派发选项命令。保留菜单，下一次展开时再刷新。"""
    menu=getattr(button,'choice_popup',None)
    if menu is None:
        menu=tk.Menu(button,tearoff=False,bg=PANEL,fg=INK,activebackground='#325361',
                     activeforeground=MINT,font=(FONT,-14))
        button.choice_popup=menu
    else:
        menu.delete(0,'end')
    return menu

def show_choices(button,menu):
    try:menu.tk_popup(button.winfo_rootx(),button.winfo_rooty()+button.winfo_height())
    finally:menu.grab_release()


class AlgorithmBar(tk.Frame):
    def __init__(self,parent,on_select):
        super().__init__(parent,bg=PANEL)
        self.current=None
        tk.Label(self,text=tr('整本默认'),bg=PANEL,fg=MINT,
                 font=(FONT,-13,'bold')).pack(side='left',padx=(9,10))
        self.surface_buttons={}
        for key,label in algorithms.choices().items():
            button=tk.Button(self,text=label,command=lambda k=key:on_select(k),
                bd=0,padx=14,pady=5,font=(FONT,-13,'bold'),relief='flat',
                highlightthickness=0,activebackground=MINT,activeforeground='#0f2522',
                cursor='hand2',takefocus=1)
            button.pack(side='left',padx=(0,3),pady=3)
            self.surface_buttons[key]=button
        self.hint=tk.Label(self,bg=PANEL,fg='#b7c7d7',font=(FONT,-13),anchor='w')
        self.hint.pack(side='left',padx=(10,4),expand=True,fill='x')
        self.summary = tk.Label(self, bg=PANEL, fg=MINT, font=(FONT,-12,'bold'), anchor='e')
        self.summary_text = ''
        self.bind('<Configure>',self.fit_hint)

    def show_page(self, boxes, surface):
        """Display resolved per-box choices. The buttons still set the book default."""
        counts = Counter(algorithms.effective(r, surface) for r in boxes)
        names = algorithms.choices()
        parts = [f'{names[k]} {counts[k]}' for k in algorithms.KEYS if counts[k]]
        text = (tr('本页') + '    ' + '    ·    '.join(parts)) if parts else ''
        if text != self.summary_text:
            self.summary_text = text
            self.summary.config(text=text)
            self.fit_hint()

    def fit_hint(self,event=None):
        if self.current is None:return
        width = self.winfo_width()
        show = self.summary_text and width >= self.summary.winfo_reqwidth() + 420
        if show and not self.summary.winfo_manager():
            self.summary.pack(side='right',before=self.hint,padx=(6,12))
        elif not show and self.summary.winfo_manager():
            self.summary.pack_forget()
        hints={
            algorithms.FLAT:tr('平滑底色与渐变，自动分析色块边缘'),
            algorithms.GRID:tr('匹配网点周期与相位，自动分析色块边缘'),
            algorithms.COLOR:tr('自动适配单色印刷与全彩页面'),
        }
        room = width - (self.summary.winfo_reqwidth()+18 if show else 0)
        self.hint.config(text=hints[self.current[0]] if room>=810 else '')

    def sync(self,algorithm,busy=False,locked=False):
        state=(algorithm,bool(busy or locked))
        if self.current==state:return
        self.current=state
        for key,button in self.surface_buttons.items():
            selected=key==algorithm
            button.config(state='disabled' if state[1] else 'normal',
                bg=MINT if selected else BASE,fg='#0f2522' if selected else INK,
                disabledforeground='#0f2522' if selected else '#8596aa')
        self.fit_hint()
