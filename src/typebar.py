"""共用的整本色块类型选择条。图标是两种边缘的示意图。"""
from ui_locale import tr
import surfaces
import sys
import tkinter as tk
from bookmode import TYPES, COLORS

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

class TypeBar(tk.Frame):
    def __init__(self,parent,on_type,on_clean,on_surface,on_color=None):
        super().__init__(parent,bg=PANEL)
        self.choices={}
        self.icons={}
        self.current=None
        tk.Label(self,text=tr('整本默认'),bg=PANEL,fg=MINT,font=(FONT,-13,'bold')).pack(side='left',padx=(9,8))
        self.color_buttons={}
        if on_color is not None:
            for key,label in COLORS.items():
                b=tk.Button(self,text=label,command=lambda k=key:on_color(k),bd=0,padx=10,pady=5,
                    font=(FONT,-13,'bold'),relief='flat',highlightthickness=0,fg=INK,bg=BASE,
                    activebackground=MINT,activeforeground='#0f2522',cursor='hand2',takefocus=1)
                b.pack(side='left',padx=(0,3),pady=3)
                self.color_buttons[key]=b
            tk.Frame(self,bg='#465260',width=1,height=20).pack(side='left',padx=6)
        self.kind_label=tk.Label(self,text=tr('色块类型'),bg=PANEL,fg=INK,font=(FONT,-13))
        self.kind_label.pack(side='left',padx=(0,7))
        for key,name in TYPES.items():
            icon=tk.PhotoImage(master=self,width=22,height=16)
            icon.put('#d4dbe0',to=(0,0,22,16))
            icon.put('#676b72' if key=='uniform' else '#17191e',to=(2,2,20,14))
            icon.put('#676b72',to=(4,4,18,12))
            self.icons[key]=icon
            b=tk.Button(self,image=icon,compound='left',text='  '+name,command=lambda k=key:on_type(k),
                font=(FONT,-13,'bold'),bd=0,padx=7,pady=5,relief='flat',highlightthickness=0,
                activeforeground='#0f2522',activebackground='#acebde',cursor='hand2',takefocus=1)
            b.pack(side='left',padx=(0,3),pady=3)
            self.choices[key]=b
        self.on_clean=on_clean
        self.clean_box=tk.Frame(self,bg=PANEL)
        self.clean_label=tk.Label(self.clean_box,bg=PANEL,fg=MINT,font=(FONT,-13,'bold'),width=12,anchor='e')
        self.clean_label.pack(side='left',padx=(0,6))
        self.clean_slider=tk.Scale(self.clean_box,from_=0,to=100,showvalue=False,resolution=1,orient='horizontal',
            bd=0,highlightthickness=0,sliderlength=16,width=14,length=100,sliderrelief='flat',takefocus=1,
            bg='#5aa99c',activebackground=MINT,troughcolor=BASE,command=self.clean_changed)
        self.clean_slider.pack(side='left',padx=(0,7))
        self.clean_slider.bind('<ButtonRelease-1>',lambda event:self.after_idle(self.apply_clean))
        self.clean_slider.bind('<KeyRelease>',lambda event:self.apply_clean())
        tk.Frame(self,bg='#465260',width=1,height=20).pack(side='left',padx=7)
        self.surface_label=tk.Label(self,text=tr('恢复算法'),bg=PANEL,fg=INK,font=(FONT,-13))
        self.surface_label.pack(side='left',padx=(2,9))
        self.surface_buttons={}
        for key,name in surfaces.CHOICES.items():
            b=tk.Button(self,text=name,command=lambda k=key:on_surface(k),bd=0,padx=12,pady=5,
                font=(FONT,-13,'bold'),relief='flat',highlightthickness=0,
                activebackground=MINT,activeforeground='#0f2522',cursor='hand2')
            b.pack(side='left',padx=(0,3),pady=3)
            self.surface_buttons[key]=b
        self.hint=tk.Label(self,bg=PANEL,fg='#b7c7d7',font=(FONT,-13),anchor='w')
        self.hint.pack(side='left',padx=4,expand=True,fill='x')
        self.bind('<Configure>',self.fit_hint)

    def fit_hint(self,event=None):
        if self.current is None:return
        kind=self.current[0]
        surface=self.current[5]
        narrow=self.winfo_width()<1060
        for b in self.choices.values():
            b.config(padx=3 if narrow else 7,font=(FONT,-12 if narrow else -13,'bold'))
        self.clean_label.config(width=10 if narrow else 12,font=(FONT,-12 if narrow else -13,'bold'))
        for b in self.color_buttons.values():b.config(padx=4 if narrow else 10)
        for b in self.surface_buttons.values():b.config(padx=4 if narrow else 12)
        self.kind_label.config(text='' if narrow else tr('色块类型'))
        self.surface_label.config(text='' if narrow else tr('恢复算法'))
        compact=self.winfo_width()<(1200 if self.current[6] else 1020)
        self.clean_slider.config(length=58 if self.winfo_width()<910 else 100)
        hint=tr('边缘与内部深浅一致') if kind=='uniform' else tr('色块边缘更深')
        if surface==surfaces.GRID:hint+=tr(' · 同相位滤波与白区恢复')
        if self.current[7]:hint=tr('彩色框自动适配 · 类型与算法用于黑白框')
        self.hint.config(text='' if compact or surface not in surfaces.CHOICES else hint)

    def clean_changed(self,value):
        self.clean_label.config(text=tr('边缘净化  {0}%', f'{int(value)}'))

    def apply_clean(self):
        if self.current and self.current[6] and str(self.clean_slider['state'])=='normal':
            level=self.clean_slider.get()
            if level!=self.current[3]:self.on_clean(level)

    def sync(self,kind,busy,locked,level,editable=False,surface=surfaces.DEFAULT,has_edge=False,color=False):
        show_clean=(kind=='edge' and not color) or has_edge
        state=(kind,bool(busy),bool(locked),level,editable,surface,show_clean,color)
        if self.current==state:return
        self.current=state
        action='disabled' if busy or (locked and not editable) else 'normal'
        for key,b in self.color_buttons.items():
            chosen=key==color
            b.config(state=action,bg=MINT if chosen else BASE,fg='#0f2522' if chosen else INK,
                     disabledforeground='#0f2522' if chosen else '#8596aa')
        for key,b in self.choices.items():
            chosen=key==kind
            fg='#0f2522' if chosen else INK
            b.config(state=action,bg=MINT if chosen else BASE,fg=fg,disabledforeground=fg if chosen else '#8596aa')
        for key,b in self.surface_buttons.items():
            chosen=key==surfaces.current(surface)
            label=surfaces.CHOICES[key]
            if chosen and surface not in surfaces.CHOICES:label=tr('旧批次 · ')+surfaces.OPTIONS[surface]
            b.config(state=action,text=label,bg=MINT if chosen else BASE,fg='#0f2522' if chosen else INK,
                     disabledforeground='#0f2522' if chosen else '#8596aa')
        if show_clean:
            if not self.clean_box.winfo_manager():
                self.clean_box.pack(side='right',before=self.hint)
            self.clean_slider.config(state='normal')
            self.clean_slider.set(level)
            self.clean_changed(level)
            self.clean_slider.config(state='disabled' if busy or (locked and not editable) else 'normal')
        else:self.clean_box.pack_forget()
        self.fit_hint()
