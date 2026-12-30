"""书籍选择、标注来源及本地标注版本管理。"""
from ui_locale import tr
import app_info as product
import surfaces
import algorithms
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
import threading, sys
import bookmode, bookstore
from modes import METHODS
from export_format import OPTIONS

BG='#10161d'
PANEL='#19232e'
BASE='#293744'
INK='#edf4f7'
MUTED='#a8bbcb'
MINT='#79e4ce'
GOLD='#ffbf72'
FONT='Microsoft YaHei UI' if sys.platform=='win32' else 'TkDefaultFont'

def shorten(s,n):
    s=str(s)
    return s if len(s)<=n else s[:n//2]+'…'+s[-n//2:]

class SourceDialog(tk.Toplevel):
    def __init__(self,window,local,batches):
        super().__init__(window.top)
        self.withdraw()
        self.title(tr('标注管理  ·  ')+product.TITLE)
        self.transient(window.top)
        self.configure(bg=BG)
        self.resizable(True,True)
        self.minsize(640,380)
        self.answer=None
        self.entries=[('local',r) for r in local]+[('old',r) for r in batches]
        def text(s,fg=INK,size=13,bold=False):
            return tk.Label(self,text=s,fg=fg,anchor='w',bg=BG,font=(FONT,-size,'bold' if bold else 'normal'))
        text(tr('选择标注来源'),INK,21,True).pack(fill='x',padx=20,pady=(16,2))
        text(shorten(window.source.name,62),MINT,14).pack(fill='x',padx=20,pady=(0,11))
        bottom=tk.Frame(self,bg=BG)
        bottom.pack(side='bottom',fill='x',padx=18,pady=(10,16))
        def button(label,action,active=False,side='left'):
            b=tk.Button(bottom,text=label,command=action,bg=MINT if active else BASE,fg=BG if active else INK,
                    font=(FONT,-14,'bold' if active else 'normal'),activebackground='#abeadd',activeforeground=BG,
                    relief='flat',borderwidth=0,cursor='hand2',padx=12,pady=8)
            b.pack(side=side,padx=(0,6))
            return b
        self.use=button(tr('沿用已有标注'),self.accept,True)
        self.restart=button(tr('重新自动检测'),lambda:self.finish(('auto',None)))
        self.blank=button(tr('从空白开始'),lambda:self.finish(('blank',None)))
        button(tr('取消'),lambda:self.finish(None),side='right')
        text(tr('重新自动检测会新建草稿并扫描整本。原标注保留，不导出图片。'),MUTED).pack(side='bottom',fill='x',padx=20)
        self.details=text('',INK)
        self.details.configure(wraplength=660,justify='left',height=2)
        self.details.pack(side='bottom',fill='x',padx=20,pady=(7,4))
        outer=tk.Frame(self,bg=PANEL)
        outer.pack(fill='both',expand=True,padx=20)
        self.tree=t=ttk.Treeview(outer,columns=('type','title','pages','boxes','date'),show='headings',
                                style='Clean.Treeview',height=6,selectmode='browse')
        for k,n,w in zip(t['columns'],(tr('来源'),tr('标注版本'),tr('页数'),tr('框数'),tr('保存时间')),(85,198,66,66,160)):
            t.heading(k,text=n,anchor='w' if k=='title' else 'center')
            t.column(k,width=w,minwidth=w,stretch=k=='title',anchor='w' if k=='title' else 'center')
        bar=ttk.Scrollbar(outer,command=t.yview)
        t.configure(yscrollcommand=bar.set)
        bar.pack(side='right',fill='y')
        t.pack(side='left',fill='both',expand=True)
        t.tag_configure('local',foreground=MINT)
        for i,(kind,r) in enumerate(self.entries):
            name=tr('本地草稿') if kind=='local' else tr('导出记录')
            t.insert('','end',iid=str(i),tags=(kind,),values=(name,shorten(r['title'],28),r['pages'],r['boxes'],bookstore.date(r['changed'])))
        t.bind('<<TreeviewSelect>>',lambda _:self.describe())
        t.bind('<Double-Button-1>',lambda e:self.accept() if t.identify_row(e.y) else None)
        self.bind('<Return>',lambda _:self.accept())
        self.bind('<Escape>',lambda _:self.finish(None))
        self.protocol('WM_DELETE_WINDOW',lambda:self.finish(None))
        if self.entries:
            t.selection_set('0')
            t.focus('0')
            self.describe()
        else:
            self.use.config(state='disabled')
            self.details.config(text=tr('未找到已保存的标注。也可返回列表，点“导入标注”选择其他目录中的文件。'))
        parent=window.top
        width=min(780,self.winfo_screenwidth()-42)
        height=min(474,self.winfo_screenheight()-90)
        x=max(0,min(self.winfo_screenwidth()-width,parent.winfo_rootx()+(parent.winfo_width()-width)//2))
        y=max(0,min(self.winfo_screenheight()-height-50,parent.winfo_rooty()+(parent.winfo_height()-height)//2))
        self.geometry(f'{width}x{height}+{x}+{y}')
        self.deiconify()
        self.grab_set()
        self.tree.focus_set()

    def describe(self):
        if not self.tree.selection():return
        k,r=self.entries[int(self.tree.selection()[0])]
        if k=='local':
            try:label=algorithms.choices()[algorithms.from_document(r['settings'])]
            except ValueError as exc:label=str(exc)
            msg=tr('上次位置  ')+shorten(r['cursor'] or tr('首页'),50)+'    ·    '+label
        else:msg=shorten(r['path'].parent,70)+tr('    ·    {0} 页已校正', f"{r['edited']}")
        self.details.config(text=msg)

    def accept(self):
        if self.tree.selection():self.finish(self.entries[int(self.tree.selection()[0])])

    def finish(self,value):
        self.answer=value
        self.grab_release()
        self.destroy()

class Books:
    def init_books(self):
        self.catalog=self.editor.catalog
        self.sid=None
        self.revisions={}
        self.disk_error=''
        self.pending_open=None
        self.pending_source=None
        self.scan_prefs={}
        self.switching=False
        self.last_page=''
        self.origin_title=''

    def settings(self):
        return dict(self.scan_prefs,recursive=self.recursive.get(),plan=self.algorithm,book_color=self.book_color,block_type=self.block_type,scanner=self.scanner,clean_strength=self.clean_strength,surface=self.surface,
                    fmt=self.export_format(),method=self.selected_method())

    def show_error(self,exc):
        self.disk_error=str(exc)
        self.save_status.config(text=tr('草稿未保存'),fg=GOLD)
        self.notify(tr('本地标注保存失败。')+str(exc)[:80],GOLD)

    def new_session(self,label):
        if not self.source or self.job:return False
        try:
            self.sid=self.catalog.create(self.source,label,self.inputs,self.last_page,self.settings())
            self.revisions={n:1 for n in self.inputs}
            self.disk_error=''
            self.origin_title=label
            self.save_status.config(text=tr('已自动保存'),fg=MINT)
            return True
        except Exception as exc:
            self.sid=None
            self.show_error(exc)
            return False

    def remember_settings(self,event=None):
        if self.job or not self.sid or self.running:return
        try:
            self.catalog.touch(self.sid,self.last_page,self.settings())
            if not self.disk_error:self.save_status.configure(text=tr('已自动保存'),fg=MINT)
        except Exception as exc:self.show_error(exc)

    def recent(self):
        try:rows=self.catalog.list(limit=10)
        except Exception as exc:self.show_error(exc);return
        menu=tk.Menu(self.top,tearoff=False,bg=PANEL,fg=INK,activebackground='#325361',activeforeground=MINT,font=(FONT,-13))
        if not rows:menu.add_command(label=tr('尚无记录'),state='disabled')
        for row in rows:
            caption=shorten(Path(row['folder']).name,39)+'   ·   '+shorten(row['cursor'] or tr('首页'),20)
            menu.add_command(label=caption,command=lambda data=row:self.top.after_idle(lambda:self.open_book(data['folder'],data)))
        btn=self.buttons['recent']
        try:menu.tk_popup(btn.winfo_rootx(),btn.winfo_rooty()+btn.winfo_height())
        finally:menu.grab_release();menu.destroy()

    def open_book(self,folder,session=None,resume=False):
        if self.running or not self.allow_discard():return
        folder=Path(folder).resolve()
        if not folder.is_dir():
            self.error(ValueError(tr('找不到原图目录。请确认磁盘已连接，或重新选择原图文件夹。')))
            return
        try:session=session or self.catalog.latest(folder)
        except Exception as exc:
            self.set_source(folder)
            self.show_error(exc)
            return
        self.recursive.set(bool(session['settings'].get('recursive')) if session else self.recursive.get())
        self.set_source(folder)
        if not self.names:return
        if session:
            self.restore_session(session,resume)
            return
        old=self.catalog.discover(folder)
        if old:self.manage([],old)
        elif self.new_session(tr('新建标注')):self.plan()

    def manage(self,local=None,old=None):
        if self.running or self.job or not self.source:return
        try:
            if local is None:local=self.catalog.list(self.source)
            if old is None:old=self.catalog.discover(self.source)
            dialog=SourceDialog(self,local,old)
            self.top.wait_window(dialog)
            self.top.grab_set()
            if dialog.answer:self.use_source(*dialog.answer)
        except Exception as exc:self.error(exc)

    def use_source(self,mode,row):
        if self.running or self.job or not self.allow_discard():return
        if mode=='local':
            self.restore_session(row)
        elif mode=='old':
            if row['recursive'] and not self.recursive.get():
                self.recursive.set(True)
                self.scan(restore=False)
            self.switching=True
            self.import_marks(row['path'])
            if not self.importing:self.switching=False
        elif mode in ('blank','auto'):
            self.detach()
            self.inputs={}
            self.issues={}
            self.last_page=''
            self.scan_prefs={}
            created=self.new_session(tr('重新检测') if mode=='auto' else tr('空白标注'))
            self.preview_id+=1
            self.filt=tr('全部')
            self.query.set('')
            self.refresh(0)
            if created and mode=='auto':self.annotate()
            elif created:self.plan()

    def restore_session(self,session,resume=False):
        if self.running or self.job:return
        pre=session['settings']
        try:algorithms.from_document(pre)
        except ValueError as exc:
            self.error(exc)
            return
        if self.recursive.get()!=bool(pre.get('recursive')):
            self.recursive.set(bool(pre.get('recursive')))
            self.scan(restore=False)
        names=tuple(self.names)
        if not names:return
        self.pending_open=(session,resume)
        self.running=self.importing=True
        self.run_total=len(names)
        self.completed=0
        self.stop_event.clear()
        self.notify(tr('正在核对原图，恢复上次的标注…'),MINT)
        self.controls()
        def worker():
            try:
                docs,issues,versions=self.catalog.restore(self.api,session,names,
                    lambda n,total:self.bus.put(('verify',n,total)),self.stop_event)
                self.bus.put(('restored',docs,issues,versions))
            except InterruptedError:self.bus.put(('cancelled',))
            except Exception as exc:self.bus.put(('exception',str(exc)))
        threading.Thread(target=worker,daemon=True).start()
        self.top.after(40,self.poll)

    def finish_restore(self,msg):
        session,resume=self.pending_open
        self.pending_open=None
        self.detach()
        self.inputs,self.issues,self.revisions=msg[1:]
        self.sid=session['id']
        self.last_page=session['cursor']
        self.origin_title=session['title']
        self.disk_error=''
        self.save_status.config(text=tr('已恢复草稿'),fg=MINT)
        prefs=session['settings']
        self.scan_prefs={k:prefs[k] for k in ('scan_level',) if k in prefs}
        plan=algorithms.from_document(prefs)
        self.book_color=plan==algorithms.COLOR
        if self.editor.initial_color is not None:self.book_color=self.editor.initial_color
        if prefs.get('surface') in surfaces.OPTIONS:self.surface=surfaces.current(prefs['surface'])
        if plan!=algorithms.COLOR:self.surface=plan
        if self.editor.initial_surface is not None:self.surface=self.editor.initial_surface
        if 'clean_strength' in prefs:self.clean_strength=prefs['clean_strength']
        if prefs.get('block_type') in bookmode.TYPES:self.block_type=prefs['block_type']
        self.scanner=bookmode.SCANNER
        self.method=prefs['method'] if prefs.get('method') in METHODS else 'local'
        if prefs.get('fmt') in OPTIONS:self.export_kind.set(OPTIONS[prefs['fmt']])
        self.mode=tr('标注')
        self.filt=tr('全部')
        self.query.set('')
        self.preview_id+=1
        pos=self.names.index(self.last_page) if self.last_page in self.names else 0
        self.refresh(pos)
        self.remember_settings()
        self.plan()
        if resume and not self.issues:self.top.after_idle(self.edit)

    def keep_source(self,path):
        if self.source:
            try:self.catalog.register(self.source,path)
            except Exception:pass

    def remember_page(self,i):
        if self.job:return
        self.last_page=self.names[i]
        if not self.sid:self.new_session(tr('手动标注'))
        else:self.remember_settings()

    def register_page(self,i,doc):
        name=self.names[i]
        self.inputs[name]=doc
        self.issues.pop(name,None)
        self.last_page=name
        self.preview_id+=1
        if self.tree.exists(str(i)) and self.matches(self.item(i)):
            self.tree.item(str(i),**self.row_data(i))
            self.tree.selection_set(str(i))
            self.tree.see(str(i))
            self.controls()
        else:self.refresh(i)
        self.plan()
