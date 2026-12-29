"""EroMangaDecensor · 本机批量处理与复核窗口。"""
from ui_locale import tr
import app_info as product
import surfaces
import os,sys,threading,queue
from collections import Counter
from pathlib import Path
import tkinter as tk
from tkinter import filedialog,messagebox,ttk
from PIL import Image, ImageOps, ImageTk
from modes import preview_label
import bookmode
import annotations
from book_ui import Books
import json
from typebar import TypeBar
from export_format import OPTIONS, result_name
from clean_batch import Batch, STATUS, REVIEW, DONE, files_in, default_dest, explain, MAX_WORKERS, worker_count
BG='#10161d'
PANEL='#19232e'
BASE='#293744'
INK='#edf4f7'
MUTED='#a8bbcb'
MINT='#79e4ce'
GOLD='#ffbf72'
RED='#ff999d'
FONT='Microsoft YaHei UI' if sys.platform=='win32' else 'TkDefaultFont'


def short(name,n=70):
    s=str(name)
    return s if len(s)<=n else s[:n//2-4]+' … '+s[-n//2:]


class BatchWindow(Books):
    def __init__(self,editor,api):
        self.editor=editor
        self.api=api
        self.init_books()
        top=self.top=tk.Toplevel(editor.root)
        top.configure(bg=BG)
        top.title(product.TITLE+tr('   ·   漫画管理'))
        w,h=min(1170,top.winfo_screenwidth()-42),min(790,top.winfo_screenheight()-95)
        top.geometry(f'{w}x{h}')
        top.minsize(860,590)
        top.transient(editor.root)
        top.protocol('WM_DELETE_WINDOW',self.hide)
        self.book_color=editor.book_color
        self.next_color=editor.initial_color
        self.block_type=editor.block_type
        self.clean_strength=editor.clean_strength
        self.surface=surfaces.current(editor.surface)
        self.next_surface=editor.initial_surface
        self.scanner=editor.scanner
        self.next_type=None
        self.annotating=False
        self.importing=False
        self.inputs={}
        self.issues={}
        self.preview_id=0
        self.source=None
        self.dest=None
        self.job=None
        self.names=[]
        self.running=False
        self.current=set()
        self.completed=0
        self.run_total=0
        self.bus=queue.Queue()
        self.stop_event=threading.Event()
        self.recursive=tk.BooleanVar(master=top,value=False)
        self.query=tk.StringVar(master=top)
        self.filt=tr('全部')
        self.mode=tr('标注')
        self.photo=None
        self._paint=None
        self._key=None
        self.buttons={}
        self.filters={}
        self.tabs={}
        head=self.row(top,(9,6))
        self.label(head,tr('漫画管理'),15,INK,True).pack(side='left')
        self.label(head,product.TITLE,9,MINT,True).pack(side='left',padx=12)
        self.button(head,'recent',tr('最近打开 ▾'),self.recent,small=True)
        self.button(head,'close',tr('返回编辑器'),self.hide,'right')
        self.button(head,'folder',tr('结果文件夹'),self.folder,'right')
        self.button(head,'report',tr('更新清单'),self.report,'right')
        self.button(head,'load',tr('继续已有批次'),self.load,'right')
        setup=self.row(top,(0,8),PANEL)
        bar=self.row(setup,(6,3),PANEL,10)
        self.button(bar,'pick',tr('打开漫画…'),self.choose)
        self.check=tk.Checkbutton(bar,text=tr('包含子文件夹'),variable=self.recursive,command=self.scan,
              bg=PANEL,fg=MUTED,selectcolor=BASE,activebackground=PANEL,activeforeground=INK,
              disabledforeground='#8294a2',font=(FONT,9),bd=0,highlightthickness=0)
        self.check.pack(side='left',padx=6)
        self.button(bar,'run',tr('批量修复并导出'),self.start,'right',True)
        self.button(bar,'stop',tr('暂停'),self.stop,'right')
        self.button(bar,'annotate',tr('批量自动标注'),self.annotate,'right',True)
        self.src_text=self.label(bar,tr('未选择原图'),9,MUTED)
        self.src_text.pack(side='left',padx=6,fill='x',expand=True)
        bar=self.row(setup,(1,5),PANEL,10)
        self.button(bar,'manage',tr('标注管理…'),self.manage)
        self.button(bar,'marks',tr('导入标注…'),self.import_marks,small=True)
        self.button(bar,'clear_marks',tr('移除导入'),self.clear_imports,small=True)
        self.auto_hint=self.label(bar,tr('批量自动标注只保存草稿，复核后再导出。'),9,MUTED)
        self.auto_hint.configure(font=(FONT,-13))
        self.auto_hint.pack(side='left',anchor='w',fill='x',expand=True)
        bar=self.row(setup,(0,4),PANEL,10)
        self.button(bar,'output',tr('更改保存位置'),self.output)
        self.label(bar,tr('并行页数'),9,INK).pack(side='left',padx=(11,5))
        choices=[tr('自动'),tr('1 串行')]+[str(n) for n in range(2,MAX_WORKERS+1)]
        self.parallel=ttk.Combobox(bar,values=choices,width=8,state='readonly',
                                   font=(FONT,10),takefocus=1)
        self.parallel.current(0)
        self.parallel.pack(side='left',padx=(0,6),ipady=2)
        self.parallel.bind('<<ComboboxSelected>>',self.speed_hint)
        self.parallel.bind('<MouseWheel>',lambda e:'break')
        self.label(bar,tr('修复图'),9,INK).pack(side='left',padx=(6,4))
        self.export_kind=ttk.Combobox(bar,values=list(OPTIONS.values()),width=10,
                            state='readonly',font=(FONT,-13),takefocus=0)
        self.export_kind.set(OPTIONS[editor.output_format.get()])
        self.export_kind.pack(side='left',ipady=2)
        self.export_kind.bind('<MouseWheel>',lambda e:'break')
        self.export_kind.bind('<<ComboboxSelected>>',self.remember_settings)
        self.method='local'
        self.method_label=self.label(bar,'',9,MINT,True)
        self.method_label.config(font=(FONT,-12,'bold'),bg='#214846',padx=7,pady=3)
        self.method_label.pack(side='left',padx=(7,0))
        self.count=self.label(bar,'',10,MINT,True)
        self.count.pack(side='right',padx=6)
        self.dst_text=self.label(bar,tr('默认在原图文件夹旁新建独立结果目录。'),9,MUTED)
        self.dst_text.pack(side='left',padx=7,fill='x',expand=True)
        self.dst_text.bind('<Configure>',lambda e:self.output_label())
        self.typebar=TypeBar(setup,self.choose_type,self.choose_clean,self.choose_surface,self.choose_color)
        self.typebar.pack(fill='x',padx=5,pady=(0,6))
        style=ttk.Style(top)
        if 'clam' in style.theme_names():style.theme_use('clam')
        style.configure('Clean.Horizontal.TProgressbar',background=MINT,troughcolor=BASE,
                        darkcolor=MINT,lightcolor=MINT,bordercolor=BASE,thickness=5)
        style.configure('Clean.Treeview',rowheight=31,background=PANEL,fieldbackground=PANEL,
                        foreground=INK,font=(FONT,10),borderwidth=0)
        style.configure('Clean.Treeview.Heading',background=BASE,foreground=INK,relief='flat',
                        font=(FONT,9,'bold'),padding=(4,5))
        style.map('Clean.Treeview',background=[('selected','#28515a')],foreground=[('selected','white')])
        style.map('Clean.Treeview.Heading',background=[('active','#365267')])
        self.progress=ttk.Progressbar(top,style='Clean.Horizontal.TProgressbar',mode='determinate')
        self.progress.pack(fill='x',padx=16,pady=(0,6))
        status_line=self.row(top,(0,5),BG,17)
        self.save_status=self.label(status_line,'',9,MINT,True)
        self.save_status.pack(side='right',padx=(8,0))
        self.info=self.label(status_line,tr('打开漫画文件夹，自动查找草稿和旧标注。也可以点“导入标注”自行选择。'),10,MUTED)
        self.info.configure(font=(FONT,-13))
        self.info.pack(side='left',expand=True,fill='x')
        main=tk.Frame(top,bg=BG)
        main.pack(fill='both',expand=True,padx=16,pady=(0,13))
        main.columnconfigure(0,weight=6,uniform='cols')
        main.columnconfigure(1,weight=4,uniform='cols')
        main.rowconfigure(0,weight=1)
        left=tk.Frame(main,bg=BG)
        left.grid(row=0,column=0,sticky='nsew',padx=(0,12))
        right=tk.Frame(main,bg=PANEL)
        right.grid(row=0,column=1,sticky='nsew')
        bar=self.row(left,(0,7),BG,0)
        for f in (tr('全部'),tr('优先复核'),tr('暗部补检'),tr('低评分'),tr('无框'),tr('失败'),tr('已复核')):
            self.filters[f]=self.button(bar,'filter'+f,f,lambda f=f:self.filter(f),small=True)
            self.filters[f].configure(padx=5)
        search=tk.Frame(left,bg=BG)
        search.pack(side='bottom',fill='x',pady=(7,0))
        self.label(search,tr('查找'),9,MUTED).pack(side='left',padx=(0,3))
        entry=tk.Entry(search,bg=BASE,foreground=INK,insertbackground=INK,bd=0,highlightthickness=1,
                   highlightbackground=BASE,highlightcolor=MINT,textvariable=self.query,font=(FONT,10),width=8)
        entry.pack(side='left',fill='x',expand=True,ipady=3,padx=(4,8))
        self.query.trace_add('write',lambda *_:self.populate())
        self.legend=self.label(search,tr('* 表示有待定框。双击页面可查看，待定框未参与修复。'),9,MUTED)
        self.legend.pack(side='right',anchor='w')
        wrap=tk.Frame(left,bg=PANEL)
        wrap.pack(fill='both',expand=True)
        columns=('num','name','count','score','state')
        tree=self.tree=ttk.Treeview(wrap,columns=columns,show='headings',style='Clean.Treeview',
                                    selectmode='browse',takefocus=1)
        for key,name,size0 in zip(columns,(tr('序号'),tr('原图文件'),tr('框数'),tr('最低分'),tr('状态')),(50,195,50,62,88)):
            tree.heading(key,text=name,anchor='w' if key=='name' else 'center')
            tree.column(key,width=size0,minwidth=65 if key=='name' else size0,stretch=key=='name',
                        anchor='w' if key=='name' else 'center')
        scroll=ttk.Scrollbar(wrap,command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y')
        tree.pack(fill='both',expand=True,side='left')
        for tag,fg in [('ok',INK),('pending',MUTED),('low',GOLD),('empty',GOLD),('error',RED),
                       ('edited',MINT),('checked',MINT),('active',MINT)]:
            tree.tag_configure(tag,foreground=fg)
        tree.bind('<<TreeviewSelect>>',lambda e:self.select())
        tree.bind('<Double-Button-1>',lambda e:self.edit() if tree.identify_row(e.y) else None)
        tree.bind('<Return>',lambda e:self.edit())
        bar=self.row(right,(9,6),PANEL,8)
        for tab in (tr('标注'),tr('成图'),tr('原图')):
            self.tabs[tab]=self.button(bar,'tab'+tab,tab,lambda tab=tab:self.display(tab),small=True)
        self.pageno=self.label(bar,'',9,MUTED)
        self.pageno.pack(side='right',padx=3)
        bar=tk.Frame(right,bg=PANEL)
        bar.pack(side='bottom',fill='x',padx=9,pady=(2,11))
        self.button(bar,'edit',tr('单页调整'),self.edit,'right',True)
        self.button(bar,'check',tr('标为已复核'),self.toggle_check)
        self.note=self.label(right,tr('选择一页查看预览'),9,MUTED)
        self.note.configure(height=2,justify='left',wraplength=295)
        self.note.pack(side='bottom',fill='x',padx=12,pady=(4,3))
        self.canvas=tk.Canvas(right,bg='#090e13',bd=0,highlightthickness=0)
        self.canvas.pack(fill='both',expand=True,padx=10)
        self.canvas.bind('<Configure>',lambda e:self.paint_later())
        self.top.bind('<Escape>',lambda e:self.hide() if not self.running else None)
        self.refresh()

    @staticmethod
    def row(master,pady,bg=BG,padx=16):
        row=tk.Frame(master,bg=bg)
        row.pack(fill='x',padx=padx,pady=pady)
        return row

    @staticmethod
    def label(master,text,size=10,fg=INK,bold=False):
        return tk.Label(master,text=text,anchor='w',fg=fg,bg=master['bg'],bd=0,
                        font=(FONT,size,'bold' if bold else 'normal'))

    def button(self,parent,key,title,action,side='left',accent=False,small=False):
        b=tk.Button(parent,text=title,font=(FONT,9 if small else 10),padx=8 if small else 11,pady=5 if small else 6,
                    command=action,fg='#102a27' if accent else INK,bg=MINT if accent else BASE,
                    disabledforeground='#8595a5',activebackground='#aef7e5',activeforeground='#102a27',
                    bd=0,highlightthickness=0,cursor='hand2',relief='flat',takefocus=1)
        b.pack(side=side,padx=2)
        self.buttons[key]=b
        return b

    def show(self):
        if not self.job and not self.source:
            self.book_color=self.editor.book_color if self.next_color is None else self.next_color
            self.block_type=self.next_type or self.editor.block_type
            self.clean_strength=self.editor.clean_strength
            self.surface=surfaces.current(self.next_surface or self.editor.surface)
            self.scanner=self.editor.scanner
        self.top.deiconify()
        self.top.lift()
        self.top.grab_set()
        self.top.focus_set()
        self.refresh()

    def hide(self,*,closing_editor=False):
        if self.running:
            self.notify(tr('请先取消导入。') if self.importing else tr('请先暂停标注。') if self.annotating else tr('请先暂停导出。'))
            return
        self.top.grab_release()
        self.top.withdraw()
        # 列表遮住的原编辑页若刚完成自动标注，返回时读取新版本。
        ed=self.editor
        if (not closing_editor and not self.job and self.sid and ed.sid==self.sid
                and ed.path and not ed.dirty and ed.draft_name in self.inputs
                and self.revisions.get(ed.draft_name,0)>ed.sheet_version):
            if ed.batch_page and getattr(ed.batch_page[0],'draft',False):
                i=self.names.index(ed.draft_name)
                draft=annotations.Draft(self)
                if i not in draft.indices:draft.indices=tuple(range(len(self.names)))
                ed.load(draft.original(i),draft,i)
            elif not ed.batch_page:ed.load(ed.path)

    def notify(self,text,fg=MUTED):
        self.info.configure(text=text,fg=fg)

    def error(self,e):
        messagebox.showerror(tr('漫画管理'),explain(e),parent=self.top)

    def folder(self):
        if self.job:
            try:
                if sys.platform=='win32':os.startfile(str(self.job.root))
                else:messagebox.showinfo(tr('结果目录'),str(self.job.root),parent=self.top)
            except OSError as e:self.error(e)

    def report(self):
        if self.running or not self.job:return
        try:
            with self.job.lock():warning=self.job.report()
        except Exception as e:self.error(e);return
        self.notify(warning or tr('清单已更新，可在结果文件夹中查看。'),GOLD if warning else MINT)

    def choose_type(self,kind):
        if self.running or self.job:return
        self.block_type=bookmode.check(kind)[0]
        ed=self.editor
        if self.sid and self.sid==ed.sid and ed.block_type!=kind and ed.path:
            ed.choose_type(kind,from_book=True)
        self.remember_settings()
        self.next_type=None if self.source else kind
        self.controls()
        self.notify(tr('本批次所有页面使用')+bookmode.TYPES[kind]+tr('，开始导出后固定。'))

    def choose_color(self,value):
        if self.job or self.running:return
        self.book_color=bookmode.check_color(value)
        self.next_color=None if self.source else value
        ed=self.editor
        if self.sid and self.sid==ed.sid and ed.book_color!=value and ed.path:
            ed.choose_color(value,from_book=True)
        self.remember_settings()
        self.preview_id+=1
        self.controls()
        self.notify(tr('整本默认使用')+bookmode.COLORS[value]+tr('。已指定颜色的选框保持不变。'))

    def choose_surface(self,value):
        if self.job or self.running:return
        value=surfaces.current(value)
        self.surface=value
        self.next_surface=None if self.source else value
        ed=self.editor
        if self.sid and self.sid==ed.sid and ed.surface!=value and ed.path:
            ed.choose_surface(value,from_book=True)
        self.remember_settings()
        self.controls()
        self.notify(tr('整本使用')+surfaces.OPTIONS[value]+tr('。单独设置的选框保留各自的方式。'))

    def choose_clean(self,value):
        if self.job or self.running:return
        self.clean_strength=value
        self.remember_settings()
        self.controls()
        self.notify(tr('整本边缘净化 {0}% 。开始导出后锁定。', f'{value}'))

    def export_format(self):
        return tuple(OPTIONS)[self.export_kind.current()]

    def selected_method(self):
        return self.job.method if self.job else self.method

    def allow_discard(self):
        if self.job or not self.disk_error:return True
        if self.new_session(tr('恢复的标注')):return True
        return messagebox.askyesno(tr('草稿无法保存'),tr('本机标注库写入失败。仍要放弃未保存的修改吗？'),parent=self.top)

    def detach(self):
        e=self.editor
        if e.batch_page and getattr(e.batch_page[0],'draft',False):
            e.batch_page=None
            e.page_items=e.folder_pages(e.path)
            e.page_pos=e.page_items.index(e.path)
            e.saved_visits={}
            e.forget_context()
            e.rebuild()
            e.msg(tr('当前页已返回单页编辑。点“漫画管理”查看列表。'))

    def plan(self):
        if self.job or not self.names:return
        n=len(self.names)
        count=len(self.inputs)
        manual=sum(d['input_kind']=='manual' for d in self.inputs.values())
        boxes=sum(d['count'] for d in self.inputs.values())
        note=tr('标注 {0} / {1} 页  ·  手调 {2} 页  ·  {3} 个框。', f'{count}', f'{n}', f'{manual}', f'{boxes}') if count else tr('已载入 {0} 页。双击标注或选择已有标注。', f'{n}')
        if self.issues:note+=tr(' {0} 页未通过校验。', f'{len(self.issues)}')
        if n>count:
            note+=tr(' 可批量标注剩余 {0} 页，不导出图片。', f'{n - count}')
        else:note+=tr(' 双击页面复核，确认后再批量修复并导出。')
        self.notify(note,GOLD if self.issues else MINT if count else MUTED)

    def annotate(self):
        """标注阶段只写本机草稿。已保存的零框页和手动页都算完成。"""
        if self.running or self.job or not self.names or self.editor.busy:return
        if not self.sid and not self.new_session(tr('批量自动标注')):return
        # 旧标注与原图不匹配时保留原记录，避免用新检测静默替换旧稿。
        todo=[(i,n) for i,n in enumerate(self.names) if n not in self.inputs and not self.revisions.get(n)]
        if not todo:
            self.notify(tr('没有可补标的页面。整本重扫请点“标注管理 → 重新自动检测”。'))
            return
        source,sid,settings=self.source,self.sid,self.settings()
        try:self.catalog.touch(sid,self.last_page,settings)
        except Exception as exc:
            self.show_error(exc)
            return
        self.disk_error=''
        self.completed=self.scan_failed=0
        self.run_total=len(todo)
        self.current.clear()
        self.stop_event.clear()
        self.running=self.annotating=True
        self.mode=tr('标注')
        self.filt=tr('全部')
        self.query.set('')
        self.refresh(todo[0][0])
        workers=max(0,self.parallel.current())
        self.notify(tr('正在准备自动标注 {0} 页。只保存本地草稿，不导出图片。', f'{len(todo)}'),MINT)
        def worker():
            try:
                import draft_scan
                draft_scan.run(self.catalog,sid,source,todo,settings,workers,self.stop_event,self.bus.put)
                self.bus.put(('end',''))
            except Exception as exc:self.bus.put(('exception',explain(exc)))
        threading.Thread(target=worker,daemon=True).start()
        self.top.after(50,self.poll)

    def scan_update(self,msg):
        event=msg[0]
        if event=='level':
            self.scan_prefs={'scan_level':msg[1]}
            return
        i=msg[1]
        name=self.names[i]
        if event=='start':
            self.current.add(i)
        else:
            self.current.discard(i)
            self.completed+=1
            if event=='saved':
                self.inputs[name]=msg[2]
                self.revisions[name]=msg[3]
                self.issues.pop(name,None)
                self.preview_id+=1
                self.save_status.config(text=tr('标注已保存'),fg=MINT)
            else:
                self.issues[name]=tr('标注失败。')+msg[2]
                self.scan_failed+=1
        if self.filt==tr('全部') and not self.query.get():
            if self.tree.exists(str(i)):self.tree.item(str(i),**self.row_data(i))
        else:self.populate()
        if not self.stop_event.is_set():
            self.notify(tr('自动标注 {0} / {1} 页，失败 {2} 页。  ', f'{self.completed}', f'{self.run_total}', f'{self.scan_failed}')+short(name,35),MINT)
        self.controls()

    def finish_annotation(self,msg):
        self.running=self.annotating=False
        self.current.clear()
        self.refresh()
        self.remember_settings()
        if msg[0]=='exception':
            self.notify(tr('标注已停止，已保存的页面保留。')+msg[1],GOLD)
            return
        if self.disk_error:return
        failed=self.scan_failed
        saved=self.completed-failed
        remaining=len(self.names)-len(self.inputs)
        if self.stop_event.is_set() and remaining:
            self.notify(tr('标注已暂停。本次已保存 {0} 页，剩余 {1} 页。点“批量自动标注”继续。', f'{saved}', f'{remaining}'),GOLD)
        elif failed:
            self.notify(tr('已保存 {0} 页，失败 {1} 页。可筛选“失败”查看原因，再点“批量自动标注”重试。', f'{saved}', f'{failed}'),GOLD)
        elif remaining:
            self.notify(tr('已保存 {0} 页，另有 {1} 页原图与旧标注不符，请单独检查。', f'{saved}', f'{remaining}'),GOLD)
        else:
            total=sum(d['count'] for d in self.inputs.values())
            self.notify(tr('已标注 {0} 页，共 {1} 个框。双击页面复核，确认后点“批量修复并导出”。', f'{len(self.inputs)}', f'{total}'),MINT)

    def clear_imports(self):
        if self.job or self.running:return
        self.detach()
        self.inputs={n:d for n,d in self.inputs.items() if d['input_kind']!='import'}
        self.new_session(tr('移除导入标注'))
        self.issues={}
        self.preview_id+=1
        self.refresh()
        self.plan()

    def import_marks(self,path=None):
        if self.job or self.running:return
        if not path:
            path=filedialog.askopenfilename(parent=self.top,title=tr('导入整本 batch.json 或选中页的 detections.json'),
                    filetypes=[(tr('标注文件'),'*.json')])
        if not path:return
        src=Path(path)
        try:
            raw=src.read_bytes()
            doc=json.loads(raw.decode('utf-8-sig'))
            if not isinstance(doc,dict):raise ValueError(tr('标注文件格式无效。'))
            if doc.get('format')!='clean-batch-v1':
                i=self.selected()
                if i is None:raise ValueError(tr('请先选中要接收标注的一页。'))
                name=self.names[i]
                if not doc.get('source_sha256') and not messagebox.askyesno(tr('核对原图'),
                        tr('这份旧单页标注没有原图摘要，只能核对尺寸。确定应用到 ')+name+tr(' 吗？'),parent=self.top):return
                data=annotations.read_doc(self.api,self.source/name,raw)
                if name in self.inputs and self.inputs[name]['input_kind']=='manual':
                    if not messagebox.askyesno(tr('替换选框'),tr('要替换这一页已手调的标注吗？'),parent=self.top):return
                self.detach()
                self.inputs[name]=data
                self.last_page=name
                self.new_session(tr('导入单页标注'))
                self.issues.pop(name,None)
                self.preview_id+=1
                self.refresh(i)
                self.plan()
                return
            if not self.source:
                folder=Path(doc.get('source') or '')
                if not folder.is_absolute() or not folder.is_dir():
                    raise ValueError(tr('请先选择本机原图文件夹，再导入此批次。'))
                self.recursive.set(bool(doc.get('recursive')))
                self.set_source(folder)
            if not self.names:raise ValueError(tr('请先选择含有原图的文件夹。'))
        except Exception as e:
            self.error(e)
            return
        names=tuple(self.names)
        folder=self.source
        self.pending_source=src
        # 整本标注导入保留当前选择。通过“标注管理”切换版本时也恢复该版本的整本偏好。
        self.pending_color=doc.get('book_color',False) if self.switching and self.editor.initial_color is None else None
        self.pending_surface=doc.get('surface') if self.switching and self.editor.initial_surface is None else None
        self.running=self.importing=True
        self.run_total=len(names)
        self.completed=0
        self.stop_event.clear()
        self.notify(tr('正在核对原图和选框文件，旧结果保持不变。'),MINT)
        self.controls()
        def worker():
            try:
                entries,problems=annotations.load_book(self.api,folder,names,src,
                    lambda n,total:self.bus.put(('verify',n,total)),self.stop_event)
                self.bus.put(('imported',entries,problems))
            except InterruptedError:self.bus.put(('cancelled',))
            except Exception as e:self.bus.put(('exception',explain(e)))
        threading.Thread(target=worker,daemon=True).start()
        self.top.after(40,self.poll)

    def finish_import(self,msg):
        self.running=self.importing=False
        switching=self.switching
        self.switching=False
        if msg[0]=='restored' and not self.stop_event.is_set():
            self.finish_restore(msg)
            return
        self.pending_open=None
        if msg[0]=='imported' and not self.stop_event.is_set():
            self.detach()
            manual={} if switching else {n:d for n,d in self.inputs.items() if d['input_kind']=='manual'}
            self.inputs={**msg[1],**manual}
            self.issues={n:why for n,why in msg[2].items() if n not in manual}
            if switching:self.scan_prefs={}
            if type(self.pending_color) is bool:self.book_color=self.pending_color
            if isinstance(self.pending_surface,str) and self.pending_surface in surfaces.OPTIONS:self.surface=surfaces.current(self.pending_surface)
            self.new_session(tr('导入 · ')+short(self.pending_source.parent.name,30))
            self.keep_source(self.pending_source)
            self.preview_id+=1
            self.mode=tr('标注')
            self.filt=tr('全部')
            self.refresh()
            self.plan()
        else:
            self.refresh()
            self.plan()
            if msg[0]=='exception':self.error(RuntimeError(msg[1]))
            else:self.notify(tr('已取消导入，保留原来的选框。'))

    def ready_page(self,i):
        name=self.names[i]
        doc=self.inputs.get(name)
        if doc is None:
            issue=self.issues.get(name,'')
            failed=issue.startswith(tr('标注失败。'))
            return dict(name=name,status='error' if failed else 'pending',count=None,
                        label=tr('标注失败') if failed else tr('未匹配') if issue else tr('未标注'),
                        note=issue or tr('可自动标注或双击手动选框。未标注页导出时保留原图。'))
        manual=doc['input_kind']=='manual'
        detected=doc['input_kind']=='detected'
        count=doc['count']
        held=len(doc.get('withheld',()))
        scores=[r['score'] for r in doc['detections'] if r.get('score') is not None]
        low=bool(scores and min(scores)<.80)
        adaptive=[j for j,r in enumerate(doc['detections'],1) if r.get('source')=='adaptive']
        state=tr('已手调') if manual else tr('已导入') if not detected else tr('未检出') if not count else tr('低评分') if low else tr('已自动标注')
        note=tr('{0} · {1} 个框。', f'{state}', f'{count}')
        if held:note+=tr('另有 {0} 个待定框，双击复核。', f'{held}')
        elif low:note+=tr('建议检查低评分的框。')
        elif not count:note+=tr('导出时保留原图，可双击补框。')
        else:note+=tr('双击可调整。')
        return dict(name=name,status='pending',count=count,label=state,note=note,
                    withheld_count=held,adaptive_ids=adaptive,min_score=round(100*min(scores),1) if scores else None,
                    review=not manual and (not count or low or bool(held) or bool(adaptive)),low=low,manual=manual)


    def choose(self):
        if self.running:return
        name=filedialog.askdirectory(title=tr('选择包含原始图片的文件夹'),parent=self.top)
        if not name:return
        self.open_book(name)

    def set_source(self,name):
        self.detach()
        self.scan_prefs={}
        self.sid=None
        self.disk_error=''
        self.revisions={}
        self.last_page=''
        self.origin_title=''
        self.save_status.config(text='')
        self.inputs={}
        self.issues={}
        self.preview_id+=1
        self.source=Path(name).resolve()
        self.mode=tr('标注')
        default=self.editor.block_type if not self.editor.path or self.editor.path.parent==self.source else bookmode.DEFAULT_TYPE
        follow=not self.editor.path or self.editor.path.parent==self.source
        self.book_color=self.next_color if self.next_color is not None else (self.editor.book_color if follow else False)
        self.next_color=None
        self.surface=surfaces.current(self.next_surface or (self.editor.surface if follow else surfaces.DEFAULT))
        self.next_surface=None
        self.block_type=self.next_type or bookmode.read(self.source,default)
        self.next_type=None
        self.dest=default_dest(self.source)
        self.export_kind.set(OPTIONS[self.editor.output_format.get()])
        self.method='local'
        self.job=None
        self.names=[]
        self.query.set('')
        self.filt=tr('全部')
        self.scan()

    def scan(self,restore=True):
        if not self.source or self.job:return
        prior=self.names
        try:names=files_in(self.source,self.recursive.get())
        except (OSError,ValueError) as e:
            self.recursive.set(not self.recursive.get())
            self.error(e)
            return
        removed=set(self.inputs).difference(names)
        if any(self.inputs[name]['input_kind']=='manual' for name in removed) and not self.allow_discard():
            self.recursive.set(not self.recursive.get())
            return
        self.names=names
        if restore and self.sid and self.names!=prior and names:
            self.remember_settings()
            session=next((x for x in self.catalog.list(self.source) if x['id']==self.sid),None)
            if session:
                self.restore_session(session)
                return
        if self.names!=prior:
            self.detach()
            self.inputs={n:self.inputs[n] for n in self.names if n in self.inputs}
            self.issues={n:v for n,v in self.issues.items() if n in self.names}
            self.preview_id+=1
        self.notify(tr('共找到 {0} 页，按文件名中的数字排序。', f'{len(self.names)}') if self.names
            else tr('没有找到支持的图片，可尝试勾选“包含子文件夹”。'))
        self.refresh()
        self.plan()

    def output(self):
        name=filedialog.askdirectory(title=tr('选择保存位置，程序会在此新建结果文件夹'),parent=self.top)
        if not name:return
        self.dest=default_dest(Path(name)/self.source.name)
        self.controls()

    def load(self):
        name=filedialog.askopenfilename(title=tr('选择已有结果目录里的 batch.json'),
            filetypes=[(tr('批次清单'),'batch.json'),('JSON','*.json')],parent=self.top)
        if name:self.open_job(name)

    def open_job(self,name):
        try:job=Batch.load(name)
        except Exception as e:self.error(e);return
        if not self.allow_discard():return
        self.detach()
        self.inputs={}
        self.issues={}
        self.job=job
        self.sid=None
        self.disk_error=''
        self.scan_prefs={}
        self.source=job.source
        self.keep_source(job.root/'batch.json')
        self.dest=job.root
        self.names=[p['name'] for p in job.pages]
        self.recursive.set(job.doc['recursive'])
        self.filt=tr('全部')
        self.query.set('')
        self.refresh()
        self.summary()

    def item(self,i):
        return self.job.pages[i] if self.job else self.ready_page(i)

    def selected(self):
        ids=self.tree.selection()
        if not ids:return None
        i=int(ids[0])
        return i if i<len(self.names) else None

    def summary(self):
        cnt=Counter('missing' if p.get('missing') else p['status'] for p in self.job.pages)
        warnings=cnt['empty']+cnt['low']
        prefix=tr('已暂停') if cnt['pending'] else tr('处理结束')
        if self.job.pipeline_note:prefix=self.job.pipeline_note+'  '+prefix
        extra=tr('    文件缺失 {0} 页', f"{cnt['missing']}") if cnt['missing'] else ''
        self.notify(tr('{0}    成功 {1} 页    建议复核 {2} 页    失败 {3} 页    待处理 {4} 页{5}    ·    双击页面可调整', f'{prefix}', f'{sum((cnt[s] for s in DONE))}', f'{warnings}', f"{cnt['error']}", f"{cnt['pending']}", f'{extra}'),
                   GOLD if self.job.pipeline_note or warnings or cnt['error'] or extra else MINT)

    def output_label(self):
        text=tr('保存到  ')+str(self.dest) if self.dest else tr('默认在原图文件夹旁新建独立结果目录。')
        label=self.dst_text
        width=max(0,label.winfo_width()-8)
        if width<12:return
        def fits(t):return int(label.tk.call('font','measure',label['font'],t))<=width
        if not fits(text):
            if self.dest:
                n=min(len(text),width//4)
                while n>8 and not fits(short(text,n)):n-=2
                text=short(text,n) if n>8 else ''
            else:text=''
        if label['text']!=text:label.config(text=text)

    def speed_hint(self,event=None):
        if self.running:return
        n=self.parallel.current()
        if n==0:
            self.notify(tr('自动模式按可用内存和 CPU 选择，目前建议最多同时处理 {0} 页。', f'{worker_count()}'))
        elif n==1:
            self.notify(tr('串行模式一次处理 1 页，适合内存紧张或图片很大的情况。'))
        else:
            self.notify(tr('最多同时处理 {0} 页。内存不足时可暂停并调低并行页数。', f'{n}'),
                        GOLD if n>worker_count() else MUTED)

    def controls(self):
        running=self.running
        counts=Counter('missing' if p.get('missing') else p['status'] for p in self.job.pages) if self.job else Counter(pending=len(self.names))
        n=len(self.names)
        remaining=counts['pending']+counts['error']
        complete=n-remaining-counts['missing']
        self.count.configure(text=tr('成功 {0} / {1} 页', f'{complete}', f'{n}') if self.job else tr('标注 {0} / {1} 页', f'{len(self.inputs)}', f'{n}'))
        progress=n-self.run_total+self.completed if running else n-counts['pending']
        self.progress.configure(maximum=max(1,n),value=progress if self.job or running else len(self.inputs))
        ready=not running and not self.job
        self.buttons['manage'].configure(state='normal' if ready and self.source and self.names else 'disabled')
        self.buttons['recent'].configure(state='disabled' if running else 'normal')
        if self.job:self.save_status.configure(text=tr('已建批次'),fg=MINT)
        elif self.disk_error:self.save_status.configure(text=tr('草稿未保存'),fg=GOLD)
        self.buttons['check'].configure(text=tr('下一未标注') if not self.job else tr('标为已复核'))
        can_scan=ready and len(self.inputs)<n and any(name not in self.inputs and not self.revisions.get(name) for name in self.names)
        self.buttons['annotate'].config(text=tr('标注中…') if self.annotating else tr('批量自动标注'),
            state='normal' if can_scan else 'disabled',bg=MINT if can_scan else BASE)
        self.tabs[tr('成图')].configure(state='normal' if self.job else 'disabled')
        self.buttons['marks'].configure(state='normal' if ready else 'disabled')
        self.buttons['clear_marks'].configure(state='normal' if ready and any(x['input_kind']=='import' for x in self.inputs.values()) else 'disabled')
        if self.job:
            self.auto_hint.configure(text=tr('当前为已创建的批次。重新打开漫画可编辑草稿。'))
        elif self.annotating:
            self.auto_hint.configure(text=tr('正在自动标注 · 每页单独保存，暂停后可继续。'))
        elif n and len(self.inputs)==n:
            self.auto_hint.configure(text=tr('已标注全部页面。双击列表复核，导出时不会重扫。'))
        elif self.inputs:
            self.auto_hint.configure(text=tr('自动标注只补未标注页。直接导出将保留 {0} 页原图。', f'{n - len(self.inputs)}'))
        else:
            self.auto_hint.configure(text=tr('先批量自动标注，双击页面复核，再统一导出。'))
        if self.job:self.export_kind.set(OPTIONS[self.job.fmt])
        if self.job:
            self.book_color=self.job.book_color
            self.block_type=self.job.block_type
            self.clean_strength=self.job.clean_strength
            self.surface=self.job.surface
            self.scanner=self.job.scanner
        self.typebar.sync(self.block_type,running,bool(self.job),self.clean_strength,surface=self.surface,color=self.book_color)
        self.method_label.config(text=tr('彩色 · 自适应') if self.book_color else preview_label(self.block_type,self.selected_method()))
        self.export_kind.configure(state='disabled' if self.job or running else 'readonly')
        self.parallel.configure(state='disabled' if running else 'readonly')
        if self.source:self.src_text.config(text=short(self.source,43))
        self.output_label()
        self.check.config(state='normal' if not running and not self.job else 'disabled')
        key=tr('批量修复并导出') if not self.job else (tr('继续导出') if counts['pending'] else tr('重试失败') if counts['error'] else tr('已完成'))
        self.buttons['stop'].config(text=tr('取消导入') if self.importing else tr('暂停标注') if self.annotating else tr('暂停导出') if self.job else tr('暂停'))
        self.buttons['run'].config(text=tr('导出中…') if running and self.job else key)
        for name in ('close','pick','load','output','run','folder','stop','report'):
            ok=not running
            if name=='output':ok=ok and self.source is not None and not self.job
            elif name=='run':ok=ok and remaining>0 and bool(self.job or self.inputs)
            elif name=='folder':ok=bool(self.job)
            elif name=='report':ok=ok and bool(self.job)
            elif name=='stop':ok=running and not self.stop_event.is_set()
            self.buttons[name].config(state='normal' if ok else 'disabled',
                bg=MINT if ok and name=='run' else BASE)
        for b in (self.filters,self.tabs):
            for t,btn in b.items():
                chosen=t==(self.filt if b is self.filters else self.mode)
                btn.configure(bg='#28515a' if chosen else BASE,fg=MINT if chosen else INK)
        self.select()

    def filter(self,name):
        self.filt=name
        self.refresh()

    def display(self,mode):
        self.mode=mode
        self.controls()

    def matches(self,p):
        if self.query.get().strip().casefold() not in p['name'].casefold():return False
        s=p['status']
        if not self.job:
            if self.filt==tr('优先复核'):return bool(p.get('review') or p['name'] in self.issues)
            if self.filt==tr('暗部补检'):return bool(p.get('adaptive_ids'))
            if self.filt==tr('低评分'):return bool(p.get('low'))
            if self.filt==tr('无框'):return p['count']==0
            if self.filt==tr('已复核'):return bool(p.get('manual'))
        return (self.filt==tr('全部') or self.filt==tr('优先复核') and (s in REVIEW or s=='error' or p.get('missing'))
                or self.filt==tr('暗部补检') and s in DONE and bool(p.get('adaptive_ids'))
                or self.filt==tr('低评分') and s=='low'
                or self.filt==tr('无框') and (s=='empty' or not self.job and not p.get('count')) or self.filt==tr('失败') and s=='error'
                or self.filt==tr('已复核') and s in ('checked','edited'))

    def row_data(self,i):
        p=self.item(i)
        status=p['status']
        label=p.get('label',STATUS[status])
        if label in (tr('已导入'),tr('已手调'),tr('已自动标注')):status='active'
        elif label in (tr('未匹配'),tr('未检出'),tr('低评分')):status='low'
        if p.get('withheld_count') and (not self.job or status in ('empty','low','ok')):label+=' *'
        if p.get('missing'):status,label='error',tr('文件缺失')
        if i in self.current:status,label='active',tr('标注中') if self.annotating else tr('导出中')
        score=p.get('min_score')
        vals=(i+1,p['name'],'—' if p['count'] is None else p['count'],
              '—' if score is None else f'{score:.1f}',label)
        return dict(values=vals,tags=(status,))

    def populate(self,prefer=None):
        if prefer is None:prefer=self.selected()
        self.tree.delete(*self.tree.get_children())
        for i in range(len(self.names)):
            if self.matches(self.item(i)):
                self.tree.insert('','end',iid=str(i),**self.row_data(i))
        rows=self.tree.get_children()
        if rows:
            active=rows[0] if prefer is None else next((r for r in rows if int(r)>=prefer),rows[0])
            self.tree.selection_set(active)
            self.tree.focus(active)
            self.tree.see(active)
        guide=tr('* 有待定框，双击查看') if self.job or self.inputs else tr('双击页面可手动标注')
        self.legend.config(text=tr('显示 {0} / {1} 页   ·   ', f'{len(rows)}', f'{len(self.names)}')+guide)
        self.select()

    def refresh(self,prefer=None):
        self.populate(prefer)
        self.controls()

    def select(self):
        i=self.selected()
        page=self.item(i) if i is not None else None
        ok=bool(page and page['status'] in DONE and not self.running and not page.get('missing'))
        editable=ok or bool(page and not self.job and not self.running)
        self.buttons['edit'].config(text=tr('单页调整') if self.job else tr('手动标注'),state='normal' if editable else 'disabled',bg=MINT if editable else BASE)
        if self.job:
            self.buttons['check'].config(state='normal' if ok else 'disabled',
                text=tr('取消复核') if page and page['status'] in ('checked','edited') else tr('标为已复核'))
        else:
            self.buttons['check'].config(text=tr('下一未标注'),state='normal' if not self.running and len(self.names)>len(self.inputs) else 'disabled')
        original=bool(page and self.mode!=tr('原图') and page['status'] not in DONE and not (self.mode==tr('标注') and not self.job and page.get('count')))
        self.pageno.configure(text=((tr('原图  ·  ') if original else '')+tr('第 {0} 页', f'{i + 1}')) if i is not None else '')
        text=tr('没有符合条件的页面') if self.names else tr('选择原图文件夹开始')
        if page:
            hint=page.get('note') or (tr('可双击进入单页调整。') if page['status'] in DONE else tr('等待批量处理。'))
            text=short(page['name'],34)+'\n'+short(hint,36)
        self.note.config(text=text)
        self.paint_later()

    def paint_later(self):
        if self._paint:self.top.after_cancel(self._paint)
        self._paint=self.top.after(65,self.paint)

    def paint(self):
        self._paint=None
        c=self.canvas
        w,h=c.winfo_width(),c.winfo_height()
        if min(w,h)<5:return
        i=self.selected()
        path=None
        try:
            if i is not None:
                page=self.item(i)
                if self.job and page['status'] in DONE and self.mode!=tr('原图'):
                    path=self.job.paths(i)[result_name(self.job.fmt) if self.mode==tr('成图') else 'preview.png']
                else:path=self.source/page['name']
            key=(path,self.mode,w,h,self.job.doc['revision'] if self.job else None,self.preview_id)
            if self._key==key:return
            c.delete('all')
            if path:
                with Image.open(path) as source:
                    source.draft('RGB',(w,h))
                    thumb=ImageOps.exif_transpose(source)
                    thumb.thumbnail((w-4,h-4),Image.Resampling.LANCZOS)
                    self.photo=ImageTk.PhotoImage(thumb,master=self.top)
                c.create_image(w//2,h//2,image=self.photo)
                if not self.job and self.mode==tr('标注') and page['name'] in self.inputs:
                    doc=self.inputs[page['name']]
                    pw,ph=doc['image_size_wh']
                    for region in self.api.decode_marks(doc,(pw,ph)):
                        points=[(w//2+(x/pw-.5)*thumb.width,h//2+(y/ph-.5)*thumb.height) for x,y in region.outline()]
                        c.create_polygon(points,fill='',outline='#ffcc54',width=2)
            else:c.create_text(w/2,h/2,text=tr('页面预览'),font=(FONT,12),fill=MUTED)
            self._key=key
        except Exception:
            self._key=None
            c.delete('all')
            c.create_text(w/2,h/2,text=tr('无法预览此文件'),font=(FONT,10),fill=GOLD)

    def start(self):
        if self.running:return
        if not self.job and not self.inputs:
            self.notify(tr('请先批量自动标注、导入标注或双击页面手动选框。'),GOLD)
            return
        try:
            if not self.job:
                fmt=tuple(OPTIONS)[self.export_kind.current()]
                self.remember_settings()
                self.job=Batch.create(self.source,self.dest,self.recursive.get(),self.names,fmt=fmt,method=self.selected_method(),
                                      block_type=self.block_type,book_color=self.book_color,scanner=self.scanner,auto_detect=False,
                                      marks=self.inputs,issues=self.issues,clean_strength=self.clean_strength,surface=self.surface)
                self.detach()
                self.keep_source(self.job.root/'batch.json')
                self.inputs={}
                self.issues={}
                bookmode.remember(self.source,self.block_type)
                if self.editor.path and self.editor.path.parent==self.source and not self.editor.batch_page and self.editor.book_color!=self.book_color:
                    self.editor.choose_color(self.book_color)
                if self.editor.path and self.editor.path.parent==self.source and not self.editor.batch_page and self.editor.block_type!=self.block_type:
                    self.editor.choose_type(self.block_type)
                if self.editor.path and self.editor.path.parent==self.source and not self.editor.batch_page and self.editor.surface!=self.surface:
                    self.editor.choose_surface(self.surface)
        except Exception as e:self.error(e);return
        job=self.job
        workers=max(0,self.parallel.current())
        self.completed=0
        self.current.clear()
        self.run_total=sum(p['status'] in ('pending','error') for p in job.pages)
        cursor=self.last_page
        active_sid=self.sid
        self.stop_event.clear()
        self.running=True
        limit=min(self.run_total,worker_count(workers))
        self.notify(tr('本次处理 {0} 页，同时最多 {1} 页。', f'{self.run_total}', f'{limit}'),MINT)
        self.filt=tr('全部')
        self.query.set('')
        self.refresh()
        def worker():
            try:
                warning=job.run(self.api,self.stop_event,lambda *msg:self.bus.put(msg),workers=workers)
                if not self.stop_event.is_set() and job.auto_detect and all(p['status'] in DONE and not p.get('missing') for p in job.pages):
                    try:self.catalog.capture(job,cursor,active_sid)
                    except Exception as exc:warning+=tr(' 图片已保存，未能更新本地草稿。')+str(exc)
                self.bus.put(('end',warning))
            except Exception as e:self.bus.put(('exception',explain(e)))
        threading.Thread(target=worker,daemon=True).start()
        self.top.after(60,self.poll)

    def stop(self):
        if self.running:
            self.stop_event.set()
            self.notify(tr('正在取消导入…') if self.importing else tr('正在暂停标注，等待已派发的页面保存。') if self.annotating else tr('正在暂停导出，已完成页面会保留。'),GOLD)
            self.controls()

    def poll(self):
        for _ in range(60):
            try:msg=self.bus.get_nowait()
            except queue.Empty:break
            event=msg[0]
            if self.annotating:
                if event in ('end','exception'):
                    self.finish_annotation(msg)
                    return
                self.scan_update(msg)
                continue
            if self.importing:
                if event=='verify':
                    _,n,total=msg
                    self.progress.configure(maximum=max(1,total),value=n)
                    if not self.stop_event.is_set():self.notify(tr('正在校验标注和原图   {0} / {1} 页', f'{n}', f'{total}'),MINT)
                    continue
                self.finish_import(msg)
                return
            if event in ('end','exception'):
                self.running=False
                self.current.clear()
                self.refresh()
                if event=='exception':self.error(RuntimeError(msg[1]))
                elif msg[1]:self.notify(msg[1],GOLD)
                else:self.summary()
                return
            _,i,n,total=msg
            if event=='start':
                self.current.add(i)
            else:
                self.current.discard(i)
                self.completed=n
            if self.filt==tr('全部') and not self.query.get():
                if self.tree.exists(str(i)):self.tree.item(str(i),**self.row_data(i))
                if event=='start' and not self.stop_event.is_set():
                    self.tree.selection_set(str(i))
                    self.tree.see(str(i))
            else:self.populate()
            if not self.stop_event.is_set():
                self.notify(tr('本次完成 {0} / {1} 页    ·    处理中 {2} 页    ·    ', f'{self.completed}', f'{total}', f'{len(self.current)}')
                            +short(self.names[i],40),MINT)
            else:
                self.notify(tr('正在暂停，等待 {0} 页保存。已完成页面会保留。', f'{len(self.current)}'),GOLD)
            self.controls()
        self.top.after(65,self.poll)

    def edit(self):
        i=self.selected()
        if i is None or self.running or self.editor.busy:return
        p=self.item(i)
        if self.job and (p['status'] not in DONE or p.get('missing')):return
        self.hide(closing_editor=True)
        if not self.editor.leave():
            self.show()
            return
        target=self.job or annotations.Draft(self)
        if not self.job:self.remember_page(i)
        self.editor.load(target.original(i),target,i)

    def toggle_check(self):
        i=self.selected()
        if self.running:return
        if not self.job:
            n=len(self.names)
            start=-1 if i is None else i
            target=next((k for k in ((start+j)%n for j in range(1,n+1)) if self.names[k] not in self.inputs),None)
            if target is not None:
                self.filt=tr('全部')
                self.query.set('')
                self.refresh(target)
                self.edit()
            return
        if i is None:return
        try:warning=self.job.check(i)
        except Exception as e:self.error(e);return
        self.refresh(i)
        self.summary()
        if warning:self.notify(warning,GOLD)
