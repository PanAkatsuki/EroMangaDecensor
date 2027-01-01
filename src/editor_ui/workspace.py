"""Build editor controls without also loading, saving or processing a page."""
import tkinter as tk
import angle_step
import app_info as product
import brand as branding
from export_format import OPTIONS
import language_menu
import pixel_inspector
from ui_locale import tr
from .theme import BG, PANEL, INK, MUTED, MINT, WARN, GOLD, FONT


class Workspace:
    def build_workspace(self, root):
        self._header(root)
        self._toolbar(root)
        sidebar = self._canvases(root)
        self._sidebar(sidebar)
        self._bind_canvas_events(root)

    def _header(self, root):
        header=tk.Frame(root,bg=BG)
        header.pack(fill='x',padx=16,pady=(7,5))
        brand=tk.Canvas(header,width=33,height=33,bg=BG,bd=0,highlightthickness=0)
        brand.pack(side='left',padx=(0,7))
        branding.draw(brand)
        self.brand_label=self.text(header,product.NAME,15,INK,True)
        self.brand_label.pack(side='left')
        self.help_button=tk.Button(header,text=product.VERSION+tr('  ·  帮助 F1'),command=self.show_help,
            bg=BG,fg=MINT,activebackground=PANEL,activeforeground=MINT,highlightthickness=0,
            bd=0,font=(FONT,-13,'bold'),relief='flat',padx=4,pady=5,cursor='hand2')
        self.help_button.pack(side='left',padx=(4,7))
        language_menu.add(self,header,FONT)
        self.btn(header,'export',tr('导出图片'),self.export,side='right',style='accent')
        self.formats={}
        format_bar=tk.Frame(header,bg='#263444',padx=2,pady=2)
        format_bar.pack(side='right',padx=(7,9))
        for key,label in OPTIONS.items():
            b=tk.Button(format_bar,text=label,command=lambda k=key:self.choose_format(k),
                font=(FONT,-13,'bold'),pady=5,padx=9,relief='flat',bd=0,highlightthickness=0,
                fg=MUTED,activeforeground=BG,activebackground=MINT,cursor='hand2',takefocus=0)
            b.pack(side='left')
            self.formats[key]=b
        self.btn(header,'batch',tr('漫画管理'),self.batch,side='right')
        self.btn(header,'import',tr('导入标注'),self.import_marks,side='right')
        self.btn(header,'open',tr('打开图片'),self.open,side='right')
        self.btn(header,'book',tr('打开漫画'),self.open_book,side='right')
        def resize_header(event):
            small=event.width<1040 or float(header.tk.call('tk','scaling'))>1.65
            tight=event.width<1050
            self.brand_label.config(text='EMD' if tight else product.NAME,font=(FONT,-18 if small else -21,'bold'))
            for key,button in self.formats.items():
                button.config(text='WebP' if tight and key=='webp' else OPTIONS[key],padx=5 if tight else 9)
            self.help_button.config(text=product.VERSION+(' · F1' if small else tr('  ·  帮助 F1')))
            for b in self.buttons.values():
                if b.master is header:b.config(padx=4 if tight else 7 if small else 10,font=(FONT,-13 if tight else -14 if small else -15))
        header.bind('<Configure>',resize_header)
        self.filename=self.text(header,'',9,MUTED)
        self.filename.pack(side='left',padx=14)
        footer=tk.Frame(root,bg=BG)
        footer.pack(side='bottom',fill='x',padx=16,pady=(5,9))
        self.save_badge=self.text(footer,'',9,MINT,True)
        self.save_badge.pack(side='right',padx=(10,0))
        self.status=self.text(footer,tr('Ctrl+L 打开漫画文件夹，Ctrl+O 打开单页。修改选框后自动保存标注。'),9,MUTED,anchor='w')
        self.scale_info=self.text(footer,'',9,MINT)
        self.scale_info.pack(side='right',padx=4)
        self.status.pack(side='left',fill='x',expand=True)

    def _toolbar(self, root):
        toolbar=tk.Frame(root,bg=BG)
        toolbar.pack(fill='x',padx=13,pady=(0,5))
        self.btn(toolbar,'edit',tr('双栏编辑'),lambda:self.switch('edit'))
        self.btn(toolbar,'original',tr('原图'),lambda:self.switch('original'))
        self.btn(toolbar,'fixed',tr('单图预览'),lambda:self.preview(False))
        self.btn(toolbar,'compare',tr('对比'),lambda:self.preview(True))
        tk.Frame(toolbar,bg='#465260',width=1,height=21).pack(side='left',padx=8)
        self.btn(toolbar,'add',tr('新增框 N'),self.toggle_draw)
        self.btn(toolbar,'duplicate',tr('复制框')+' Ctrl+D',self.duplicate)
        self.btn(toolbar,'delete',tr('删除 Del'),self.delete,style='delete')
        self.btn(toolbar,'undo',tr('撤销'),lambda:self.history(False))
        self.btn(toolbar,'redo',tr('重做'),lambda:self.history(True))
        self.btn(toolbar,'fit',tr('整页'),self.fit,side='right')
        self.btn(toolbar,'plus','＋',lambda:self.magnify(1.3),side='right')
        self.btn(toolbar,'actual','100%',self.actual_size,side='right')
        self.btn(toolbar,'minus','－',lambda:self.magnify(1/1.3),side='right')

        pager=tk.Frame(toolbar,bg=BG)
        pager.pack(side='left',expand=True)
        self.btn(pager,'prev_page',tr('上一页'),lambda:self.turn_page(-1))
        self.page_count=self.text(pager,'— / —',9,MUTED,True)
        self.page_count.pack(side='left',padx=5)
        self.btn(pager,'next_page',tr('下一页'),lambda:self.turn_page(1))
        def toolbar_size(event):
            # Windows 的字号会跟随 DPI 放大，窄窗口中按可用宽度给工具栏字号设置上限。
            scale=float(toolbar.tk.call('tk','scaling'))
            font_px=min(round(10*scale),max(12,min(15,(event.width-280)//65)))
            compact=event.width<1130 or 10*scale>font_px+1
            self.buttons['duplicate'].config(text=tr('复制框')+('' if event.width<1130 else ' Ctrl+D'))
            self.page_count.config(font=(FONT,-min(font_px,round(9*scale)),'bold'))
            for b in self.buttons.values():
                if b.master in (toolbar,pager):
                    b.config(padx=(3 if event.width<980 else 6) if compact else 9,font=(FONT,-font_px))
        toolbar.bind('<Configure>',toolbar_size)

        from typebar import AlgorithmBar
        self.typebar=AlgorithmBar(root,self.choose_surface)
        self.typebar.pack(fill='x',padx=15,pady=(0,7))

    def _canvases(self, root):
        body=tk.Frame(root,bg=BG)
        body.pack(fill='both',expand=True,padx=15)
        side=tk.Frame(body,bg=PANEL,width=285)
        side.pack(side='right',fill='y',padx=(10,0))
        side.pack_propagate(False)
        self.stage=tk.Frame(body,bg=BG)
        self.stage.pack(fill='both',expand=True)
        self.stage.rowconfigure(0,weight=1)
        self.stage.columnconfigure(0,weight=1,uniform='views')
        self.stage.columnconfigure(1,weight=1,uniform='views')
        self.panes=[]
        self.titles=[]
        self.notes=[]
        canvases=[]
        for i,(title,tint) in enumerate(((tr('编辑框'),GOLD),(tr('修复预览'),MINT))):
            pane=tk.Frame(self.stage,bg=PANEL,bd=0)
            self.panes.append(pane)
            top=tk.Frame(pane,bg='#202e3b',height=32)
            top.pack(fill='x')
            top.pack_propagate(False)
            tk.Frame(top,bg=tint,width=3).pack(side='left',fill='y',padx=(0,8))
            label=self.text(top,title,10,tint,True)
            label.pack(side='left')
            self.titles.append(label)
            if i==0:
                self.btn(top,'scan_page',tr('自动选框  A'),
                         self.auto_select,style='accent')
                self.buttons['scan_page'].configure(padx=7,pady=2,font=(FONT,-12,'bold'))
            else:
                self.method_label=tk.Label(top,bg='#214846',fg=MINT,padx=7,pady=2,
                                           bd=0,font=(FONT,-12,'bold'),takefocus=0)
                self.method_label.pack(side='left',padx=7)
            state=self.text(top,'',9,MUTED)
            state.pack(side='right',padx=9)
            self.notes.append(state)
            c=tk.Canvas(pane,bg='#0b1118',bd=0,highlightthickness=0,takefocus=1,width=8,height=8)
            c.pack(fill='both',expand=True)
            canvases.append(c)
        self.canvas,self.right_canvas=canvases
        self.layout()
        return side

    def _sidebar(self, side):
        section=tk.Frame(side,bg=PANEL)
        section.pack(fill='x',padx=10,pady=(10,4))
        self.heading=self.text(section,tr('选区'),10,INK,True)
        self.heading.pack(side='left')
        self.btn(section,'clear_page',tr('清空本页'),self.clear_page,
                 side='right',style='delete').config(padx=3,pady=4,font=(FONT,-12,'bold'))
        self.btn(section,'inspect',tr('像素诊断'),lambda:pixel_inspector.show(self,FONT),
                 side='right').config(padx=3,pady=4,font=(FONT,-12,'bold'))
        local=tk.Frame(side,bg=PANEL)
        local.pack(fill='x',padx=5,pady=(0,4))
        self.selection_label=self.text(local,tr('本框'),9,INK,True)
        self.selection_label.pack(side='left',padx=(0,2))
        self.btn(local,'fine',tr('恢复算法 ▾'),self.region_surfaces)
        self.buttons['fine'].pack_configure(expand=True,fill='x',padx=5)
        self.buttons['fine'].config(padx=5,pady=4,font=(FONT,-13))
        bulk=tk.Frame(side,bg=PANEL)
        bulk.pack(fill='x',padx=7,pady=(0,4))
        for name,label,action,hint in (
            ('select_all',tr('全选'),self.select_all_boxes,tr('Ctrl + 单击增减选框，Shift + 单击连续选择。')),
            ('apply_page',tr('应用到整页'),self.apply_page_properties,tr('将主框的恢复算法和不透明度应用到本页所有框'))):
            btn=self.btn(bulk,name,label,action)
            btn.config(padx=3,pady=3,font=(FONT,-12))
            btn.pack_configure(expand=True,fill='x')
            btn.bind('<Enter>',lambda e,s=hint:self.msg(s) if not self.busy else None)
        self.held_bar=tk.Frame(side,bg=PANEL)
        self.held_bar.pack(fill='x',padx=10)
        self.held_button=tk.Button(self.held_bar,command=self.review_held,bd=0,pady=4,relief='flat',
            bg='#293744',fg=WARN,activebackground=MINT,activeforeground=BG,
            font=(FONT,9),cursor='hand2',anchor='w')
        self.fine_hint=self.text(side,tr('按 A 自动选框，按 N 手绘'),9,MUTED)
        self.fine_hint.pack(anchor='w',padx=13,pady=(0,5))
        self.frame_toolbar(side,FONT)
        tools=tk.Frame(side,bg=PANEL)
        tools.pack(side='bottom',fill='x',padx=12,pady=(3,10))
        tk.Frame(tools,bg='#344455',height=1).pack(fill='x',pady=(0,6))
        info_row=tk.Frame(tools,bg=PANEL)
        info_row.pack(fill='x')
        self.btn(info_row,'step',tr('步长 ▾'),self.step_menu,side='right').configure(padx=4,pady=5,font=(FONT,-12))
        self.readout=self.text(info_row,tr('未选择区域'),10,INK,False,height=2,justify='left',anchor='w')
        self.readout.pack(fill='x')
        row=tk.Frame(tools,bg=PANEL)
        row.pack(fill='x',pady=(7,5))
        self.btn(row,'snap',tr('贴合边缘'),self.snap_selected)
        self.btn(row,'reset',tr('还原矩形'),self.reset_shape)
        self.btn(row,'left','−1°',lambda:self.turn(-self.turn_step))
        self.btn(row,'right','＋1°',lambda:self.turn(self.turn_step))
        for name in ('snap','reset','left','right'):
            self.buttons[name].configure(padx=3,font=(FONT,-12))
            self.buttons[name].pack_configure(padx=2)
        self.set_step(angle_step.read(),persist=False)
        ar=tk.Frame(tools,bg=PANEL)
        ar.pack(fill='x',pady=(3,0))
        self.alpha_text=self.text(ar,tr('不透明度'),9,MINT,True)
        self.alpha_text.pack(side='left')
        self.btn(ar,'auto',tr('自动'),lambda:self.opacity(None),side='right')
        self.alpha=tk.DoubleVar(value=48.)
        self.slider=tk.Scale(tools,variable=self.alpha,from_=0,to=95,resolution=.1,orient='horizontal',
                showvalue=0,sliderlength=17,bg=PANEL,fg=INK,troughcolor='#324655',activebackground=MINT,
                bd=0,highlightthickness=0,relief='flat',width=16,takefocus=1)
        self.slider.configure(bg='#5aa99c',sliderrelief='flat')
        self.slider.pack(fill='x',padx=2,pady=6)
        self.alpha.trace_add('write',self.slider_change)
        self.slider.bind('<ButtonPress-1>',self.slider_begin)
        self.slider.bind('<ButtonRelease-1>',self.slider_end)
        helptext=self.text(tools,tr('绿色虚线定位色块，黄线限制修复范围。\n双击当前边线加点，右键点方点删除。\n方向键微调，按住 Shift 每次移动 0.1 px。'),9,MUTED,justify='left')
        self.helptext=helptext
        def show_help(event):
            # 小窗口也要容纳待定框、选区列表和三种编辑目标。
            compact=event.height<525
            if event.height<620:helptext.pack_forget()
            elif not helptext.winfo_manager():helptext.pack(anchor='w',pady=(6,0))
            target_row=self.targets['both'].master
            if compact:self.fine_hint.pack_forget()
            elif not self.fine_hint.winfo_manager():
                self.fine_hint.pack(anchor='w',padx=13,pady=(0,5),before=target_row)
            section.pack_configure(pady=(3,1) if compact else (10,4))
            tools.pack_configure(pady=(1,4) if compact else (3,10))
            row.pack_configure(pady=(2,1) if compact else (7,5))
            self.slider.pack_configure(pady=2 if compact else 6)
            self.buttons['auto'].config(pady=1 if compact else 5,font=(FONT,-12 if compact else -14))
            for name in ('snap','reset','left','right'):
                self.buttons[name].config(pady=3 if compact else 6)
            for b in self.targets.values():b.config(pady=2 if compact else 4)
        side.bind('<Configure>',show_help)

        listing=tk.Frame(side,bg=PANEL)
        listing.pack(fill='both',expand=True,padx=10,pady=(0,6))
        scroll=tk.Scrollbar(listing,orient='vertical')
        self.list=tk.Listbox(listing,bg=PANEL,fg=INK,bd=0,highlightthickness=0,activestyle='none',
            selectbackground='#365267',selectforeground=INK,font=(FONT,-14),exportselection=False,
            yscrollcommand=scroll.set)
        scroll.config(command=self.list.yview)
        scroll.pack(side='right',fill='y')
        self.list.pack(side='left',fill='both',expand=True)
        self.list.bind('<<ListboxSelect>>',self.from_list)
        for modifier in ('Control','Shift','Control-Shift'):
            self.list.bind(f'<{modifier}-ButtonPress-1>',self.list_multi)
            self.list.bind(f'<{modifier}-B1-Motion>',lambda e:'break')
        self.list.bind('<Control-a>',self.key)

    def _bind_canvas_events(self, root):
        c=self.canvas
        c.bind('<Configure>',self.configure)
        c.bind('<ButtonPress-1>',self.down)
        c.bind('<ButtonPress-2>',self.pan)
        c.bind('<ButtonPress-3>',self.right_down)
        c.bind('<Double-Button-1>',self.double)
        for b in (1,2,3):
            c.bind(f'<B{b}-Motion>',self.motion)
            c.bind(f'<ButtonRelease-{b}>',self.up)
        c.bind('<Motion>',self.hover)
        c.bind('<MouseWheel>',lambda e:self.magnify(1.18 if e.delta>0 else 1/1.18,e))
        c.bind('<Button-4>',lambda e:self.magnify(1.18,e))
        c.bind('<Button-5>',lambda e:self.magnify(1/1.18,e))
        rc=self.right_canvas
        for button in (1,2,3):
            rc.bind(f'<ButtonPress-{button}>',self.pan)
            rc.bind(f'<B{button}-Motion>',self.motion)
            rc.bind(f'<ButtonRelease-{button}>',self.up)
        rc.bind('<MouseWheel>',lambda e:self.magnify(1.18 if e.delta>0 else 1/1.18,e))
        rc.bind('<Button-4>',lambda e:self.magnify(1.18,e))
        rc.bind('<Button-5>',lambda e:self.magnify(1/1.18,e))
        # 在列表和滑块的默认按键处理前拦截翻页键，避免同时改变选框或不透明度。
        for widget in (self.list,self.slider):
            for sequence in ('<Prior>','<Next>'):
                widget.bind(sequence,self.key)
        root.bind('<KeyPress>',self.key)
        root.bind('<KeyRelease-space>',self.release_space)
        root.bind('<FocusOut>',self.release_space)
        root.protocol('WM_DELETE_WINDOW',self.close)

    @staticmethod
    def text(parent,msg,size,fg=INK,bold=False,**kw):
        return tk.Label(parent,text=msg,font=(FONT,-round(size*1.39),'bold' if bold else 'normal'),
                        bg=parent['bg'],fg=fg,**kw)

    def btn(self,parent,key,title,fn,side='left',style='plain'):
        b=tk.Button(parent,text=title,command=fn,bd=0,relief='flat',highlightthickness=0,cursor='hand2',
                    padx=10,pady=7,font=(FONT,-14),activebackground='#aef7e5',activeforeground='#132a30',
                    disabledforeground='#8191a0')
        b.pack(side=side,padx=3)
        self.buttons[key]=b
        b.style=style
        return b
