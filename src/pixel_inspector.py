"""Non-modal pixel inspector for a color or B&W halftone box."""
import queue
import threading
import tkinter as tk

import numpy as np
from PIL import Image, ImageTk

import algorithms
import pixel_trace
import surfaces
from ui_locale import tr
from diagnostic_words import note


from halftone_pipeline import GROUPS, OWNER, PHASE_WRITES
from halftone_steps import MODULES, word, status, details
from v2_steps import CONTOUR_STEPS, contour_rows, title as step_title

BG, PANEL, FIELD, LINE = '#10171f', '#192430', '#0b121a', '#314252'
TEXT_FG, MUTED, MINT = '#edf3fa', '#abbccd', '#7ae1cd'
UP, DOWN, CHROMA = '#18d6c5','#ff9058','#c397ff'
PHASE_STEPS = ('phase_strength','adaptive')
HEAT = ((16,30,49),(24,214,197),(255,194,77))


def supported(ed):
    if not ed.im or not ed.valid():
        return False
    return True


def show(ed,font):
    current=getattr(ed,'pixel_inspector',None)
    if current and current.win.winfo_exists():
        current.win.deiconify()
        current.win.lift()
        return
    ed.pixel_inspector=Inspector(ed,font)


def _channel(a):
    if a.ndim==1:
        return a.astype('i')
    return a.astype('i') @ np.array([299,587,114],dtype='i')


def render(trace,name,view):
    if view=='weights':
        if name in PHASE_STEPS and trace.phase_weights is not None:
            strength=np.clip(trace.phase_weights.sum(axis=0),0.,1.)[...,None]
        else:
            layer=trace.layers.get(name)
            if not layer or not layer.count:return None
            # A fixed logarithmic scale keeps one-level residuals visible.
            delta=abs(layer.after.astype('int16')-layer.before)
            if delta.ndim==2:delta=delta.max(axis=1)
            strength=np.zeros((*trace.shape,1),dtype='f')
            strength.ravel()[layer.indices]=np.log2(1.+delta.astype('f'))/8.
        low,mid,high=np.asarray(HEAT,dtype='f')
        rgb=low+np.minimum(2.*strength,1.)*(mid-low)+np.maximum(2.*strength-1.,0.)*(high-mid)
        # Retain faint contours for orientation even where the weight is zero.
        rgb+=((trace.original.astype('f')-128.)*.14)*(1.-strength)
        return Image.fromarray(np.clip(rgb,0,255).astype('uint8'))
    if view in ('pre','post'):
        pair=trace.pair(name)
        return Image.fromarray(pair[view=='post']) if pair is not None else None
    if view in ('orig','out'):
        return Image.fromarray(trace.original if view=='orig' else trace.image)
    pixels=trace.image.copy()
    if view=='mask':
        pixels[:]=[12,19,28]
    layer=trace.layers.get(name)
    if layer is not None and layer.count:
        if layer.before.ndim==2:
            rgbdiff=layer.after.astype('i')-layer.before
            pure_color=(np.ptp(rgbdiff,axis=1)>0) if name in ('chroma','finish') else np.zeros(layer.count,bool)
            if trace.color:
                pure_color=np.ptp(rgbdiff,axis=1)*500>abs(_channel(rgbdiff))
        else:
            pure_color=np.zeros(layer.count,bool)
        delta=_channel(layer.after)-_channel(layer.before)
        colors=np.array(((24,214,197),(255,144,88),(195,151,255)),dtype='uint16')
        tint=colors[np.where(pure_color|(delta==0),2,delta<0)]
        flat=pixels.reshape(-1,3)
        if view=='lit':
            tint=(tint*3+flat[layer.indices])//4
        flat[layer.indices]=tint
    return Image.fromarray(pixels)


def _value(n):
    return '/'.join(map(str,n)) if np.ndim(n) else str(n)


class Inspector:
    def __init__(self,ed,font):
        self.ed,self.font=ed,font
        w=self.win=tk.Toplevel(ed.root,bg=BG)
        w.title('EroMangaDecensor  ·  '+word('title'))
        sw,sh=w.winfo_screenwidth(),w.winfo_screenheight()
        width=min(sw-40,max(1120,min(1640,round(sw*.68))))
        height=min(sh-88,max(764,min(1100,round(sh*.8))))
        w.geometry(f'{width}x{height}')
        w.minsize(800,520)
        w.transient(ed.root)
        w.protocol('WM_DELETE_WINDOW',self.close)
        w.bind('<Escape>',lambda event:self.close())
        self.trace=self.key=self.job=self.timer=None
        self.queue=queue.Queue()
        self.view='split'
        self.divider=.5
        self.comparison=None
        self.sliding=False
        self.tab='rules'
        self.filter='all'
        self.layout='stage_view'
        self.expanded=set()
        self.groups,self.owner=GROUPS,OWNER
        self.selected='final'
        self.scale=1.
        self.fit=True
        self.drag=self.pin=self.hover=None
        self.pan=np.zeros(2)
        self.rows=[]
        self.row_height={}
        self.pixel_names=[]
        self.image=None
        self.ready=None
        self.status=word('waiting')
        top=tk.Frame(w,bg=BG)
        top.pack(fill='x',padx=15,pady=12)
        self.label(top,word('title'),18,MINT,True).pack(side='left')
        self.next=self.button(top,'›',lambda:self.step(1),'right')
        self.box=self.label(top,'',13,TEXT_FG,True)
        self.box.pack(side='right',padx=9)
        self.prev=self.button(top,'‹',lambda:self.step(-1),'right')
        self.meta=self.label(top,'',13)
        self.meta.pack(side='left',padx=16)
        body=tk.Frame(w,bg=BG)
        body.pack(fill='both',expand=True,padx=12,pady=(0,12))
        self.left=left=tk.Frame(body,bg=PANEL,width=290)
        left.pack(side='left',fill='y')
        left.pack_propagate(False)
        heading=tk.Frame(left,bg=PANEL)
        heading.pack(fill='x',padx=10,pady=(11,6))
        self.label(heading,word('list'),14,TEXT_FG,True).pack(side='left')
        self.count=self.label(heading,'',12,MINT)
        self.count.pack(side='right')
        modes=tk.Frame(left,bg=PANEL)
        modes.pack(fill='x',padx=8,pady=(0,4))
        self.layouts={k:self.button(modes,word(k),lambda k=k:self.set_layout(k),fill=True)
                      for k in ('stage_view','timeline')}
        filters=tk.Frame(left,bg=PANEL)
        filters.pack(fill='x',padx=8,pady=(2,10))
        self.filters={k:self.button(filters,word(k),lambda k=k:self.set_filter(k),fill=True)
                      for k in ('changed','ran','all')}
        self.tip=self.label(left,word('stage_tip'),12,wraplength=260,justify='left',anchor='w')
        self.tip.pack(side='bottom',fill='x',padx=13,pady=7)
        self.final_btn=self.button(left,word('final'),self.show_final,side='top')
        self.final_btn.pack_configure(fill='x',padx=10,pady=(0,7))
        self.steps=tk.Canvas(left,bg=FIELD,bd=0,highlightthickness=0,width=10,height=10)
        scroll=tk.Scrollbar(left,command=self.steps.yview,width=12)
        scroll.pack(side='right',fill='y')
        self.steps.config(yscrollcommand=scroll.set,yscrollincrement=1)
        self.steps.pack(fill='both',expand=True)
        self.steps.bind('<Configure>',lambda e:self.draw_steps())
        self.steps.bind('<MouseWheel>',lambda e:self.steps.yview_scroll(-33 if e.delta>0 else 33,'units'))
        self.steps.bind('<Button-1>',self.choose_row)
        w.bind('<Up>',lambda event:self.navigate(-1))
        w.bind('<Down>',lambda event:self.navigate(1))
        right=tk.Frame(body,bg=PANEL)
        right.pack(side='left',fill='both',expand=True,padx=(9,0))
        bar=tk.Frame(right,bg=PANEL)
        bar.pack(fill='x',padx=9,pady=9)
        self.views={k:self.button(bar,word(k),lambda k=k:self.set_view(k))
                    for k in ('orig','out','lit','mask')}
        self.button(bar,word('fit'),self.reset,'right')
        self.button(bar,'+',lambda:self.zoom(1),'right')
        self.scale_label=self.label(bar,'100%',12,TEXT_FG,width=6)
        self.scale_label.pack(side='right')
        self.button(bar,'−',lambda:self.zoom(-1),'right')
        switch=tk.Frame(right,bg=PANEL)
        switch.pack(fill='x',padx=9,pady=(0,7))
        for k in ('pre','split','post','weights'):
            self.views[k]=self.button(switch,word(k),lambda k=k:self.set_view(k))
        self.views['weights'].config(state='disabled')
        self.forward=self.button(switch,'↓',lambda:self.navigate(1),'right')
        self.backward=self.button(switch,'↑',lambda:self.navigate(-1),'right')
        self.position=self.label(switch,'',12,MINT)
        self.position.pack(side='right',padx=6)
        self.info=self.label(right,'',13,TEXT_FG,True,anchor='w',justify='left')
        self.info.pack(fill='x',padx=14,pady=(1,6))
        bottom=tk.Frame(right,bg=PANEL)
        bottom.pack(side='bottom',fill='x',padx=13,pady=(8,10))
        legend=tk.Frame(bottom,bg=PANEL)
        legend.pack(fill='x')
        self.legend=[self.label(legend,'',12) for _ in HEAT]
        for label in self.legend:label.pack(side='left',padx=(0,12))
        self.update_legend()
        self.coord=self.label(legend,'',12,TEXT_FG,True)
        self.coord.pack(side='right')
        tabs=tk.Frame(bottom,bg=PANEL)
        tabs.pack(fill='x',pady=(5,4))
        self.tabs={k:self.button(tabs,word(k),lambda k=k:self.show_tab(k))
                   for k in ('rules','values')}
        self.unpin=self.button(tabs,note('unlock'),lambda:self.lock(None),'right')
        self.filters['point']=self.button(tabs,note('point'),self.point_filter,'right')
        for button in (*self.tabs.values(),self.filters['point'],self.unpin):
            button.config(pady=3,padx=6)
        self.unpin.config(state='disabled')
        self.filters['point'].config(state='disabled')
        history_box=tk.Frame(bottom,bg=PANEL)
        history_box.pack(fill='x')
        self.history=tk.Text(history_box,bg=PANEL,fg=TEXT_FG,font=(font,-13),wrap='word',width=1,
                             height=5,bd=0,highlightthickness=0,state='disabled',cursor='arrow')
        scroll_text=tk.Scrollbar(history_box,width=10,command=self.history.yview)
        scroll_text.pack(side='right',fill='y')
        self.history.config(yscrollcommand=scroll_text.set)
        self.history.pack(side='left',fill='both',expand=True)
        self.explanation=tk.Text(history_box,bg=PANEL,fg=TEXT_FG,font=(font,-13),
                                 wrap='word',height=5,width=1,bd=0,highlightthickness=0,
                                 state='disabled',cursor='arrow')
        self.explanation.tag_configure('tag',foreground=MINT,font=(font,-13,'bold'))
        self.edge_rows={}
        self.explanation.tag_configure('used',foreground=MINT)
        self.explanation.tag_configure('edge_focus',background=LINE)
        self.explanation.bind('<Motion>',self.locate_edge)
        self.explanation.bind('<Leave>',lambda e:self.locate_edge())
        self.explanation.bind('<MouseWheel>',lambda e:self.locate_edge())
        self.scroll_text=scroll_text
        self.show_tab('rules')
        self.history.tag_configure('current',foreground=MINT)
        self.history.tag_configure('step',underline=True)
        self.history.tag_configure('later',foreground=MUTED)
        self.history.tag_configure('last',foreground='#ffd96a')
        self.history.tag_bind('step','<Enter>',lambda e:self.history.config(cursor='hand2'))
        self.history.tag_bind('step','<Leave>',lambda e:self.history.config(cursor='arrow'))
        self.history.tag_bind('step','<Button-1>',self.follow_record)
        self.note=self.label(bottom,word('guide'),12,anchor='w',justify='left')
        self.note.pack(fill='x',pady=(5,0))
        self.canvas=c=tk.Canvas(right,bg=FIELD,highlightthickness=0,bd=0,width=10,height=10,cursor='crosshair')
        c.pack(fill='both',expand=True)
        c.bind('<Configure>',lambda e:self.paint())
        c.bind('<MouseWheel>',lambda e:self.zoom(1 if e.delta>0 else -1,(e.x,e.y)))
        c.bind('<Motion>',self.motion)
        c.bind('<Button-1>',self.press)
        c.bind('<B1-Motion>',self.move)
        c.bind('<ButtonRelease-1>',self.release)
        self.compact=[b for row in (bar,switch) for b in row.winfo_children() if isinstance(b,tk.Button)]
        right.bind('<Configure>',self.resize)
        self.highlight()
        self.poll()

    def resize(self,event):
        # Reserve room for the image on short displays. Longer explanations
        # and the pixel list share the same scrollbar on every display.
        w,h=event.width,event.height
        rows=max(4,min(13,4+(h-440)//62))
        for area in (self.explanation,self.history):area.config(height=rows)
        for label in (self.info,self.note):label.config(wraplength=max(180,w-30))
        for b in self.compact:b.config(padx=4 if w<540 else 8,pady=4 if h<540 else 6)
        width=min(374,290+max(0,self.win.winfo_width()-930)//4)
        self.left.config(width=width)
        self.tip.config(wraplength=width-28)

    def label(self,parent,text,size=13,color=MUTED,bold=False,**kw):
        return tk.Label(parent,text=text,bg=parent['bg'],fg=color,bd=0,
                        font=(self.font,-size,'bold' if bold else 'normal'),**kw)

    def update_legend(self):
        if self.view=='weights':
            labels=('0%','50%','100%') if self.is_phase_map() else ('0','Δ 15','Δ 255')
            entries=[(k,'#%02x%02x%02x'%rgb) for k,rgb in zip(labels,HEAT)]
        else:
            entries=[(word('brighter'),UP),(word('darker'),DOWN),(word('color'),CHROMA)]
        for label,(title,color) in zip(self.legend,entries):
            label.config(text='■ '+title,fg=color if color!='#101e31' else MUTED)

    def button(self,parent,text,fn,side='left',fill=False):
        b=tk.Button(parent,text=text,command=fn,bg=LINE,fg=TEXT_FG,cursor='hand2',
                    activebackground=MINT,activeforeground=BG,disabledforeground='#8496a8',
                    relief='flat',highlightthickness=0,bd=0,padx=8,pady=6,
                    font=(self.font,-12,'bold'),takefocus=True)
        b.pack(side=side,expand=fill,fill='x' if fill else 'none',padx=2)
        return b

    def close(self):
        if self.timer is not None:self.win.after_cancel(self.timer)
        self.ed.pixel_inspector=None
        self.win.destroy()

    def step(self,by):
        ed=self.ed
        if ed.busy or not ed.valid() or ed.drag:return
        new=ed.sel+by
        if 0<=new<len(ed.regions):
            ed.sel=new
            ed.select_ui()
            ed.overlay()

    def signature(self):
        e=self.ed
        return (id(e.im),e.regions,e.sel,e.block_type,e.clean_strength,e.surface,e.active_pipeline())

    def poll(self):
        e=self.ed
        key=self.signature()
        if key!=self.key:
            self.key=key
            self.trace=self.image=self.comparison=self.pin=self.hover=self.drag=None
            self.pixel_names=[]
            if self.filter=='point':self.filter='all'
            self.unpin.config(state='disabled')
            self.filters['point'].config(state='disabled')
            self.views['weights'].config(state='disabled')
            if self.view=='weights':self.view='split'
            self.update_legend()
            self.sliding=False
            self.position.config(text='')
            self.explain()
            self.show_tab('rules')
            self.fit=True
            self.status=word('waiting') if supported(e) else word('empty')
            self.box.config(text=word('box',e.sel+1 if e.valid() else '–',len(e.regions)))
            self.meta.config(text='')
            self.final_btn.config(text=word('final'),bg=LINE,fg=MUTED)
            self.count.config(text='')
            self.info.config(text='')
            self.draw_steps()
            self.paint()
            self.describe(None)
            self.ready=supported(e)
        self.prev.config(state='normal' if e.valid() and e.sel>0 else 'disabled')
        self.next.config(state='normal' if e.valid() and e.sel+1<len(e.regions) else 'disabled')
        if not self.queue.empty():
            previous,result=self.queue.get_nowait()
            self.job=None
            if previous==key:
                if isinstance(result,str):
                    self.status=word('err')+'  ·  '+result
                    self.paint()
                else:
                    self.apply(result)
        if self.job is None and self.ready and not (e.busy or e.drag or e.slider_start is not None):
            self.ready=False
            task=(self.queue,key,e.im)
            self.job=threading.Thread(target=self.run,args=task,daemon=True)
            self.job.start()
        self.timer=self.win.after(135,self.poll)

    @staticmethod
    def run(out,key,image):
        _,regions,index,mode,clean,surface,pipeline=key
        try:
            result=pixel_trace.inspect(image,regions,index,block_type=mode,clean_strength=clean,
                                       surface=surface,pipeline=pipeline,
                                       algorithm=algorithms.default(surface,regions[index].book_color))
        except Exception as exc:
            result=str(exc) or type(exc).__name__
        out.put((key,result))

    def apply(self,trace):
        self.trace=trace
        if self.groups is not trace.groups:self.expanded.clear()
        self.groups,self.owner=trace.groups,trace.owner
        report=trace.report
        periods=report.get('screen_local_periods') or ([report['period_px']] if report.get('period_px') else [])
        period=' / '.join(f'{p:.3f}' for p in periods)+' px' if periods else word('no_period')
        alpha=tr('不透明度 {0}',f"{report['opacity_used']:.1%}")
        kind=tr('彩色') if trace.color else tr('平涂') if trace.flat else tr('网点')
        if trace.flat:period=''
        self.layouts['stage_view'].config(text=word('rgb_stages' if trace.color else 'flat_stages' if trace.flat else 'stage_view'))
        self.meta.config(text='    ·    '.join(filter(None,(kind,period,alpha,
                         word('total',f"{trace.count('final'):,}")))))
        changed=[m for m in trace.history if trace.count(m)>0]
        self.count.config(text=word('track',len(trace.history),len(changed)))
        prefer=('edge_transition','edge_profile','split_band','phase','edge_mix') if trace.edged else ('secondary','verify','phase')
        if trace.color:prefer=('rgb_join','rgb_local','rgb_chroma','rgb_response','rgb_direct')
        focus=next((k for k in prefer if k in changed),'final')
        if focus=='final' and changed:
            extra=[k for k in changed if k!='inverse']
            if extra:focus=max(extra,key=trace.count)
        self.selected=self.owner.get(focus,focus) if self.layout=='stage_view' else focus
        self.set_filter(self.filter)

    def highlight(self):
        for items,key in ((self.layouts,self.layout),(self.filters,self.filter),(self.views,self.view),(self.tabs,self.tab)):
            for name,b in items.items():
                b.config(bg=MINT if name==key else LINE,fg=BG if name==key else TEXT_FG)

    def set_layout(self,key):
        if self.layout==key:return
        self.layout=key
        if key=='stage_view':
            if self.filter=='point':self.filter='all'
            self.selected=self.owner.get(self.selected,self.selected)
        elif (self.selected in self.groups or self.selected=='adaptive') and self.trace is not None:
            ran=self.trace.ran[self.selected]
            self.selected=next((k for k in ran if self.trace.count(k)),ran[0] if ran else 'final')
        self.set_filter(self.filter)

    def is_phase_map(self):
        return (self.selected in PHASE_STEPS and self.trace is not None
                and self.trace.phase_weights is not None)

    def set_filter(self,key):
        if key=='point':
            if not self.pixel_names:return
            self.layout='timeline'
            self.tip.config(text=note('links'))
            if self.selected not in self.pixel_names:self.selected=self.pixel_names[0]
        else:
            tip='flat_tip' if self.trace is not None and self.trace.flat else 'stage_tip'
            self.tip.config(text=word(tip if self.layout=='stage_view' else 'unique'))
        self.filter=key
        self.highlight()
        self.steps.yview_moveto(0.)
        self.draw_steps()
        self.choose(self.selected if self.selected in self.rows else 'final')

    def point_filter(self):
        if not self.pixel_names:return
        self.set_filter('all' if self.filter=='point' else 'point')
        self.show_tab('values')

    def follow_record(self,event):
        # A group may merge two separate writes. Follow the actual leaf.
        tags=self.history.tag_names(f'@{event.x},{event.y}')
        name=next((tag[5:] for tag in tags if tag.startswith('jump:')),None)
        if name and name in self.pixel_names:
            self.layout='timeline'
            if self.filter!='point':self.tip.config(text=word('unique'))
            self.pick(name)
            self.show_tab('rules')
        return 'break'

    def show_final(self):
        if self.trace is None:return
        if self.view in ('orig','out'):self.view='split'
        self.highlight()
        self.choose('final')

    def set_view(self,key):
        self.view=key
        self.highlight()
        self.choose(self.selected)

    def state(self,name):
        return status(self.trace,name)

    def show_tab(self,key):
        self.tab=key
        active=self.explanation if key=='rules' else self.history
        for area in (self.explanation,self.history):
            area.pack_forget()
            area.config(yscrollcommand='')
        active.pack(side='left',fill='both',expand=True)
        active.config(yscrollcommand=self.scroll_text.set)
        self.scroll_text.config(command=active.yview)
        self.highlight()
        if hasattr(self,'note'):self.update_hint()

    def update_hint(self):
        if self.tab=='rules' and self.edge_rows and self.image is not None:
            hint=tr('将鼠标移到某一行，可在预览中定位该边。')
        elif self.pixel_names and self.tab=='values':hint=note('links')
        elif self.view=='weights' and not self.is_phase_map():hint=word('delta_tip')
        elif self.pin is not None:hint=word('pin')
        else:hint=word('slide' if self.comparison is not None else 'guide')
        self.note.config(text=hint)

    def locate_edge(self,event=None):
        # Show the real segment only while the user points to its row.
        # This overlay never alters the before/after images or pixel masks.
        if not self.edge_rows:return
        c,text=self.canvas,self.explanation
        c.delete('edge_focus')
        text.tag_remove('edge_focus','1.0','end')
        if event is None or self.image is None or self.trace is None:return
        row=int(text.index(f'@{event.x},{event.y}').split('.')[0])
        side=self.edge_rows.get(row)
        if side is None:return
        text.tag_add('edge_focus',f'{row}.0',f'{row}.end')
        origin=np.array([self.trace.left,self.trace.top])
        ends=self.pan+(np.array([side['a'],side['b']])-origin)*self.scale
        color=MINT if side['pixels'] else '#ffd96a'
        for ink,width in ((FIELD,4),(color,2)):
            c.create_line(*ends.ravel(),fill=ink,width=width,tags='edge_focus')

    def explain(self):
        text=self.explanation
        self.edge_rows.clear()
        text.config(state='normal')
        text.delete('1.0','end')
        if self.trace:
            data=self.decision
            for i,(key,line) in enumerate(zip(('why','when','how'),(data[2],data[0],data[1]))):
                if i:text.insert('end','\n')
                text.insert('end',word(key)+'   ','tag')
                text.insert('end',line)
            if self.selected in CONTOUR_STEPS:
                # Logical lines stay stable when the user scrolls or wraps text.
                entries={label:side for side,label in contour_rows(self.trace.facts,self.selected)}
                for row,line in enumerate(data[2].splitlines(),1):
                    if line in entries:
                        self.edge_rows[row]=entries[line]
                        if entries[line]['pixels']:
                            text.tag_add('used',f'{row}.0',f'{row}.end')
        text.yview_moveto(0.)
        text.config(state='disabled')

    def navigate(self,step):
        if self.rows:
            i=self.rows.index(self.selected) if self.selected in self.rows else (-1 if step>0 else len(self.rows))
            if 0<=i+step<len(self.rows):self.pick(self.rows[i+step])
        return 'break'

    def pick(self,name):
        if self.layout=='stage_view' and (name in self.owner or name=='adaptive'):
            self.expanded.add(self.owner.get(name,'texture'))
        if self.view in ('orig','out'):
            self.view='split'
            self.highlight()
        self.choose(name)

    def draw_steps(self):
        c,t=self.steps,self.trace
        c.delete('all')
        self.rows=[]
        self.row_y={}
        self.row_height={}
        if t is None:return
        w=c.winfo_width()
        self.final_btn.config(text=word('final')+f"    {t.count('final'):,} px",
                              bg='#244449' if self.selected=='final' else LINE,fg=MINT)
        def visible(k):
            if self.filter=='changed':return bool(t.count(k))
            if self.filter=='ran':return bool(t.ran[k]) if k in t.ran else k in t.history
            return True
        if self.filter=='point':
            order=self.pixel_names
        elif self.layout=='timeline':
            order=[k for k in t.history if visible(k)]
            if self.filter=='all':
                order.extend(k for k in self.owner if k not in t.history)
        else:
            order=[]
            for g,children in self.groups.items():
                if g=='texture':
                    children=tuple('adaptive' if k=='phase' else k for k in children if k!='phase_commit')
                show=[k for k in children if visible(k)]
                if not show:continue
                order.append(g)
                if g in self.expanded:order.extend(show)
        total=max(1,t.facts['owned'])
        y=0
        for k in order:
            self.rows.append(k)
            self.row_y[k]=y
            selected=k==self.selected
            state=self.state(k)
            color={'changed':MINT,'analysis':'#8abaff','still':MUTED,'off':'#8192a5'}[state]
            header=k in self.groups
            indent=36 if self.layout=='stage_view' and not header else 24
            hit=k in self.pixel_names or any(key in self.pixel_names for key in t.ran.get(k,()))
            label=step_title(t,k,word)
            if header:label=f'{list(self.groups).index(k)+1:02d}  '+label
            elif self.layout=='timeline' and k in t.order:label=f'{t.order[k]:02d}  '+label
            value=f'{t.count(k):,}' if state=='changed' else word(state)
            metric=c.create_text(w-10,y+16,text=value,anchor='e',fill=color,font=(self.font,-12))
            # Use the real localized glyph widths. A long label can wrap
            # without colliding with its own count or the next row.
            available=max(95,c.bbox(metric)[0]-indent-7)
            title=c.create_text(indent,y+16,text=label,anchor='w',width=available,
                                fill=TEXT_FG if state!='off' else color,
                                font=(self.font,-12,'bold' if selected or header else 'normal'))
            _,a,_,b=c.bbox(title)
            height=self.row_height[k]=max(33,b-a+10)
            c.move(title,0,(height-33)//2)
            c.move(metric,0,(height-33)//2)
            rect=c.create_rectangle(0,y,w,y+height,fill='#244449' if selected else '#1d2e3b' if header else FIELD,outline='')
            c.tag_lower(rect)
            if selected:c.create_rectangle(0,y,3,y+height,fill=MINT,outline='')
            if header:
                pts=(8,y+13,18,y+13,13,y+19) if k in self.expanded else (10,y+11,16,y+16,10,y+21)
                c.create_polygon(*pts,fill='#ffd96a' if hit else MINT)
            elif hit:
                c.create_polygon(indent-10,y+10,indent-4,y+16,indent-10,y+22,indent-16,y+16,fill='#ffd96a')
            else:
                c.create_oval(indent-13,y+14,indent-7,y+20,fill=color if state in ('changed','analysis') else '',outline=color)
            y+=height
            if state=='changed' and t.count(k):
                c.create_rectangle(24,y-3,24+max(2,(w-35)*t.count(k)/total),y-1,fill='#418477',outline='')
        self.content_height=y
        c.config(scrollregion=(0,0,w,y))

    def choose_row(self,event):
        pos=self.steps.canvasy(event.y)
        for name,y in self.row_y.items():
            if y<=pos<y+self.row_height[name]:
                if name in self.groups:
                    if name in self.expanded:self.expanded.remove(name)
                    else:self.expanded.add(name)
                self.pick(name)
                break

    def choose(self,name):
        if self.trace is None:return
        previous=self.selected
        self.selected=name
        phase=self.is_phase_map()
        available=phase or bool(self.trace.count(name))
        self.views['weights'].config(text=word('weights' if phase else 'diff_map'),
                                     state='normal' if available else 'disabled')
        if phase and name=='phase_strength' and name!=previous:
            self.view='weights'
        elif self.view=='weights' and (not available or previous!=name):
            self.view='split'
        self.update_legend()
        self.highlight()
        self.draw_steps()
        self.decision=details(self.trace,self.selected)
        self.explain()
        self.position.config(text='')
        if name in self.rows:
            i=self.rows.index(name)
            self.position.config(text=f'{i+1} / {len(self.rows)}')
            top=self.steps.canvasy(0)
            y=self.row_y[name]
            if y<top or y+self.row_height[name]>top+self.steps.winfo_height():
                self.steps.yview_moveto(max(y-58,0)/self.content_height)
        state=self.state(name)
        t=self.trace
        if self.view=='weights' and phase:
            info=word('weighted',f"{t.facts['phase_weighted']:,}")+'   ·   '+word('phase_result',f"{t.count('adaptive'):,}")
        elif state=='changed':
            share=f"{t.count(name)/max(1,t.facts['owned']):.1%}"
            info=f'{t.count(name):,} px   ·   '+tr('占本框 {0}',share)
            if t.later.get(name):info+='   ·   '+note('revisited',f'{t.later[name]:,}')
        else:
            info=word(state)
        prefix=note('step_number',t.order[name])+'   ·   ' if name in t.order else ''
        self.info.config(text=prefix+step_title(t,name,word)+'    '+info)
        self.comparison=None
        self.sliding=False
        self.status=word('notrun')
        if state=='off':
            gate,_,why=self.decision
            self.status=why.splitlines()[0]+'\n\n'+word('when')+'   '+gate
            if self.pin is not None:self.show_tab('rules')
        if self.view=='split':
            pair=t.pair(name)
            self.image=Image.fromarray(pair[0]) if pair is not None else None
            self.comparison=Image.fromarray(pair[1]) if pair is not None else None
        else:
            self.image=render(t,name,self.view)
        self.paint()
        self.describe(self.pin or self.hover)

    def reset(self):
        self.fit=True
        self.paint()

    def zoom(self,step,center=None):
        if self.image is None:return
        old=self.scale
        point=np.asarray(center or (self.canvas.winfo_width()/2,self.canvas.winfo_height()/2))
        self.scale=float(np.clip(old*(1.3 if step>0 else 1/1.3),.03,64.))
        self.pan=point-(point-self.pan)*self.scale/old
        self.fit=False
        self.paint()

    def paint(self):
        c=self.canvas
        c.delete('all')
        w,h=c.winfo_width(),c.winfo_height()
        if self.image is None:
            item=c.create_text(w/2,h/2,text=self.status,width=max(120,w-30),fill=MUTED,
                               font=(self.font,-14),justify='center')
            if c.bbox(item)[1]<4:
                c.itemconfigure(item,text=self.status.split('\n\n')[0])
            return
        iw,ih=self.image.size
        size=np.array([w,h])
        if self.fit:
            fit=min((w-18)/iw,(h-18)/ih,32.)
            self.scale=max(.001,float(int(fit) if fit>=1. else fit))
            self.pan=(size-np.array([iw,ih])*self.scale)/2
        self.scale_label.config(text=f'{self.scale:.0%}')
        # Crop first, so a large zoom never allocates a page-sized bitmap.
        extent=np.array([iw,ih])*self.scale
        pad=np.minimum(extent*.5,36.)
        self.pan=np.clip(self.pan,pad-extent,size-pad)
        self.pan=np.rint(self.pan)
        left,top=np.maximum(0,self.pan).astype(int)
        right,bottom=np.minimum(size,np.ceil(self.pan+extent)).astype(int)
        if right<=left or bottom<=top:return
        origin=(np.array([left,top])-self.pan)/self.scale
        dest=(np.array([right,bottom])-self.pan)/self.scale
        def crop(image):
            return image.transform((int(right-left),int(bottom-top)),Image.Transform.EXTENT,
                                   (*origin,*dest),Image.Resampling.NEAREST,fillcolor=FIELD)
        tile=crop(self.image)
        if self.comparison is not None:
            cut=int(round(np.clip(self.divider*w-left,0,tile.width)))
            if cut<tile.width:
                tile.paste(crop(self.comparison).crop((cut,0,tile.width,tile.height)),(cut,0))
        self.photo=ImageTk.PhotoImage(tile,master=self.win)
        c.create_image(int(left),int(top),anchor='nw',image=self.photo)
        if self.comparison is not None:
            x=round(w*self.divider)
            c.create_line(x,0,x,h,fill=MINT,width=2)
            c.create_rectangle(x-9,h/2-15,x+9,h/2+15,fill=MINT,outline=BG)
            c.create_text(x,h/2,text='↔',fill=BG,font=(self.font,-13,'bold'))
            for key,xx,anchor in [('pre',9,'nw'),('post',w-9,'ne')]:
                label=c.create_text(xx,7,text=word(key),fill=TEXT_FG,anchor=anchor,
                                    font=(self.font,-12,'bold'))
                a,b,d,e=c.bbox(label)
                c.create_rectangle(a-5,b-3,d+5,e+3,fill=BG,outline='')
                c.tag_raise(label)
        self.marker(self.pin or self.hover)

    def marker(self,point):
        c=self.canvas
        c.delete('point')
        if point is None:return
        x,y=self.pan+np.array(point)*self.scale
        mid=self.scale/2.
        half=max(mid,4.)
        for width,color in ((3,'#0d131c'),(1,'#ffd96a')):
            c.create_rectangle(x+mid-half,y+mid-half,x+mid+half,y+mid+half,
                               outline=color,width=width,tags='point')

    def pixel_at(self,e):
        if self.image is None:return None
        x,y=np.floor((np.array([e.x,e.y])+.5-self.pan)/self.scale).astype(int)
        if 0<=x<self.image.width and 0<=y<self.image.height:return int(x),int(y)

    def describe(self,point):
        t=self.trace
        self.history.config(state='normal')
        self.history.delete('1.0','end')
        self.update_hint()
        self.coord.config(text='')
        if point is not None and t is not None:
            x,y=point
            coord=f'X {x+t.left}    Y {y+t.top}'
            if self.view=='weights' and not self.is_phase_map():
                layer=t.layers.get(self.selected)
                values=layer.values(y*t.shape[1]+x) if layer else None
                delta=int(np.max(abs(np.int16(values[1])-np.int16(values[0])))) if values else 0
                coord+=f'   ·   Δ {delta}'
            if self.is_phase_map() and t.owned[y,x]:
                base,extra=t.phase_weights[:,y,x]
                coord+=f'   ·   {base+extra:.1%}'
                self.history.insert('end',word('phase_line' if t.facts.get('phase_verified') else 'weight_line',f'{base:.1%}',f'{extra:.1%}',f'{base+extra:.1%}')+'\n')
            self.coord.config(text=coord)
            a,b=t.original[y,x],t.image[y,x]
            items=list(t.pixel(x,y))
            summary=f'RGB   {_value(a)}  →  {_value(b)}'
            if items:
                summary+='   ·   '+note('step_total',len(items))
                if np.array_equal(a,b):summary+='   ·   '+note('same')
            self.history.insert('end',summary+'\n')
            if t.flat:
                import flat_verdict
                for line in flat_verdict.describe(t,x,y,word):
                    self.history.insert('end',line+'\n','last')
            if t.deferred is not None:
                for bit,key in ((1,'kept'),(2,'conflict')):
                    if t.deferred[y,x]&bit:self.history.insert('end',note(key)+'\n','last')
            if not items:
                message=note('lost') if t.replaced[y,x] else word('untouched') if t.owned[y,x] else word('other')
                self.history.insert('end',message)
            for i,(name,(a,b)) in enumerate(items):
                if i:self.history.insert('end','\n')
                selected=self.selected in (name,self.owner.get(name)) or (self.selected=='adaptive' and name in PHASE_WRITES)
                tags=('current',) if selected else ()
                links=('step','jump:'+name) if self.pin is not None else ()
                self.history.insert('end',f'{t.order[name]:02d}   {word(name)}',tags+links)
                self.history.insert('end',f'    {_value(a)} → {_value(b)}    ',tags)
                last=i==len(items)-1
                self.history.insert('end',note('last' if last else 'again'),'last' if last else 'later')
        else:
            self.history.insert('end',word('diff')+'    ·    '+word('hint'))
        self.history.yview_moveto(0.)
        if self.pin and self.selected in self.pixel_names:
            self.history.see(self.history.tag_ranges('jump:'+self.selected)[0])
        self.history.config(state='disabled')

    def motion(self,e):
        self.canvas.config(cursor='sb_h_double_arrow' if self.on_divider(e) else 'crosshair')
        if self.pin is not None:return
        point=self.pixel_at(e)
        if point!=self.hover:
            self.hover=point
            self.marker(point)
            self.describe(point)

    def on_divider(self,e):
        return self.comparison is not None and abs(e.x-self.divider*self.canvas.winfo_width())<=9

    def press(self,e):
        self.sliding=self.on_divider(e)
        if self.sliding:
            self.drag=None
            return
        self.drag=(np.array([e.x,e.y]),self.pan.copy())

    def move(self,e):
        if self.sliding:
            self.divider=float(np.clip(e.x/max(1,self.canvas.winfo_width()),.01,.99))
            self.paint()
            return
        if not self.drag or self.image is None:return
        shift=np.array([e.x,e.y])-self.drag[0]
        if max(abs(shift))>3:
            self.pan=self.drag[1]+shift
            self.fit=False
            self.paint()

    def release(self,e):
        if self.sliding:
            self.sliding=False
            return
        if self.drag and max(abs(np.array([e.x,e.y])-self.drag[0]))<=3:
            pt=self.pixel_at(e)
            self.lock(None if pt==self.pin else pt,pt)
        self.drag=None

    def lock(self,point,hover=None):
        self.pin=point
        self.hover=hover
        self.pixel_names=self.trace.pixel_steps(point) if self.trace else []
        self.unpin.config(state='normal' if point is not None else 'disabled')
        self.filters['point'].config(state='normal' if self.pixel_names else 'disabled')
        self.show_tab('values' if point is not None else 'rules')
        if self.filter=='point':
            self.set_filter('point' if self.pixel_names else 'all')
        else:
            self.draw_steps()
        self.marker(point or hover)
        self.describe(point or hover)
