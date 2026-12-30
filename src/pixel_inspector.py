"""Non-modal pixel inspector for a color or B&W halftone box."""
import queue
import threading
import tkinter as tk

import numpy as np
from PIL import Image, ImageTk

import bookmode
import pixel_trace
import surfaces
from ui_locale import tr


from halftone_pipeline import GROUPS, OWNER, PHASE_WRITES
from halftone_steps import MODULES, word, status, details

BG, PANEL, FIELD, LINE = '#10171f', '#192430', '#0b121a', '#314252'
TEXT_FG, MUTED, MINT = '#edf3fa', '#abbccd', '#7ae1cd'
UP, DOWN, CHROMA = '#18d6c5','#ff9058','#c397ff'
PHASE_STEPS = ('phase_strength','adaptive')
HEAT = ((16,30,49),(24,214,197),(255,194,77))


def supported(ed):
    if not ed.im or not ed.valid():
        return False
    r=ed.regions[ed.sel]
    return r.color_page or (bookmode.requested(r,ed.block_type) in ('edge','uniform')
            and surfaces.requested(r,ed.surface)==surfaces.GRID)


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
        w.geometry(f'{min(1120,w.winfo_screenwidth()-40)}x{min(764,w.winfo_screenheight()-88)}')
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
        left=tk.Frame(body,bg=PANEL,width=290)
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
        self.info=self.label(right,'',13,TEXT_FG,True,anchor='w')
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
        for button in self.tabs.values():button.config(pady=3)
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
        self.scroll_text=scroll_text
        self.show_tab('rules')
        self.history.tag_configure('current',foreground=MINT)
        self.note=self.label(bottom,word('guide'),12,anchor='w')
        self.note.pack(fill='x',pady=(5,0))
        self.canvas=c=tk.Canvas(right,bg=FIELD,highlightthickness=0,bd=0,width=10,height=10,cursor='crosshair')
        c.pack(fill='both',expand=True)
        c.bind('<Configure>',lambda e:self.paint())
        c.bind('<MouseWheel>',lambda e:self.zoom(1 if e.delta>0 else -1,(e.x,e.y)))
        c.bind('<Motion>',self.motion)
        c.bind('<Button-1>',self.press)
        c.bind('<B1-Motion>',self.move)
        c.bind('<ButtonRelease-1>',self.release)
        self.highlight()
        self.poll()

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
        if self.job is None and self.ready and not (e.busy or e.drag or e.tuning or e.slider_start is not None):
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
                                       surface=surface,pipeline=pipeline)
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
        kind=tr('彩色') if trace.color else tr('有边缘' if trace.edged else '无边缘')
        self.layouts['stage_view'].config(text=word('rgb_stages' if trace.color else 'stage_view'))
        self.meta.config(text=f"{kind}    ·    {period}    ·    {alpha}    ·    "+
                         word('total',f"{trace.count('final'):,}"))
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
            self.selected=self.owner.get(self.selected,self.selected)
        elif (self.selected in self.groups or self.selected=='adaptive') and self.trace is not None:
            ran=self.trace.ran[self.selected]
            self.selected=next((k for k in ran if self.trace.count(k)),ran[0] if ran else 'final')
        self.tip.config(text=word('stage_tip' if key=='stage_view' else 'unique'))
        self.set_filter(self.filter)

    def is_phase_map(self):
        return (self.selected in PHASE_STEPS and self.trace is not None
                and self.trace.phase_weights is not None)

    def set_filter(self,key):
        self.filter=key
        self.highlight()
        self.steps.yview_moveto(0.)
        self.draw_steps()
        self.choose(self.selected if self.selected in self.rows else 'final')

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

    def explain(self):
        text=self.explanation
        text.config(state='normal')
        text.delete('1.0','end')
        if self.trace:
            data=details(self.trace,self.selected)
            for i,(key,line) in enumerate(zip(('why','when','how'),(data[2],data[0],data[1]))):
                if i:text.insert('end','\n')
                text.insert('end',word(key)+'   ','tag')
                text.insert('end',line)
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
        if t is None:return
        w=c.winfo_width()
        self.final_btn.config(text=word('final')+f"    {t.count('final'):,} px",
                              bg='#244449' if self.selected=='final' else LINE,fg=MINT)
        def visible(k):
            if self.filter=='changed':return bool(t.count(k))
            if self.filter=='ran':return bool(t.ran[k]) if k in t.ran else k in t.history
            return True
        if self.layout=='timeline':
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
        total=max(1,int(t.owned.sum()))
        y=0
        for k in order:
            self.rows.append(k)
            self.row_y[k]=y
            selected=k==self.selected
            state=self.state(k)
            color={'changed':MINT,'analysis':'#8abaff','still':MUTED,'off':'#8192a5'}[state]
            header=k in self.groups
            indent=36 if self.layout=='stage_view' and not header else 24
            c.create_rectangle(0,y,w,y+33,fill='#244449' if selected else '#1d2e3b' if header else FIELD,outline='')
            if selected:c.create_rectangle(0,y,3,y+33,fill=MINT,outline='')
            layer=t.layers.get(k)
            hit=self.pin and layer and layer.values(self.pin[1]*t.shape[1]+self.pin[0]) is not None
            if header:
                pts=(8,y+13,18,y+13,13,y+19) if k in self.expanded else (10,y+11,16,y+16,10,y+21)
                c.create_polygon(*pts,fill='#ffd96a' if hit else MINT)
            elif hit:
                c.create_polygon(indent-10,y+10,indent-4,y+16,indent-10,y+22,indent-16,y+16,fill='#ffd96a')
            else:
                c.create_oval(indent-13,y+14,indent-7,y+20,fill=color if state in ('changed','analysis') else '',outline=color)
            label=word(k)
            if header:label=f'{list(self.groups).index(k)+1:02d}  '+label
            c.create_text(indent,y+16,text=label,anchor='w',fill=TEXT_FG if state!='off' else color,
                          font=(self.font,-12,'bold' if selected or header else 'normal'))
            value=f'{t.count(k):,}' if state=='changed' else word(state)
            c.create_text(w-10,y+16,text=value,anchor='e',fill=color,font=(self.font,-12))
            if state=='changed' and t.count(k):
                c.create_rectangle(24,y+30,24+max(2,(w-35)*t.count(k)/total),y+32,fill='#418477',outline='')
            y+=33
        self.content_height=y
        c.config(scrollregion=(0,0,w,y))

    def choose_row(self,event):
        pos=self.steps.canvasy(event.y)
        for name,y in self.row_y.items():
            if y<=pos<y+33:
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
        self.explain()
        self.position.config(text='')
        if name in self.rows:
            i=self.rows.index(name)
            self.position.config(text=f'{i+1} / {len(self.rows)}')
            top=self.steps.canvasy(0)
            y=self.row_y[name]
            if y<top or y+33>top+self.steps.winfo_height():
                self.steps.yview_moveto(max(y-58,0)/self.content_height)
        state=self.state(name)
        t=self.trace
        if self.view=='weights' and phase:
            info=word('weighted',f"{t.facts['phase_weighted']:,}")+'   ·   '+word('phase_result',f"{t.count('adaptive'):,}")
        elif state=='changed':
            share=f'{t.count(name)/max(1,int(t.owned.sum())):.1%}'
            info=f'{t.count(name):,} px   ·   '+tr('占本框 {0}',share)
        else:
            info=word(state)
        self.info.config(text=word(name)+'    '+info)
        self.comparison=None
        self.sliding=False
        self.status=word('notrun')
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
            c.create_text(w/2,h/2,text=self.status,width=max(120,w-30),fill=MUTED,
                          font=(self.font,-14),justify='center')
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
        self.note.config(text=word('delta_tip') if self.view=='weights' and not self.is_phase_map() else
                         word('pin') if self.pin is not None else
                         word('slide') if self.comparison is not None else word('guide'))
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
            self.history.insert('end',f'RGB   {_value(a)}  →  {_value(b)}\n')
            items=list(t.pixel(x,y))
            if not items:
                self.history.insert('end',word('untouched') if t.owned[y,x] else word('other'))
            for i,(name,(a,b)) in enumerate(items):
                if i:self.history.insert('end','    ·    ')
                self.history.insert('end',f'{word(name)}  {_value(a)} → {_value(b)}',
                                    'current' if self.selected in (name,self.owner.get(name)) or (self.selected=='adaptive' and name in PHASE_WRITES) else '')
        else:
            self.history.insert('end',word('diff')+'    ·    '+word('hint'))
        self.history.yview_moveto(0.)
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
            self.pin=None if pt==self.pin else pt
            self.show_tab('values' if self.pin else 'rules')
            self.hover=pt
            self.draw_steps()
            self.marker(pt)
            self.describe(pt)
        self.drag=None
