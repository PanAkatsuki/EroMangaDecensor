"""Use one transform for both canvases, box handles and the preview overlay."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageTk
import frame_edit as frames
from ui_locale import tr
from .theme import BG, FONT, GOLD, INK, MINT, MUTED, WARN


class Viewport:
    def comparing(self):
        return self.mode=='fixed' and self.compare

    def dual(self):
        return self.mode=='edit' or self.comparing()

    def layout(self):
        if self._layout==self.dual():return
        self._layout=self.dual()
        if self._layout:
            self.panes[0].grid(row=0,column=0,sticky='nsew',columnspan=1,padx=(0,3))
            self.panes[1].grid(row=0,column=1,sticky='nsew',padx=(3,0))
        else:
            self.panes[1].grid_remove()
            self.panes[0].grid(row=0,column=0,sticky='nsew',columnspan=2,padx=0)

    def size(self):
        w=self.stage.winfo_width()
        if self.dual():w=w//2-3
        return np.array([max(1,w),max(1,self.stage.winfo_height()-32)],float)

    def configure(self,_event):
        if self._resize_id:self.root.after_cancel(self._resize_id)
        def resize():
            self._resize_id=None
            if self.im is None:self.refresh()
            elif self._view_size!=tuple(self.size()):
                # 标注状态栏可能使画布高度微调。保留局部放大位置，避免刚定位就跳回整页。
                if self._view_size and self.valid():
                    before=np.asarray(self._view_size)
                    fit_zoom=min((before-12).clip(1)/np.asarray(self.im.size))
                    if self.zoom>fit_zoom+.001 and min(before)>1:
                        self.origin=self.origin+(self.size()-before)*.5
                        self.refresh()
                        return
                self.fit()
        self._resize_id=self.root.after_idle(resize)

    def fit(self,r=None):
        if not self.im:return
        room=self.size()
        if r is None:
            self.zoom=min((room-12).clip(1)/np.asarray(self.im.size))
            center=np.array(self.im.size)/2
        else:
            low,high=frames.span(r)
            self.zoom=min(16.,min(room/(high-low+max(34.,max(high-low)*.46))))
            center=(high+low)/2
        self.origin=room/2-self.zoom*center
        self.refresh()

    def actual_size(self):
        if self.im:self.magnify(1./self.zoom)

    def magnify(self,factor,e=None):
        if not self.im or self.drag or self.busy:return
        anchor=self.size()/2 if e is None else np.array([e.x,e.y])
        p=(anchor-self.origin)/self.zoom
        self.zoom=float(np.clip(self.zoom*factor,min(.04,min(self.size()/self.im.size)/2),24.))
        self.origin=anchor-self.zoom*p
        self.refresh()

    def screen(self,p):
        return self.origin+self.zoom*p

    def image_xy(self,e):
        return (np.array([e.x,e.y])-self.origin)/self.zoom

    def paint(self,c,pic):
        # 仅缩放显示副本。两栏始终共享同一变换，左右画布分别裁切。
        w,h=map(int,self.size())
        left,top=self.origin
        z=self.zoom
        if z<.8 and pic.width*pic.height*z*z<max(w*h*3,2500000):
            size=(max(1,round(pic.width*z)),max(1,round(pic.height*z)))
            tile=pic.resize(size,Image.Resampling.LANCZOS)
            dx,dy=round(left),round(top)
        else:
            tile=pic.transform((w,h),Image.Transform.AFFINE,(1/z,0,-left/z,0,1/z,-top/z),
                    Image.Resampling.NEAREST if z>2 else Image.Resampling.BILINEAR,fillcolor='#0b1118')
            dx=dy=0
        c.delete('all')
        c.photo=ImageTk.PhotoImage(tile,master=c)
        c.create_image(dx,dy,anchor='nw',image=c.photo)

    def draw_right(self):
        if not self.dual() or not self.im:return
        result=self.results.get(self.regions)
        current=result[0] if result else self.last_result if self.regions else None
        title,note,color=tr('修复预览'),tr('已同步'),MINT
        if self.temp and self.mode=='edit':
            self.method_label.pack_forget()
            title,note,current,color=tr('原图'),tr('松开空格恢复预览'),self.im,INK
        elif not self.regions:note,color=tr('等待选框'),MUTED
        elif not result:
            if self.live_error==self.regions:
                note,current,color=tr('预览失败'),None,WARN
            else:note,color=tr('更新中…'),GOLD
        if not (self.temp and self.mode=='edit'):
            if not self.method_label.winfo_manager():
                self.method_label.pack(side='left',padx=7,before=self.notes[1])
            self.method_label.configure(text=self.current_preview_label())
        self.titles[1].configure(text=title)
        if result and note==tr('已同步'):
            corrected=sum(bool(info.get('chroma_pixels')) for info in result[1])
            if corrected:
                free=(self.right_canvas.winfo_width()-self.titles[1].winfo_reqwidth()
                      -self.method_label.winfo_reqwidth()-43)
                note=tr('校色')
                for label in (tr('已同步 · 色度校准 {0} 框', f'{corrected}'),tr('色度校准 {0} 框', f'{corrected}'),tr('校色 {0}', f'{corrected}')):
                    width=self.notes[1].tk.call('font','measure',self.notes[1]['font'],label)
                    if int(width)+6<=free:
                        note=label
                        break
        self.notes[1].configure(text=note,fg=color)
        self.paint(self.right_canvas,current if current is not None else self.im)

    def blank(self):
        w,h=self.size()
        for i,c in enumerate((self.canvas,self.right_canvas)):
            c.delete('all')
            c.photo=None
            self.notes[i].configure(text='')
            x,y=w/2,h/2-26
            ink=MINT if not i else '#7390a4'
            if i==0:
                c.create_rectangle(x-26,y-21,x+26,y+21,outline=ink,width=2,tags='open')
                c.create_line(x-9,y,x+9,y,fill=ink,width=2,tags='open')
                c.create_line(x,y-9,x,y+9,fill=ink,width=2,tags='open')
            else:
                for shift in (0,8):
                    c.create_rectangle(x-26+shift,y-22+shift,x+18+shift,y+13+shift,outline=ink,width=2,fill='#0b1118')
                c.create_line(x-10,y+5,x-3,y+12,x+15,y-4,fill=ink,width=2)
            recent=self.recent_book
            headline=tr('打开漫画') if not i else tr('继续上次') if recent else tr('打开单页')
            hint=tr('Ctrl + L   ·   选择原图文件夹') if not i else tr('Ctrl + O   ·   选择一张原图')
            if i and recent:
                label=Path(recent['folder']).name
                hint=(label[:17]+'…' if len(label)>18 else label)+'  ·  '+Path(recent['cursor'] or tr('首页')).name
            c.create_text(x,y+54,text=headline,font=(FONT,-18,'bold'),fill=INK,tags='open')
            c.create_text(x,y+88,text=hint,font=(FONT,-13),fill=MUTED,tags='open',width=max(150,w-30),justify='center')
            action=self.open_book if not i else self.continue_book if recent else self.open
            c.tag_bind('open','<Button-1>',lambda e,f=action:self.root.after_idle(f))
            c.tag_bind('open','<Enter>',lambda e,cv=c:cv.configure(cursor='hand2'))
            c.tag_bind('open','<Leave>',lambda e,cv=c:cv.configure(cursor='arrow'))

    def refresh(self):
        self.layout()
        self.labels=[]
        self._view_size=tuple(self.size())
        if self.im is None:
            self.blank()
            return
        title,note,pic=tr('编辑框'),tr('N 手绘'),self.im
        if self.comparing():
            title=tr('原图')
            note=tr('对比模式')
        elif self.mode=='original' or self.temp:
            title,note=tr('原图'),''
        elif self.mode=='fixed':
            title,note=tr('修复预览 · ')+self.current_preview_label(),tr('按住空格查看原图')
            if self.regions in self.results:pic=self.results[self.regions][0]
            elif self.last_result is not None:pic=self.last_result
        elif self.regions:
            note=tr('{0} 个选区', f'{len(self.regions)}')
        self.titles[0].config(text=title)
        self.notes[0].config(text=note)
        self.paint(self.canvas,pic)
        self.overlay()
        self.draw_right()
        self.scale_info.config(text=f'{self.im.width} × {self.im.height} px     {100*self.zoom:.0f}%')


    def rotation_handle(self,r):
        # 从轮廓最外侧的支撑点沿法线伸出，避免把手挡在凹口中。
        q=self.screen(np.asarray(frames.points(r,self.target)))
        u,v=r.axes()
        for direction in (-v,v,u,-u):
            depth=q@direction
            base=q[depth>=depth.max()-.1].mean(0)
            pt=base+direction*29.
            if np.all(pt>=9) and np.all(pt<self.size()-9):break
        return base,pt

    def overlay(self):
        c=self.canvas
        c.delete('mark')
        self.labels=[]
        if not self.im or self.temp or self.mode!='edit':return
        active=None
        picked=set(self.selected_indices()) if not self.draw else set()
        moving=self.drag.get('moves',{}) if self.drag else {}
        sw,sh=self.size()
        for i,r in enumerate(self.regions):
            current=i==self.sel and not self.draw
            r=moving.get(i,r)
            if current and self.drag and self.drag.get('candidate') is not None:
                r=self.drag['candidate']
            pts=self.screen(np.asarray(r.outline()))
            if not current and ((pts.max(0)<0).any() or (pts.min(0)>self.size()).any()):continue
            col=GOLD if current else (WARN if r.score is not None and r.score<.8 else MINT)
            if i in picked and not current:col='#70bfff'
            if current and self.target!='inner' and self.drag and self.drag.get('invalid'):col='#ff657c'
            thin=min(r.h,r.w)*self.zoom<22
            for ink,line in (('#08131e',2 if thin else 4),(col,1 if thin else 2)):
                c.create_polygon(*pts.ravel(),outline=ink,width=line,fill='',tags='mark')
            x,y=pts[np.argmax(pts[:,0]-.28*pts[:,1])]
            x=np.clip(x+24 if x+41<sw else pts[:,0].min()-24,16,sw-16)
            y=np.clip(y-10,11,sh-11)
            for _,x0,y0 in self.labels:
                if abs(x-x0)<32 and abs(y-y0)<22:y=y0+23 if y0+35<sh else y0-23
            c.create_rectangle(x-14,y-10,x+14,y+10,fill=BG,outline=col,tags='mark')
            c.create_text(x,y,text=f'{i+1:02d}',fill=col,font=(FONT,9,'bold'),tags='mark')
            self.labels.append((i,x,y))
            if current:active=r,pts,col
        if active is not None:
            selected,pts,col=active
            guide=self.guide(selected,bool(self.drag and self.drag.get('invalid')))
            if self.target=='inner':
                pts=guide
                col=frames.COLORS['inner']
            base,p=self.rotation_handle(selected)
            c.create_line(*base,*p,fill='#15202b',width=3,tags='mark')
            c.create_line(*base,*p,fill=col,width=1,tags='mark')
            c.create_oval(p[0]-7,p[1]-7,p[0]+7,p[1]+7,fill=col,outline=BG,width=2,tags='mark')
            radius=3 if min(selected.h,selected.w)*self.zoom<22 else 4
            for x,y in pts:
                c.create_rectangle(x-radius,y-radius,x+radius,y+radius,fill=(col if self.target!='both' else INK),outline=BG,width=1,tags=('mark','corner'))
        if self.drag and self.drag['op']=='new':
            r=self.drag.get('candidate')
            if r:
                pts=self.screen(np.asarray(r.outline()))
                c.create_polygon(*pts.ravel(),fill='',outline=GOLD,width=2,tags='mark')
                self.guide(r,bool(self.drag.get('invalid')))
