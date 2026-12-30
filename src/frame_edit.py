"""同一个选区的内框为旋转矩形或自定义多边形，外框是允许写回的轮廓。"""
from ui_locale import tr
from dataclasses import replace
import math
import tkinter as tk
import numpy as np
import polyshape as poly

CORNERS=((-1,-1),(1,-1),(1,1),(-1,1))
SIDES=((0,-1),(1,0),(0,1),(-1,0))
KEYS={'g':'both','i':'inner','o':'outer'}
COLORS={'both':'#e2ebf6','inner':'#57e8bd','outer':'#ffe370'}
HELP={
    'both':tr('整体移动、旋转。拖白点调整外框，双击边线加点。I 切内框，O 切外框。'),
    'inner':tr('双击绿色虚线加点，拖方点改形，右键删点。拖中间移动，黄色外框保持原位。'),
    'outer':tr('黄色实线限制修复范围。拖动顶点改形，双击边线加点，右键点顶点删除。绿色内框保持原位。')
}

def inner(r):
    return r.inner_vertices or tuple(tuple(r.point(a,b)) for a,b in CORNERS)

def points(r,target):
    return inner(r) if target=='inner' else r.outline()

def span(r):
    q=np.asarray(r.outline()+inner(r))
    return q.min(0),q.max(0)

def duplicate(r,regions,size):
    """按原框方向优先排在长边旁，保留内外框的相对位置。"""
    axes=np.asarray(r.axes())
    def bounds(box):
        points=np.asarray(box.outline()+inner(box))@axes.T
        return points.min(0),points.max(0)

    lo,hi=bounds(r)
    occupied=[bounds(box) for box in regions]
    low,high=span(r)
    # 原框可能贴着画布边缘，允许向内移，但不能把已有轮廓推出去更多。
    minimum=np.minimum(0.,-low)
    maximum=np.maximum(0.,size-high)
    best=None
    least_overlap=float('inf')
    for i in np.argsort(hi-lo):
        for sign in (1,-1):
            delta=sign*axes[i]*(hi[i]-lo[i]+3.)
            shift=np.clip(delta,minimum,maximum)
            center=np.clip(r.center()+shift,0.,size)
            offset=axes@(center-r.center())
            if np.linalg.norm(offset)<1e-6:continue
            overlap=sum(np.prod(np.maximum(0.,np.minimum(hi+offset,b)-np.maximum(lo+offset,a)))
                        for a,b in occupied)
            if overlap>=least_overlap:continue
            # adjust 清除旧位置的自动测光与检测分数，保留手动不透明度。
            candidate=replace(r,origin='manual').adjust(x=float(center[0]),y=float(center[1]))
            if not usable(candidate,size):continue
            if overlap==0:return candidate
            best,least_overlap=candidate,overlap
    return best

def pivot(r,target):
    if target!='outer' or not r.vertices:return r.center()
    # 面积重心不会因在直边上加点而改变。
    q=np.asarray(r.vertices)
    a=q-q[0]
    b=np.roll(a,-1,axis=0)
    cross=a[:,0]*b[:,1]-a[:,1]*b[:,0]
    return q[0]+(cross[:,None]*(a+b)).sum(0)/(3.*cross.sum()) if abs(cross.sum())>1e-7 else q.mean(0)

def plain(r):
    return replace(r,vertices=(),independent=False)

def anchor(old,current):
    """修改内框时把原外框固化为顶点，避免随宽度、角度或位置改变。"""
    return replace(current.reshape(old.outline()),independent=True)

def inner_shape(r,q):
    pts=tuple((float(x),float(y)) for x,y in q)
    return replace(r.reshape(r.outline()),inner_vertices=pts,independent=True)

def reset_outer(r):
    if not r.inner_vertices:return replace(r,vertices=(),independent=False)
    axes=np.asarray(r.axes())
    q=(np.asarray(r.inner_vertices)-r.center())@axes.T
    lo,hi=q.min(0)-r.margin,q.max(0)+r.margin
    box=np.asarray([[lo[0],lo[1]],[hi[0],lo[1]],[hi[0],hi[1]],[lo[0],hi[1]]])
    return r.reshape(box@axes+r.center())

def contour(r,q,target):
    if target=='inner':return inner_shape(r,q)
    return replace(r.reshape(q),independent=(target=='outer' or r.independent))

def turn(r,angle,target):
    if target=='outer':
        pivot_xy=pivot(r,target)
        c,s=math.cos(math.radians(angle)),math.sin(math.radians(angle))
        q=(np.asarray(r.outline())-pivot_xy)@np.array([[c,s],[-s,c]])+pivot_xy
        return contour(r,q,target)
    new_angle=(r.angle+angle+180)%360-180
    if target=='inner':return anchor(r,plain(r).adjust(angle=new_angle))
    return r.adjust(angle=new_angle)

def move(r,delta,size,target):
    if r.inner_vertices and target!='outer':
        # 纯平移时使用实际轮廓，避免过时的矩形把选框挡在画布边缘。
        q=np.asarray(inner(r) if target=='inner' else inner(r)+r.outline())
        low,high=q.min(0),q.max(0)
        shift=np.clip(delta,np.minimum(0.,-low),np.maximum(0.,size-high))
        center=np.clip(r.center()+shift,0,size)
        new=r.adjust(x=float(center[0]),y=float(center[1]))
        return anchor(r,new) if target=='inner' else new
    if target=='inner':
        core=replace(plain(r),margin=0.)
        new=core.move(r.center()+delta,size)
        return anchor(r,replace(new,margin=r.margin))
    if target=='outer':
        low,high=r.span()
        shift=np.clip(delta,np.minimum(0.,-low),np.maximum(0.,size-high))
        return contour(r,np.asarray(r.outline())+shift,target)
    return r.move(r.center()+delta,size)

def resize(r,op,j,delta,size,target):
    if (target=='inner' and not r.inner_vertices) or (target=='both' and op=='edge' and not r.vertices):
        a,b=(CORNERS if op=='vertex' else SIDES)[j]
        new=plain(r).resize(a,b,r.point(a,b)+delta)
        return anchor(r,new) if target=='inner' else new
    q=np.asarray(points(r,target),dtype=float)
    ids=[j] if op=='vertex' else [j,(j+1)%len(q)]
    if op=='edge' and target in ('inner','outer'):
        unit=q[ids[1]]-q[j]
        delta=delta-unit*((unit@delta)/(unit@unit))
    q[ids]=np.clip(q[ids]+delta,np.minimum(0.,q[ids]),np.maximum(size,q[ids]))
    return contour(r,q,target)

def valid(r,size):
    if not (0<=r.x<=size[0] and 0<=r.y<=size[1] and
            1<=min(r.w,r.h) and max(r.w,r.h)<=math.hypot(*size)+1):return False
    if r.inner_vertices and (not r.vertices or not r.independent or
            np.max(np.abs(r.inner_vertices))>4*max(size)+16 or not poly.valid(r.inner_vertices)):return False
    q=r.outline()
    return np.max(np.abs(q))<=4*max(size)+16 and poly.valid(q)

def usable(r,size):
    return (valid(r,size) and poly.usable(r.outline(),size) and
            (not r.inner_vertices or poly.usable(r.inner_vertices,size)))

def within(r,p,target):
    if target=='inner':
        if r.inner_vertices:return poly.contains(r.inner_vertices,*p)
        a,b=np.abs(r.local(p))
        return a<=r.w/2 and b<=r.h/2
    return r.inside(p)

class FrameEdit:
    def frame_toolbar(self,parent,font):
        self.target='both'
        self.targets={}
        bar=tk.Frame(parent,bg='#101820')
        bar.pack(fill='x',padx=11,pady=(0,6))
        for key,text in [('both',tr('整体  G')),('inner',tr('内框  I')),('outer',tr('外框  O'))]:
            b=tk.Button(bar,command=lambda name=key:self.select_target(name),text=text,relief='flat',
                        font=(font,-13,'bold'),padx=2,pady=4,takefocus=1,cursor='hand2',bd=0,
                        highlightthickness=0,activebackground=COLORS[key],activeforeground='#102024')
            b.pack(side='left',expand=True,fill='x',padx=2,pady=2)
            self.targets[key]=b

    def sync_targets(self):
        enabled=self.im is not None and not self.busy and self.mode!='original' and not self.draw
        for key,b in self.targets.items():
            active=key==self.target
            color=COLORS[key]
            b.config(state='normal' if enabled else 'disabled',bg=color if active else '#253443',
                    fg='#14222c' if active else color,disabledforeground='#344859' if active else '#8091a2')

    def select_target(self,target):
        if self.busy or self.draw or self.drag or not self.im or self.mode=='original':return
        self.target=target
        if self.mode!='edit':self.switch('edit')
        else:
            self.controls()
            self.describe()
            self.overlay()
        self.canvas.focus_set()
        self.msg(HELP[target])

    def guide(self,r,invalid):
        c=self.canvas
        xy=self.screen(np.asarray(inner(r)))
        color='#ff657c' if invalid and self.target=='inner' else '#24d49c'
        width=2 if self.target=='inner' else 1
        # 实线和虚线重叠时也保留断续的绿色标记。
        for shade,thickness in (('#082a2a',width+2),(color,width)):
            c.create_polygon(*xy.ravel(),fill='',outline=shade,width=thickness,dash=(5,4),
                             tags=('mark','inner_guide'))
        return xy

    def layer_readout(self,r,screen=''):
        if self.target=='inner':
            if r.inner_vertices:
                w,h=np.ptp(np.asarray(r.inner_vertices),axis=0)
                return tr('内框 · {0} 个顶点   {1}°\n包围范围 {2} × {3} px', f'{len(r.inner_vertices)}', f'{r.angle:+.2f}', f'{w:.1f}', f'{h:.1f}')
            return tr('内框 · 色块边界   {0}°\n{1} × {2} px', f'{r.angle:+.2f}', f'{r.w:.1f}', f'{r.h:.1f}')
        if self.target=='outer':
            q=r.outline()
            w,h=r.span()[1]-r.span()[0]
            return tr('外框 · {0} 个顶点\n包围范围 {1} × {2} px', f'{len(q)}', f'{w:.1f}', f'{h:.1f}')
        if r.inner_vertices:return tr('整体 · {0}\n内框 {1} 点    外框 {2} 点', f'{screen}', f'{len(inner(r))}', f'{len(r.outline())}')
        return tr('整体 · {0} 个顶点   {1}\n内框 {2} × {3}   {4}°', f'{len(r.outline())}', f'{screen}', f'{r.w:.1f}', f'{r.h:.1f}', f'{r.angle:+.2f}')

