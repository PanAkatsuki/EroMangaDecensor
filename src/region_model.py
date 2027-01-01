"""Box geometry, annotations and their historical reader. No UI dependencies."""
from __future__ import annotations
from dataclasses import dataclass, replace
from pathlib import Path
import json
import math

import numpy as np
import algorithms
import app_info as product
import bookmode
from modes import METHODS
import polyshape as poly
import surfaces
from ui_locale import tr

@dataclass(frozen=True)
class Region:
    x:float
    y:float
    w:float
    h:float
    angle:float=0.
    estimate:float|None=None
    override:float|None=None
    score:float|None=None
    origin:str='manual'
    fine:bool=True
    edge_strength:int=100
    vertices:tuple=()
    margin:float=poly.MARGIN
    previous_margin:float|None=None
    blend_strength:int=100
    line_strength:int=100
    method:str="local"
    independent:bool=False
    inner_vertices:tuple=()
    surface_override:str|None=None
    block_type_override:str|None=None
    book_color:bool=False
    color_override:bool|None=None

    @property
    def color_page(self):
        return self.book_color if self.color_override is None else self.color_override

    def outline(self):
        if self.vertices:return self.vertices
        u,v=self.axes()
        a,b=u*(self.w/2+self.margin),v*(self.h/2+self.margin)
        c=self.center()
        return tuple(tuple(map(float,p)) for p in (c-a-b,c+a-b,c+a+b,c-a+b))

    def reshape(self,points):
        return replace(self,vertices=tuple((float(x),float(y)) for x,y in points))

    def span(self):
        q=np.asarray(self.outline())
        return q.min(0),q.max(0)


    @classmethod
    def detected(cls,b):
        c,u,v,w,h,score,alpha,_=b
        return cls(float(c[0]),float(c[1]),float(w),float(h),math.degrees(math.atan2(u[1],u[0])),
                   float(alpha),None,float(score),'detected')

    def axes(self):
        a=math.radians(self.angle)
        c,s=math.cos(a),math.sin(a)
        return np.array([c,s]),np.array([-s,c])

    def extent(self):
        u,v=self.axes()
        return (.5*self.w)*abs(u)+(.5*self.h)*abs(v)

    def center(self):
        return np.array([self.x,self.y],float)

    def box(self):
        u,v=self.axes()
        return (self.center(),u,v,self.w,self.h,self.score,self.override if self.override is not None else self.estimate,None)

    def rect(self):
        u,v=self.axes()
        p=self.center()-.5*(self.w*u+self.h*v)
        return (float(p[0]),float(p[1]),self.angle,self.w,self.h)

    def point(self,s,t):
        u,v=self.axes()
        return self.center()+.5*(s*self.w*u+t*self.h*v)

    def local(self,p):
        d=p-self.center()
        return np.array([d@a for a in self.axes()])

    def inside(self,p,slop=0):
        if self.vertices:
            return poly.contains(self.vertices,*p) or (slop>0 and any(
                math.dist(p,poly.project(p,a,b))<=slop for a,b in poly.edges(self.vertices)))
        a,b=abs(self.local(p))
        return a<=self.w/2+self.margin+slop and b<=self.h/2+self.margin+slop

    def move(self,center,size):
        # 保留已经在画布外的部分，移动时不让边缘处的选区突然跳动。
        low,high=self.span()
        shift=np.clip(center-self.center(),np.minimum(0.,-low),np.maximum(0.,size-high))
        c=np.clip(self.center()+shift,0.,size)
        return self.adjust(x=float(c[0]),y=float(c[1]))

    def adjust(self,**kw):
        r=replace(self,estimate=None,score=None,origin='edited' if self.origin!='manual' else 'manual',**kw)
        if self.vertices or self.inner_vertices:
            a=math.radians(r.angle-self.angle)
            c,s=math.cos(a),math.sin(a)
            def transform(points):
                if not points:return ()
                q=(np.asarray(points)-self.center())@np.array([[c,s],[-s,c]])+r.center()
                return tuple((float(x),float(y)) for x,y in q)
            r=replace(r,vertices=transform(self.vertices),inner_vertices=transform(self.inner_vertices))
        return r

    def resize(self,s,t,p):
        # 固定与把手相对的边或角，用矩形自己的坐标轴运算。
        anchor=self.point(-s,-t)
        u,v=self.axes()
        vec=p-anchor
        w=max(3.,float(s*(vec@u))) if s else self.w
        h=max(3.,float(t*(vec@v))) if t else self.h
        c=anchor+.5*(s*w*u+t*h*v)
        return self.adjust(x=float(c[0]),y=float(c[1]),w=w,h=h)

    def json(self,k,info):
        return {'id':k,'source':self.origin,'score':self.score,'center_xy':[self.x,self.y],
                'length_px':self.w,'width_px':self.h,'angle_deg_clockwise':self.angle,
                'shape':'polygon' if self.vertices else 'rectangle','independent_frames':self.independent,
                'inner_vertices_xy':self.inner_vertices,'corners_xy':self.outline(),'vertices_xy':self.vertices,'margin_px':self.margin,
                'previous_margin_px':self.previous_margin,'detail_level':self.blend_strength,'line_level':self.line_strength,'recovery_method':self.method,
                'rect_xy_angle_length_width':self.rect(),'opacity_estimate':self.estimate,
                'surface_override':self.surface_override,'block_type_override':self.block_type_override,
                'color_override':self.color_override,'color_page':self.color_page,'opacity_override':self.override,'fine_enabled':self.fine,'edge_strength':self.edge_strength,**info}


def book_default(im,regions):
    return regions[0].book_color if regions else bool(im and im.info.get('md_book_color',False))


def load_marks(path,size):
    return decode_marks(json.loads(Path(path).read_text(encoding='utf-8-sig')),size)


def decode_marks(doc,size,key='detections'):
    if tuple(doc.get('image_size_wh',()))!=tuple(size):
        raise ValueError(tr('标注与当前原图尺寸不一致。'))
    items=[]
    for a in doc[key]:
        x,y=map(float,a['center_xy'])
        w,h,angle=float(a['length_px']),float(a['width_px']),float(a['angle_deg_clockwise'])
        est,override,score=a.get('opacity_estimate'),a.get('opacity_override'),a.get('score')
        if not (np.isfinite([x,y,w,h,angle]).all() and 0<=x<=size[0] and 0<=y<=size[1]
                and 1<=min(w,h) and max(w,h)<=math.hypot(*size)+1
                and all(f is None or 0<=f<=1 for f in (est,override,score))
                and (override is None or override<=.95)):
            raise ValueError(tr('标注的坐标或不透明度超出范围。'))
        fine=a.get('fine_enabled',True)
        if not isinstance(fine,bool):
            raise ValueError(tr('标注中的斜纹微调设置无效。'))
        strength=a.get('edge_strength',100)
        if type(strength)!=int or not 0<=strength<=100:
            raise ValueError(tr('边缘强度应在 0 至 100 之间。'))
        margin=float(a.get('margin_px',poly.MARGIN))
        legacy=a.get('previous_margin_px')
        if legacy is not None:
            legacy=float(legacy)
            if not 0<=legacy<=min(margin,poly.MARGIN):raise ValueError(tr('原柔边宽度无效。'))
        line_level=a.get('line_level',100)
        if type(line_level)!=int or not 0<=line_level<=100:raise ValueError(tr('线稿增强强度应在 0 至 100 之间。'))
        level=a.get('detail_level',100)
        if type(level)!=int or not 0<=level<=100:raise ValueError(tr('精修强度应在 0 至 100 之间。'))
        vertices=tuple((float(u),float(v)) for u,v in a.get('vertices_xy',()))
        if not 0<=margin<=poly.MAX_RIM or (a.get('shape')=='polygon' and not vertices):
            raise ValueError(tr('标注中缺少多边形顶点或边界参数无效。'))
        if vertices and (not np.isfinite(vertices).all() or np.max(np.abs(vertices))>4*max(size)+16
                         or not poly.usable(vertices,size)):
            raise ValueError(tr('轮廓无效。请检查顶点、交叉边或选区是否完全位于图外。'))
        method=a.get('recovery_method','local')
        if method=='local' and product.legacy_13(doc) and 'opacity_used' in a:
            method='v13'
        if method not in METHODS:raise ValueError(tr('无法识别修复模式。'))
        independent=a.get('independent_frames',False)
        if type(independent)!=bool or (independent and not vertices):
            raise ValueError(tr('独立内外框的标注不完整。'))
        inside=tuple((float(u),float(v)) for u,v in a.get('inner_vertices_xy',()))
        if inside and (not independent or not np.isfinite(inside).all() or np.max(np.abs(inside))>4*max(size)+16
                       or not poly.usable(inside,size)):
            raise ValueError(tr('内框多边形无效，请检查交叉边、顶点或图像范围。'))
        local_surface=a.get('surface_override')
        if local_surface is not None:surfaces.check(local_surface)
        local_type=a.get('block_type_override')
        if local_type is not None:bookmode.check(local_type)
        default=bookmode.check_color(doc.get('book_color',False))
        if 'color_override' in a or 'book_color' in doc:
            color=a.get('color_override')
            if color is not None:bookmode.check_color(color)
        else:
            # v1.20 的彩色为主动开启，旧黑白页跟随整本。
            color=True if bookmode.check_color(doc.get('color_page',a.get('color_page',False))) else None
        item=Region(x,y,w,h,angle,est,override,score,a.get('source','detected'),fine,strength,vertices,margin,legacy,level,line_level,method,independent,inside,
                    surface_override=local_surface,block_type_override=local_type,book_color=default,color_override=color)
        if 'plan_override' in a:
            item=algorithms.set_override(item,a['plan_override'])
        elif 'surface' in doc and color is False and local_surface is None:
            # This v1 box explicitly opted out of color. Resolve the *old*
            # book's monochrome surface before adopting a new book default.
            item=algorithms.normalize(item,doc['surface'])
        items.append(item)
    return tuple(items)


def held_from(doc,size):
    if not doc.get('withheld'):
        return ()
    return tuple((r,str(raw.get('reason',tr('需人工确认')))[:40]) for r,raw in
                 zip(decode_marks(doc,size,'withheld'),doc['withheld']))


def available(withheld, regions):
    # 已转入正式列表或在原位置重新校正的候选无须重复加入。
    def equivalent(a,b):
        if abs((a.angle-b.angle+90)%180-90)>8:
            return False
        if not (.8 < a.w/b.w < 1.25 and .8 < a.h/b.h < 1.25):
            return False
        return math.hypot(a.x-b.x,a.y-b.y) <= max(1,.22*a.h)
    return tuple((r,note) for r,note in withheld if not any(equivalent(r,b) for b in regions))
