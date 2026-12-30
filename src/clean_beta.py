"""EroMangaDecensor · 本地漫画页编辑器。只读入原图，输出写入新文件夹。"""
from __future__ import annotations
from ui_locale import tr, LANG
import app_info as product
import sys,math,argparse,json,time,threading,queue
from dataclasses import dataclass, replace
from pathlib import Path
try:
    import numpy as np
    from PIL import Image,ImageOps
except ModuleNotFoundError:
    sys.exit(tr('请在源码目录运行 python -m pip install -r requirements.txt'))
import detector as det
import repair
import surfaces
import brand as branding
import help_dialog
import pixel_inspector
import language_menu
import bookmode, edge_clean, angle_step, frame_edit as frames
from modes import METHODS, COMPARE, preview_label
import polyshape as poly
from export_format import DEFAULT, OPTIONS, result_name, write_image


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
        items.append(Region(x,y,w,h,angle,est,override,score,a.get('source','detected'),fine,strength,vertices,margin,legacy,level,line_level,method,independent,inside,
                            surface_override=local_surface,block_type_override=local_type,book_color=default,color_override=color))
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


def prepare(path,marks=None):
    return prepare_full(path,marks)[:2]


def open_rgb(path):
    with Image.open(path) as src:
        im=ImageOps.exif_transpose(src)
        if 'A' in im.getbands() or 'transparency' in im.info:
            rgba=im.convert('RGBA')
            im=Image.new('RGB',rgba.size,'white')
            im.paste(rgba,mask=rgba.getchannel('A'))
        else:im=im.convert('RGB')
    return im


def prepare_full(path,marks=None,scanner='modern',book_level=None,*,book_color=None):
    im=open_rgb(path)
    if marks is not None:
        doc=json.loads(Path(marks).read_text(encoding='utf-8-sig'))
        if doc.get('source_sha256'):
            from clean_batch import digest
            if doc['source_sha256']!=digest(path):raise ValueError(tr('原图与标注不符。'))
        if book_color is None:book_color=doc.get('book_color',False)
        keep,held=decode_marks(doc,im.size),held_from(doc,im.size)
    elif book_color:
        import color_restore
        keep,held=color_restore.scan(im,(),scanner,sys.modules[__name__])
    else:
        _,keep,held=detect_page(im,scanner,book_level)
    if book_color is not None:keep,held=bookmode.bind_page(im,keep,held,book_color)
    return im,keep,held


def previous_index(metadata,page):
    # 只引用标注，旧批次不进入编辑或写入流程。
    from clean_batch import Batch,DONE
    job=Batch.load(metadata)
    index={job.original(i): (job.paths(i)['detections.json'],p.get('hash'),p.get('marks_hash'))
           for i,p in enumerate(job.pages) if p['status'] in DONE}
    if Path(page).resolve() not in index:
        raise ValueError(tr('旧批次没有这张原图的有效标注。请先打开同一批次的原始图片。'))
    return index


def previous_regions(entry,sha,size):
    from clean_batch import digest
    path,source_hash,marks_hash=entry
    if sha!=source_hash or not source_hash:raise ValueError(tr('原图与旧批次不匹配。'))
    if not path.is_file() or marks_hash!=digest(path):raise ValueError(tr('旧标注缺失或已更改。'))
    return load_marks(path,size)


def detect_page(im,scanner='modern',book_level=None):
    """Enhanced detection. Accept the old scanner field on imported records."""
    from auto_select import scan
    bookmode.check(bookmode.DEFAULT_TYPE,scanner)
    boxes,held=scan(im,(),Region,book_level)
    return boxes,boxes,held


def scan_more(image,existing,scanner='modern'):
    from auto_select import scan
    bookmode.check(bookmode.DEFAULT_TYPE,scanner)
    return scan(image,existing,Region)


def cli_clean(args):
    if args.edge_clean is not None:return args.edge_clean
    if args.marks and args.marks.is_file():
        data=json.loads(args.marks.read_text('utf-8-sig'))
        if isinstance(data,dict) and data.get('clean_strength') is not None:return edge_clean.level(data['clean_strength'])
    return None

def cli_surface(args):
    if args.surface is not None:return surfaces.current(args.surface)
    if args.marks and args.marks.is_file():
        data=json.loads(args.marks.read_text('utf-8-sig'))
        if isinstance(data,dict) and 'surface' in data:return surfaces.current(data['surface'])
    return None

def cli_options(parser):
    parser.add_argument('--surface',choices=tuple(surfaces.OPTIONS),metavar='{flat,adaptive_paper}',help=tr('整本恢复算法，flat 平涂（默认），adaptive_paper 网点（含白区恢复）。旧网点选项在新任务中自动升级。'))
    parser.add_argument('--edge-clean',type=edge_clean.level,metavar='0-100',help=tr('边缘净化强度，0 关闭，默认 80'))
    parser.add_argument('--block-type',choices=tuple(bookmode.TYPES),help=tr('uniform 均匀透明，edge 边缘加深'))


def cli_choice(args):
    doc={}
    if args.marks and args.marks.is_file():
        doc=json.loads(args.marks.read_text('utf-8-sig'))
    if doc:
        kind,scanner=bookmode.for_document(doc)
    else:
        kind,scanner=bookmode.DEFAULT_TYPE,'modern'
        if args.image:
            kind=bookmode.read(args.image if args.image.is_dir() else args.image.parent)
    return bookmode.check(args.block_type or ('edge' if getattr(args,'method',None) else kind),scanner)


def snap(image,r):
    """用局部检测重新搜索选框附近的最匹配旋转矩形。"""
    from pointbox import at_click
    for pos in (r.center(),r.point(-.52,0),r.point(.52,0)):
        if (pos<0).any() or (pos>=image.size).any():continue
        fit=at_click(image,tuple(map(int,pos)),Region)
        if fit is None:continue
        ratio=fit.w*fit.h/(r.w*r.h)
        distance=np.linalg.norm(r.center()-fit.center())
        if .10<ratio<6. and distance<.45*math.hypot(r.w,r.h):
            return replace(fit,override=r.override,fine=r.fine,edge_strength=r.edge_strength,blend_strength=r.blend_strength,line_strength=r.line_strength,method=r.method,surface_override=r.surface_override,block_type_override=r.block_type_override,book_color=r.book_color,color_override=r.color_override)
    pad=max(36.,.6*max(r.w,r.h))
    half=r.extent()+pad
    x0,y0=np.maximum(0,np.floor(r.center()-half).astype(int))
    x1,y1=np.minimum(image.size,np.ceil(r.center()+half).astype(int))
    boxes,_=det.detect(image.crop((int(x0),int(y0),int(x1),int(y1))),.53)
    choices=[]
    for box in boxes:
        rc=Region.detected(box)
        rc=replace(rc,x=float(rc.x+x0),y=float(rc.y+y0),override=r.override,origin='snapped',fine=r.fine,edge_strength=r.edge_strength,blend_strength=r.blend_strength,line_strength=r.line_strength,method=r.method,surface_override=r.surface_override,block_type_override=r.block_type_override,book_color=r.book_color,color_override=r.color_override)
        delta=np.linalg.norm(r.center()-rc.center())/max(10.,.5*math.hypot(r.w,r.h))
        ratio=(rc.w*rc.h)/(r.w*r.h)
        if delta>.85 or not .08<ratio<6.:continue
        value=rc.score-.52*delta-.09*abs(math.log(ratio))
        choices.append((value,rc))
    if not choices:
        raise ValueError(tr('附近没有可靠的匹配，已保留原框。可以手动拖动边缘或旋转。'))
    return max(choices,key=lambda a:a[0])[1]


def folder_for(path):
    name=path.parent/(path.stem+'_'+product.NAME)
    n=1
    while name.exists():
        n+=1
        name=path.parent/(path.stem+f'_{product.NAME}_{n}')
    return name


def save(path,im,regions,folder,render=None,withheld=(),fmt=DEFAULT,block_type='uniform',scanner='modern',clean_strength=edge_clean.DEFAULT,surface=surfaces.DEFAULT,*,source_hash=None,staging=False,pipeline=surfaces.CURRENT_FLOW):
    from clean_batch import digest
    from contextlib import nullcontext
    import page_export
    block_type,scanner=bookmode.check(block_type,scanner)
    surfaces.check(surface)
    clean_strength=edge_clean.level(clean_strength)
    files=(result_name(fmt),'preview.png','mask.png','detections.json')
    page_export.check_destination(folder,files)
    expected=source_hash or digest(path)
    pipeline=surfaces.check_flow(pipeline)
    if render is None:render=repair.restore(im,regions,block_type=block_type,clean_strength=clean_strength,surface=surface,pipeline=pipeline)
    image,info=render
    boxes=[r.box() for r in regions]
    withheld=available(withheld,regions)
    doc={'pipeline':pipeline,'book_color':book_default(im,regions),'source_sha256':expected,'withheld':[r.json(i,{'reason':why}) for i,(r,why) in enumerate(withheld,1)],
         'block_type':block_type,'scanner':scanner,'surface':surface,'clean_strength':clean_strength,'withheld_count':len(withheld),'version':product.TITLE,'output_format':fmt,'image_size_wh':im.size,'count':len(regions),
         'coordinate_system':'EXIF oriented, origin top left, clockwise angles, pixel centers at x+0.5 y+0.5',
         'detections':[r.json(i,params) for i,(r,params) in enumerate(zip(regions,info),1)]}
    target=nullcontext(folder) if staging else page_export.transaction(folder,files,path,expected)
    with target as dest:
        write_image(image,dest/files[0],fmt)
        det.preview(im,boxes,outlines=[r.outline() for r in regions]).save(dest/files[1])
        poly.mask(im.size,regions).save(dest/files[2])
        (dest/files[3]).write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    return folder,render


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--version',action='version',version=product.TITLE)
    p.add_argument('image',type=Path,nargs='?')
    p.add_argument('-o','--output',type=Path,help=tr('结果目录'))
    p.add_argument('--method',choices=tuple(METHODS),help=tr('覆盖修复方式。local 本地模型，adaptive 不用新增模型，v13 使用 Decensor175 1.3，classic 使用 Decensor175 1.2'))
    p.add_argument('--marks',type=Path,help=tr('批量选择 batch.json，单页选择 detections.json'))
    p.add_argument('--color-mode',choices=('mono','color'),help=tr('整本默认颜色，单框指定优先'))
    p.add_argument('--auto-detect',action='store_true',help=tr('新批次仅对没有可用标注的页面进行自动检测'))
    p.add_argument('--recursive',action='store_true',help=tr('批量时包含子文件夹'))
    p.add_argument('--resume',type=Path,help=tr('读取 batch.json，继续待处理页并重试失败页'))
    p.add_argument('--workers','-j',type=int,choices=range(9),default=None,
                   help=tr('批量并行页数。0 自动（默认），1 串行，2 至 8 指定进程数。'))
    p.add_argument('--format',choices=tuple(OPTIONS),help=tr('修复图格式，无损 webp 或 png'))
    cli_options(p)
    args=p.parse_args()
    book_color=None if args.color_mode is None else args.color_mode=='color'
    try:
        clean=cli_clean(args)
        surface=cli_surface(args) or surfaces.DEFAULT
    except (ValueError,TypeError,OSError,KeyError) as exc:p.error(str(exc))
    if clean is None:clean=edge_clean.DEFAULT
    if args.method and args.block_type=='uniform':p.error(tr('均匀透明使用等透明度反算，请去掉 --method。'))
    if args.resume or (args.image and args.image.is_dir()):
        from clean_batch import Batch,DONE,REVIEW
        if not (args.resume or args.marks or args.auto_detect):p.error(tr('批量导出请指定 --marks 或 --auto-detect。'))
        if args.resume and (args.marks or args.auto_detect):p.error(tr('续跑将沿用批次的标注和自动检测设置。'))
        if args.resume and (args.image or args.output or args.recursive or args.format or args.method or args.block_type or args.color_mode or args.surface or args.edge_clean is not None):
            p.error(tr('续跑只需指定 --resume 和已有的 batch.json。'))
        try:
            if not args.resume:kind,scanner=cli_choice(args)
            job=Batch.load(args.resume) if args.resume else Batch.create(args.image,args.output,args.recursive,fmt=args.format or DEFAULT,method=args.method or "local",block_type=kind,book_color=book_color,scanner=scanner,auto_detect=args.auto_detect,marks=args.marks,clean_strength=clean,surface=surface)
            if job.pipeline_note:print(job.pipeline_note,flush=True)
            print(tr('批次保存到'),job.root,flush=True)
            def log(event,i,n,total):
                row=job.pages[i]
                if event=='start':print(f"[{n+1}/{total}] {row['name']}",flush=True)
                elif row['status']=='error':print(tr('  失败'),row['name'],row.get('note',''),flush=True)
            from clean_batch import worker_count
            import signal
            stop=threading.Event()
            def pause(signum,frame):
                if not stop.is_set():
                    stop.set()
                    print(tr('正在暂停，等待已派发页面保存。'),flush=True)
            previous=signal.signal(signal.SIGINT,pause)
            workers=args.workers or 0
            try:
                print(tr('并行上限'),worker_count(workers),tr('页，Ctrl+C 可暂停。'),flush=True)
                note=job.run(sys.modules[__name__],stop,notify=log,workers=workers)
            finally:
                signal.signal(signal.SIGINT,previous)
            if note:print(note)
            success=sum(row['status'] in DONE and not row.get('missing') for row in job.pages)
            check=sum(row['status'] in REVIEW and not row.get('missing') for row in job.pages)
            failed=sum(row['status']=='error' for row in job.pages)
            missing=sum(bool(row.get('missing')) for row in job.pages)
            print(tr('完成 {0} 页，建议复核 {1} 页，失败 {2} 页。', f'{success}', f'{check}', f'{failed}'),flush=True)
            if missing:print(tr('另有 {0} 页的输出文件缺失，请查看处理清单。', f'{missing}'),flush=True)
            if stop.is_set():
                print(tr('已停止，可使用 --resume 继续。'),flush=True)
                raise SystemExit(130)
            if failed or missing:raise SystemExit(1)
            return
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as e:
            p.error(str(e))
    if args.auto_detect:p.error(tr('--auto-detect 只用于新建文件夹批次。'))
    if args.workers is not None:p.error(tr('--workers 仅用于文件夹批量处理或 --resume。'))
    if args.recursive:p.error(tr('--recursive 仅用于输入文件夹。'))
    if not args.image:
        if args.output or args.marks or args.method or args.color_mode:p.error(tr('请指定输入图片。'))
        launch(args.format or DEFAULT,args.block_type,bookmode.SCANNER,args.edge_clean,args.surface)
        return
    try:
        kind,scanner=cli_choice(args)
        from clean_batch import digest
        source_hash=digest(args.image)
        im,regions,held=prepare_full(args.image,args.marks,scanner,book_color=book_color)
        regions,held=surfaces.promote_page(regions,held)
        if args.method:regions=tuple(replace(r,method=args.method) for r in regions)
        dest,render=save(args.image,im,regions,args.output or folder_for(args.image),withheld=held,fmt=args.format or DEFAULT,block_type=kind,scanner=scanner,clean_strength=clean,surface=surface,source_hash=source_hash)
        print(tr('{0} | {1} boxes | {2} 待定 | {3}', f'{product.TITLE}', f'{len(regions)}', f'{len(held)}', f'{dest}'))
        for i,info in enumerate(render[1],1):print(i,info)
    except (OSError,ValueError,KeyError,TypeError) as e:
        p.error(str(e))

import tkinter as tk
from tkinter import filedialog,messagebox
from PIL import ImageTk

BG='#10161d'
PANEL='#19232e'
INK='#eaf1f6'
MUTED='#a7b8c9'
MINT='#79e4ce'
WARN='#ffbd69'
GOLD='#ffe370'
BASE='#2b3c4d'
FONT='Microsoft YaHei UI' if sys.platform=='win32' else 'TkDefaultFont'


from autosave import AutoSave

class Editor(AutoSave,angle_step.AngleStep,frames.FrameEdit):
    def __init__(self,root,fmt=DEFAULT,block_type=None,scanner=None,clean_strength=None,surface=None):
        self.initial_surface=None if surface is None else surfaces.current(surface)
        self.surface=self.initial_surface or surfaces.DEFAULT
        self.initial_clean=clean_strength
        self.clean_strength=edge_clean.DEFAULT if clean_strength is None else edge_clean.level(clean_strength)
        self.initial_block_type=block_type
        self.persist_initial=False
        self.block_type,self.scanner=bookmode.check(block_type or bookmode.DEFAULT_TYPE,scanner or 'modern')
        self.root=root
        self.init_saving()
        self.mark_directory=None
        self.previous_marks={}
        root.title(product.TITLE)
        icon=Path(__file__).with_name('app.ico')
        if icon.is_file() and sys.platform=='win32':
            try:root.iconbitmap(default=str(icon))
            except tk.TclError:pass
        self.output_format=tk.StringVar(root,value=fmt)
        self.live_job=None
        self.live_wait=None
        self.live_error=None
        self.tuning=False
        self._resize_id=None
        self._layout=None
        self._view_size=None
        root.configure(bg=BG)
        sw,sh=root.winfo_screenwidth(),root.winfo_screenheight()
        root.geometry(f'{min(1430,sw-36)}x{min(906,sh-88)}')
        root.minsize(880,580)
        self.im=None
        self.path=None
        self.regions=()
        self.book_color=False
        self.initial_color=None
        self.withheld=()
        self.saved=()
        self.sel=None
        self.undo=[]
        self.redo=[]
        self.busy=False
        self.mode='edit'
        self.draw=False
        self.temp=False
        self.zoom=1.
        self.origin=np.zeros(2)
        self.drag=None
        self.labels=[]
        self.last_result=None
        self.results={}
        self.pending=None
        self.queue=queue.Queue()
        self.silent=False
        self.slider_start=None
        self.compare=False
        self.compare_kind="other"
        self.compare_on_load=False
        self.focus_frame=None
        self.default_method="local"
        self.baseline=None
        self.baseline_key=None
        self.sample_views={}
        self.buttons={}
        self.batch_window=None
        self.batch_page=None
        self.page_items=()
        self.page_pos=-1
        self.page_hash=None
        self.saved_visits={}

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
        toolbar=tk.Frame(root,bg=BG)
        toolbar.pack(fill='x',padx=13,pady=(0,5))
        self.btn(toolbar,'edit',tr('双栏编辑'),lambda:self.switch('edit'))
        self.btn(toolbar,'original',tr('原图'),lambda:self.switch('original'))
        self.btn(toolbar,'fixed',tr('单图预览'),lambda:self.preview(False))
        self.btn(toolbar,'compare',tr('对比 ▾'),self.show_compare)
        self.compare_menu=tk.Menu(root,tearoff=False,bg=PANEL,fg=INK,activebackground='#325361',
                              activeforeground=MINT,font=(FONT,-14))
        self.compare_menu.add_command(label=tr('对比边缘净化前后'),command=lambda:self.preview(True,kind='unclean'))
        self.compare_menu.add_command(label=tr('两种色块类型对比'),command=lambda:self.preview(True,kind='other'))
        self.compare_menu.add_command(label=tr('与关闭降噪模型的结果对比'),command=lambda:self.preview(True,kind='adaptive'))
        self.compare_menu.add_command(label=tr('与等透明度反算对比'),command=lambda:self.preview(True,kind='uniform'))
        self.compare_menu.add_command(label=tr('与基础精修对比'),command=lambda:self.preview(True,kind='split'))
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

        from typebar import TypeBar
        self.typebar=TypeBar(root,self.choose_type,self.choose_clean,self.choose_surface,self.choose_color)
        self.typebar.pack(fill='x',padx=15,pady=(0,7))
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
        section=tk.Frame(side,bg=PANEL)
        section.pack(fill='x',padx=10,pady=(10,4))
        self.heading=self.text(section,tr('选区'),12,INK,True)
        self.heading.pack(side='left',padx=3)
        self.btn(section,'ink',tr('线稿'),self.toggle_ink,side='right')
        self.btn(section,'inspect',tr('像素诊断'),lambda:pixel_inspector.show(self,FONT),
                 side='right').config(padx=6,pady=4,font=(FONT,-12,'bold'))
        local=tk.Frame(side,bg=PANEL)
        local.pack(fill='x',padx=5,pady=(0,4))
        self.text(local,tr('本框'),9,INK,True).pack(side='left',padx=(0,2))
        self.btn(local,'frame_color',tr('颜色 ▾'),self.region_colors)
        self.btn(local,'frame_type',tr('色块类型 ▾'),self.region_types)
        self.btn(local,'fine',tr('恢复算法 ▾'),self.region_surfaces)
        for name in ('frame_color','frame_type','fine'):
            self.buttons[name].pack_configure(expand=True,fill='x',padx=1)
        for name in ('frame_color','frame_type','fine','ink'):
            self.buttons[name].config(padx=2,pady=4,font=(FONT,-12))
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
        self.edge_panel=tk.Frame(tools,bg=PANEL)
        self.edge_value=tk.IntVar(value=100)
        self.edge_text=self.text(self.edge_panel,tr('分区恢复强度'),9,'#99caff',True)
        self.edge_text.pack(anchor='w',pady=(2,1))
        self.edge_slider=tk.Scale(self.edge_panel,variable=self.edge_value,from_=0,to=100,resolution=1,
                showvalue=0,sliderlength=17,bg='#78b5f7',troughcolor='#324655',activebackground='#baddff',
                bd=0,highlightthickness=0,relief='flat',width=16,takefocus=0,orient='horizontal',sliderrelief='flat')
        self.edge_slider.pack(fill='x',padx=2,pady=(1,7))
        for action in ('<ButtonPress-1>','<B1-Motion>','<ButtonRelease-1>'):
            self.edge_slider.bind(action,self.slide_edge)
        self.edge_slider.bind('<MouseWheel>',self.wheel_edge)
        bar=tk.Frame(self.edge_panel,bg=PANEL)
        bar.pack(fill='x',pady=(2,0))
        self.detail_value=tk.IntVar(value=100)
        self.detail_text=self.text(bar,tr('精修 100%'),9,GOLD,True,width=10,anchor='w')
        self.detail_text.pack(side='left')
        self.detail_slider=tk.Scale(bar,variable=self.detail_value,from_=0,to=100,resolution=1,
                sliderlength=17,bg='#ffce66',troughcolor='#324655',activebackground=GOLD,
                bd=0,highlightthickness=0,relief='flat',width=16,takefocus=0,
                orient='horizontal',sliderrelief='flat',showvalue=0)
        self.detail_slider.pack(side='left',fill='x',expand=True,padx=(0,2))
        for action in ('<ButtonPress-1>','<B1-Motion>','<ButtonRelease-1>','<MouseWheel>'):
            self.detail_slider.bind(action,self.slide_detail)
        helptext=self.text(tools,tr('绿色虚线定位色块，黄线限制修复范围。\n双击当前边线加点，右键点方点删除。\n方向键微调，按住 Shift 每次移动 0.1 px。'),9,MUTED,justify='left')
        self.helptext=helptext
        def show_help(event):
            # 小窗口也要容纳待定框、选区列表和三种编辑目标。
            compact=event.height<490
            if event.height<585:helptext.pack_forget()
            elif not helptext.winfo_manager():helptext.pack(anchor='w',pady=(6,0))
            target_row=self.targets['both'].master
            if compact:self.fine_hint.pack_forget()
            elif not self.fine_hint.winfo_manager():
                self.fine_hint.pack(anchor='w',padx=13,pady=(0,5),before=target_row)
            section.pack_configure(pady=(3,1) if compact else (10,4))
            tools.pack_configure(pady=(1,4) if compact else (3,10))
            row.pack_configure(pady=(2,1) if compact else (7,5))
            self.slider.pack_configure(pady=2 if compact else 6)
            self.edge_slider.pack_configure(pady=(1,2) if compact else (1,7))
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
        self.rebuild()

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

    def msg(self,text):
        self.status.config(text=text)

    def valid(self):
        return self.sel is not None and 0<=self.sel<len(self.regions)

    def active_type(self):
        return bookmode.requested(self.regions[self.sel],self.block_type) if self.valid() else self.block_type

    def uses_edge(self):
        return any(not r.color_page and bookmode.requested(r,self.block_type)=='edge' for r in self.regions)

    def mixed_types(self):
        return len({bookmode.requested(r,self.block_type) for r in self.regions})>1

    def type_label(self,opposite=False):
        if not self.valid() and self.mixed_types():
            return tr('逐框对调') if opposite else tr('混合色块')
        value=self.active_type()
        return bookmode.TYPES[bookmode.opposite(value) if opposite else value]

    def refresh_repair(self,from_book=False):
        if self.pending:
            self.root.after_cancel(self.pending)
            self.pending=None
        self.results.clear()
        self.baseline=self.baseline_key=self.last_result=self.live_error=None
        if not self.im:self.controls()
        elif self.mode=='fixed' and not from_book:
            # 单图和对比预览原地更新。切换到反算后，净化对比不再适用。
            other=self.comparing() and self.compare_kind=='unclean' and not self.uses_edge()
            self.preview(kind='other' if other else None)
        else:self.switch('edit')

    def choose_type(self,kind,from_book=False):
        job=self.batch_page[0] if self.batch_page else None
        if self.busy or self.drag or self.tuning or self.slider_start is not None:return
        if job and (not getattr(job,'draft',False) or job.window.running or job.window.job):return
        self.block_type=bookmode.check(kind)[0]
        if job:
            if not from_book:job.window.choose_type(kind)
            job.block_type=kind
        elif self.path is None:
            self.initial_block_type=kind
            self.persist_initial=True
            self.controls()
            self.msg(tr('下次打开图片将使用')+bookmode.TYPES[kind]+'。')
            return
        elif not from_book:
            w=self.batch_window
            if w and not w.running and not w.job and w.source==self.path.parent and w.sid==self.sid:
                w.choose_type(kind)
            self.remember_choice()
        persisted=bool(job) or bookmode.remember(self.path.parent,kind)
        self.refresh_repair(from_book)
        self.msg(tr('整本默认使用')+bookmode.TYPES[kind]+tr('，单独指定的色块类型保持不变。')+('' if persisted else tr('设置仅在本次运行有效。')))

    def choose_surface(self,value,from_book=False):
        job=self.batch_page[0] if self.batch_page else None
        if self.busy or self.drag or self.tuning or self.slider_start is not None:return
        if job and (not getattr(job,'draft',False) or job.window.running or job.window.job):return
        value=surfaces.current(value)
        self.surface=value
        if job:
            if not from_book:job.window.choose_surface(value)
            job.surface=value
        elif not self.path:self.initial_surface=value
        else:
            w=self.batch_window
            if not from_book and w and not w.running and not w.job and w.source==self.path.parent and w.sid==self.sid:
                w.choose_surface(value)
        if not from_book:self.remember_choice()
        save_warning=''
        if self.path and not job and not self.sid and self.draft_folder and not from_book:
            try:
                self.sid=self.catalog.create(self.draft_folder,tr('单页编辑'),cursor=self.draft_name,
                   settings=dict(surface=self.surface,block_type=self.block_type,book_color=self.book_color,scanner=self.scanner,
                                 clean_strength=self.clean_strength,fmt=self.output_format.get(),method=self.default_method))
            except Exception as exc:save_warning=tr('整本设置未保存。')+str(exc)
        self.refresh_repair(from_book)
        self.msg(save_warning or tr('整本默认使用')+surfaces.OPTIONS[value]+tr('，单独设置的框保持原方式。'))

    def region_colors(self):
        self.region_menu('frame_color',tr('漫画颜色'),bookmode.COLORS,self.book_color,self.choose_region_color)

    def choose_region_color(self,value):
        if self.busy or not self.valid() or self.mode=='original':return
        if value is not None:bookmode.check_color(value)
        self.change_one(replace(self.regions[self.sel],color_override=value),True)
        self.msg(tr('本框颜色跟随整本。') if value is None else tr('本框已指定为')+bookmode.COLORS[value]+tr('，切换整本默认不会改变本框。'))

    def region_types(self):
        self.region_menu('frame_type',tr('色块类型'),bookmode.TYPES,self.block_type,self.choose_region_type)

    def region_surfaces(self):
        self.region_menu('fine',tr('恢复算法'),surfaces.CHOICES,self.surface,self.choose_region_surface)

    def region_menu(self,key,title,options,default,select):
        if self.busy or not self.valid() or self.mode=='original':return
        from typebar import choice_menu,show_choices
        b=self.buttons[key]
        r=self.regions[self.sel]
        is_type=key=='frame_type'
        selected=r.block_type_override if is_type else r.surface_override
        labels=bookmode.TYPES if is_type else surfaces.OPTIONS
        if key=='frame_color':selected,labels=r.color_override,bookmode.COLORS
        menu=choice_menu(b)
        menu.add_command(label=tr('第 {0} 个框 · ', f'{self.sel + 1}')+title,state='disabled')
        choices={None:tr('跟随整本（')+labels[default]+(')' if LANG=='en' else '）'),**options}
        for value,name in choices.items():
            mark='✓  ' if value==selected else '     '
            menu.add_command(label=mark+name,command=lambda k=value:select(k))
        show_choices(b,menu)

    def choose_region_type(self,value):
        if self.busy or not self.valid() or self.mode=='original':return
        if value is not None:bookmode.check(value)
        self.change_one(replace(self.regions[self.sel],block_type_override=value),True)
        self.msg(tr('本框色块类型跟随整本。') if value is None else tr('本框使用')+bookmode.TYPES[value]+tr('，恢复算法保持不变。'))

    def choose_region_surface(self,value):
        if self.busy or not self.valid() or self.mode=='original':return
        if value is not None:value=surfaces.current(value)
        self.change_one(replace(self.regions[self.sel],surface_override=value),True)
        self.msg(tr('本框恢复算法跟随整本。') if value is None else tr('本框使用')+surfaces.OPTIONS[value]+tr('，色块类型保持不变。'))

    def choose_clean(self,value):
        job=self.batch_page[0] if self.batch_page else None
        if self.busy or (job and not getattr(job,'draft',False)) or (self.block_type!='edge' and not self.uses_edge()):return
        if job:
            if job.window.running or job.window.job:return
            job.window.choose_clean(value)
            job.clean_strength=value
        self.clean_strength=edge_clean.level(value)
        if not self.path:self.initial_clean=self.clean_strength
        self.remember_choice()
        self.results.clear()
        self.baseline=self.baseline_key=self.last_result=self.live_error=None
        if not self.im:self.controls()
        elif self.comparing() and self.compare_kind=='unclean':
            self.preview(True,kind='unclean')
            return
        else:self.switch('edit')
        self.msg(tr('边缘净化 {0}% 。仅作用于平涂分区修复的自适应模式。0% 关闭净化。', f'{value}'))

    def compare_label(self,kind):
        if kind=='other':return self.type_label(opposite=True)
        return COMPARE[kind]

    def active_color(self):
        return self.regions[self.sel].color_page if self.valid() else self.book_color

    def bind_book_color(self):
        self.regions,self.withheld=bookmode.bind_page(self.im,self.regions,self.withheld,self.book_color)

    def choose_color(self,value,from_book=False):
        job=self.batch_page[0] if self.batch_page else None
        if self.busy or self.drag or self.tuning or self.slider_start is not None:return
        if job and (not getattr(job,'draft',False) or job.window.running or job.window.job):return
        self.book_color=bookmode.check_color(value)
        if self.im is not None:self.bind_book_color()
        if job:
            job.book_color=value
            if not from_book:job.window.choose_color(value)
        elif not self.path:
            self.initial_color=value
        elif not from_book:
            w=self.batch_window
            if w and not w.running and not w.job and w.source==self.path.parent and w.sid==self.sid:
                w.choose_color(value)
            self.remember_choice()
        if self.path and not self.sid and self.draft_folder and not job and not from_book:
            try:
                self.sid=self.catalog.create(self.draft_folder,tr('单页编辑'),cursor=self.draft_name,
                    settings=dict(surface=self.surface,block_type=self.block_type,book_color=value,scanner=self.scanner,
                                  clean_strength=self.clean_strength,fmt=self.output_format.get(),method=self.default_method))
            except Exception as exc:
                self.refresh_repair(from_book)
                self.msg(tr('整本颜色仅本次有效，未能保存。')+str(exc))
                return
        self.refresh_repair(from_book)
        self.msg(tr('整本默认使用')+bookmode.COLORS[value]+tr('，已单独指定的框保持不变。按 A 自动选框。'))

    def detection_view(self,image,region=None):
        if not (region.color_page if region is not None else self.book_color):return image
        from color_restore import proxy
        return proxy(image)

    def current_preview_label(self):
        if self.valid():
            if self.active_color():return tr('彩色 · 自适应')
        elif any(r.color_page for r in self.regions):
            return tr('黑白与彩色混合') if any(not r.color_page for r in self.regions) else tr('彩色 · 自适应')
        elif not self.regions and self.book_color:return tr('彩色 · 自适应')
        # 选中时显示该框的实际计算路径。整页包含不同处理方式时只显示共同类型。
        cached=self.results.get(self.regions)
        def route(i):
            return preview_label(bookmode.requested(self.regions[i],self.block_type),self.regions[i].method,cached[1][i] if cached else None)
        if self.valid():return route(self.sel)
        if self.mixed_types():return tr('混合色块')
        labels={route(i) for i in range(len(self.regions))}
        if not labels:return preview_label(self.block_type,self.default_method)
        if len(labels)==1:return next(iter(labels))
        if cached and any(v.get('surface_requested') in ('adaptive',*surfaces.BALANCED) for v in cached[1]):return tr('多种恢复方式')
        return tr('等透明度反算') if self.block_type=='uniform' else tr('分区恢复')

    def show_compare(self):
        b=self.buttons['compare']
        try:self.compare_menu.tk_popup(b.winfo_rootx(),b.winfo_rooty()+b.winfo_height())
        finally:self.compare_menu.grab_release()

    def choose_format(self,fmt):
        if self.busy or self.batch_page:return
        self.output_format.set(fmt)
        self.remember_choice()
        self.controls()
        self.msg(tr('修复图将导出为 {0}。标注图和遮罩保存为 PNG。', f'{OPTIONS[fmt]}'))

    def controls(self):
        self.sync_targets()
        edge=self.active_type()=='edge' and not self.active_color()
        any_edge=self.uses_edge()
        draft=bool(self.batch_page and getattr(self.batch_page[0],'draft',False))
        self.typebar.sync(self.block_type,self.busy,self.batch_page,self.clean_strength,draft,self.surface,any_edge,color=self.book_color)
        self.method_label.configure(text=self.current_preview_label())
        self.compare_menu.entryconfigure(0,state='normal' if any_edge or (edge and not self.regions) else 'disabled')
        if edge and not self.edge_panel.winfo_manager():
            extra={'before':self.helptext} if self.helptext.winfo_manager() else {}
            self.edge_panel.pack(fill='x',**extra)
            self.buttons['ink'].pack(side='right',padx=3)
        elif not edge:
            self.edge_panel.pack_forget()
            self.buttons['ink'].pack_forget()

        fmt=self.batch_page[0].fmt if self.batch_page else self.output_format.get()
        for key,button in self.formats.items():
            col=MINT if key==fmt else MUTED
            button.configure(bg='#214846' if key==fmt else '#263444',fg=col,disabledforeground=col,
                             state='disabled' if self.batch_page or self.busy else 'normal')
        self.right_canvas.configure(cursor='watch' if self.busy else 'fleur' if self.im else 'arrow')
        self.held_button.configure(state='disabled' if self.busy else 'normal')
        self.page_count.config(text=f'{self.page_pos+1} / {len(self.page_items)}' if self.page_items else '— / —')
        for name,b in self.buttons.items():
            enabled=(not self.busy and (name in ('open','book','batch','import','step') or self.im is not None))
            if name in ('duplicate','delete','auto','left','right','snap','fine','frame_type','frame_color'):enabled&=self.valid() and self.mode!='original'
            if name=='inspect':enabled &= pixel_inspector.supported(self)
            if name=='reset':
                r=self.regions[self.sel] if self.valid() else None
                enabled&=bool(r and self.mode!='original' and (self.target=='inner' or r.vertices))
                if self.target=='inner':b.config(text=tr('还原内框') if r and r.inner_vertices else tr('自由改形'))
                else:b.config(text=tr('重置外框') if self.target=='outer' or (r and r.inner_vertices) else tr('还原矩形'))
            if name=='snap':
                if self.valid():
                    r=self.regions[self.sel]
                    enabled&=(self.target=='inner' and not r.inner_vertices) or (self.target=='both' and not r.vertices)
                b.config(text=tr('贴合内框') if self.target=='inner' else tr('贴合边缘'))
            if name=='prev_page':enabled&=self.page_pos>0
            if name=='next_page':enabled&=self.page_pos+1<len(self.page_items)
            if name=='undo':enabled&=bool(self.undo)
            if name=='redo':enabled&=bool(self.redo)
            selected=(name==self.mode and (not self.draw)) or (name=='add' and self.draw)
            if name=='batch':
                b.configure(text=tr('返回列表') if self.batch_page is not None else tr('漫画管理'))
                selected=False
            if name=='book' and self.im is None:selected=True
            if name=='export':
                b.configure(text=tr('保存标注') if self.batch_page and getattr(self.batch_page[0],'draft',False) else tr('更新本页') if self.batch_page is not None else tr('导出图片'))
            if name=='compare':selected=self.comparing()
            if name=='fixed':selected=selected and not self.comparing()
            if name=='frame_color':
                label=tr('颜色')
                if self.valid():
                    selected=self.regions[self.sel].color_override is not None
                    label=('' if selected else tr('随书·'))+bookmode.COLORS[self.active_color()]
                b.configure(text=label+' ▾')
            if name in ('fine','frame_type'):
                is_type=name=='frame_type'
                label=tr('色块类型') if is_type else tr('恢复算法')
                if self.valid():
                    region=self.regions[self.sel]
                    key=region.block_type_override if is_type else region.surface_override
                    selected=key is not None
                    used=bookmode.TYPES[self.active_type()] if is_type else surfaces.OPTIONS[surfaces.requested(region,self.surface)]
                    label=('' if selected else tr('随书·'))+used
                b.configure(text=label+' ▾')
            if name=='ink':
                selected=self.valid() and bool(self.regions[self.sel].line_strength)
                enabled&=self.valid() and self.mode!='original'
                if enabled:
                    r=self.regions[self.sel]
                    enabled=bool(r.edge_strength and r.blend_strength)
                    if self.regions in self.results:
                        info=self.results[self.regions][1][self.sel]
                        enabled&=info.get('algorithm')=='split' and not info.get('detail_skipped')
                b.configure(text=(tr('线稿  开') if selected else tr('线稿  关')) if self.valid() else tr('线稿'))
            if name=='ink' and not edge:enabled=selected=False
            if name=='compare' and self.regions and all(r.color_page for r in self.regions):
                enabled=selected=False
            bg,fg=BASE,INK
            if b.style=='delete':bg,fg='#46303a','#ffb5bd'
            if b.style=='accent' or selected:bg,fg=MINT,'#102a27'
            elif name=='fixed':bg,fg='#214641',MINT
            elif name in ('prev_page','next_page'):bg,fg='#23434a',MINT
            if not enabled:bg='#222d39'
            b.config(state='normal' if enabled else 'disabled',fg=fg,bg=bg)
        self.slider.configure(state='normal' if not self.busy and self.mode!='original' and self.valid() else 'disabled')
        can_split=edge and not self.busy and self.mode!='original' and self.valid()
        if can_split and self.regions in self.results:
            can_split=self.results[self.regions][1][self.sel]['algorithm'] not in ('halftone','simple')
        self.edge_slider.configure(state='normal' if can_split else 'disabled')
        can_detail=can_split and self.regions[self.sel].edge_strength>0
        self.detail_slider.configure(state='normal' if can_detail else 'disabled')
        self.canvas.config(cursor='watch' if self.busy else ('crosshair' if self.draw else 'arrow'))

    def rebuild(self):
        self.list.delete(0,'end')
        self.heading.config(text=tr('选区   {0}', f'{len(self.regions)}'))
        n=len(available(self.withheld,self.regions))
        if n:
            self.held_button.configure(text=tr('  查看待定框  {0}   ·   未参与修复  ›', f'{n}'))
            self.held_button.pack(fill='x',pady=(0,5))
        else:
            self.held_button.pack_forget()
        if self.im:
            self.list.insert('end',tr('  整页'))
        for i,r in enumerate(self.regions):
            origin={'flat':tr('浅底补检'),'manual':tr('手绘'),'edited':tr('已调整'),'snapped':tr('已贴合')}.get(r.origin,tr('自动'))
            if r.origin=='adaptive':origin=tr('暗部补检')
            elif r.origin=='tone_band':origin=tr('补检·复核')
            elif r.score is not None and r.score<.80:origin=tr('优先复核')
            if r.vertices:origin=tr('独立双框') if r.independent else tr('多边形')
            suffix=tr('{0} 个顶点', f'{len(r.vertices)}') if r.vertices else f'{r.w:.0f} × {r.h:.0f}'
            if r.inner_vertices:origin,suffix=tr('双多边形'),tr('内 {0} · 外 {1}', f'{len(r.inner_vertices)}', f'{len(r.vertices)}')
            tags=[]
            if r.color_override is not None:tags.append(bookmode.COLORS[r.color_override])
            if r.block_type_override:tags.append(bookmode.TYPES[r.block_type_override])
            if r.surface_override:tags.append(surfaces.OPTIONS[r.surface_override])
            extra='  ·  '+' / '.join(tags) if tags else ''
            self.list.insert('end',f'  {i+1:02d}    {origin}     {suffix}'+extra)
            self.list.itemconfig(i+1,fg=WARN if origin in (tr('优先复核'),tr('暗部补检'),tr('补检·复核')) else MINT)
        self.select_ui()
        self.refresh()
        self.queue_live()

    def select_ui(self):
        self.list.selection_clear(0,'end')
        if self.im:
            i=self.sel+1 if self.valid() else 0
            self.list.selection_set(i)
            self.list.see(i)
        self.controls()
        self.describe()

    def describe(self,override=None):
        r=override if override is not None else (self.regions[self.sel] if self.valid() else None)
        if r is None:
            self.readout.config(text=tr('请双击色块内部补框\n也可以按 N 手绘选区'))
            self.fine_hint.config(text=tr('按 A 自动选框，按 N 手绘'))
            self.alpha_text.config(text=tr('不透明度'))
            self.edge_text.config(text=tr('分区恢复强度'))
            self.edge_value.set(100)
            self.detail_value.set(100)
            self.detail_text.config(text=tr('精修强度'))
            return
        actual=None
        if self.regions in self.results and self.valid():
            actual=self.results[self.regions][1][self.sel]
        self.edge_value.set(r.edge_strength)
        self.detail_value.set(r.blend_strength)
        self.detail_text.config(text=tr('精修 {0}%', f'{r.blend_strength}'))
        self.edge_text.config(text=tr('分区恢复强度   {0}%', f'{r.edge_strength}'))
        requested=surfaces.requested(r,self.surface)
        if actual and actual.get('algorithm') in ('halftone','simple'):
            self.edge_text.config(text=(tr('自动判断 · 网点') if requested=='auto' else tr('网点恢复 · 手动')) if actual['algorithm']=='halftone' else tr('大框分块反算'))
            if actual.get('surface_used')=='adaptive':self.edge_text.config(text=tr('自适应网点恢复'))
            if actual.get('surface_used')=='smart':self.edge_text.config(text=tr('网点优选 · 2.2'))
            if actual.get('surface_used') in surfaces.LOCAL:self.edge_text.config(text=tr('网点 · 局部自适应'))
        if actual and actual.get('algorithm')=='split':
            hint=tr('已校正窄框的不透明度') if 'original_opacity' in actual else tr('平涂区域 · 内部反算与边缘插值')
        elif actual and actual.get('algorithm')=='tone':hint=tr('使用等透明度反算')
        elif requested=='flat':hint=tr('平涂恢复')
        elif not r.fine:hint=tr('本框已关闭网点斜纹微调')
        elif r.override is not None:hint=tr('手动不透明度下不做微调')
        elif actual is None:hint=surfaces.OPTIONS[requested]
        elif actual.get('fine_pixels',0):hint=tr('本框已微调，可关闭对比')
        else:hint=tr('本框未触发微调，保留原结果')
        if actual and actual.get('detail_skipped'):
            hint=tr('参考底色不足或范围过大，沿用上版')
        elif actual and actual.get('stroke_pixels'):
            gaps=actual.get('matched_gaps',0)
            hint=tr('线稿增强 · 衔接 {0} 处短缺口', f'{gaps}') if gaps else tr('线稿增强 · 校正笔画与边缘亮点')
        elif r.blend_strength and actual and actual.get('blend_pixels'):
            hint=tr('窄条 · 沿线稿方向去噪') if actual.get('line_guided') else tr('精修 · 平涂底色与边缘融合')
        elif self.mode=='edit':
            hint=tr('绿色虚线定位色块，黄线限制修复范围')
        if actual and actual.get('adaptive_pixels') is not None:
            label=tr('模型降噪') if actual.get('neural_pixels') else tr('自适应')
            hint=tr('{0} · 边缘校正 {1} 像素', f'{label}', f"{actual.get('seam_pixels', 0)}")
            if r.method=='v13':hint=tr('Decensor175 1.3 · 保留原修复流程')
            elif actual.get('rim_pixels'):hint=tr('已校正重复暗边 · 请核对穿边笔画')
            elif actual.get('phase_pixels'):hint=tr('网点 · 已按重复间距抑制噪点')
            elif actual.get('signal_pixels'):hint=tr('保留清晰线稿与高频纹理')
            if actual.get('profile_confidence',1)<.28:hint=tr('边缘依据较少，建议核对不透明度')
        elif actual and actual.get('profile_skipped') and r.edge_strength and r.override is None:
            hint=tr('未获得稳定边缘，沿用原有恢复')
        if bookmode.requested(r,self.block_type)=='uniform':
            hint=surfaces.OPTIONS[requested]+tr(' · 自动估计不透明度')
            if actual and actual.get('period_px'):hint=tr('反算 · 网点周期 {0} px', f"{actual['period_px']}")
            if r.override is not None:hint=tr('反算 · 手动不透明度')
        if actual and actual.get('edge_clean_pixels'):
            hint=tr('边缘净化 · 已调整 {0} 个像素', f"{actual['edge_clean_pixels']}")
        if self.mode=='edit' and self.target=='inner':hint=tr('内框 · 双击加点，右键删点') if r.inner_vertices else tr('内框 · 双击绿线加点，拖角点缩放')
        elif self.mode=='edit' and self.target=='outer':hint=tr('外框 · 双击边线加点，右键删点')
        if requested in surfaces.INVERSE:
            if actual is None:hint=tr('网点 · 局部自适应')
            elif actual['opacity_used']==0:hint=tr('不透明度为零，保留原图')
            elif actual.get('line_pixels'):
                hint=tr('单向线纹 · {0} px · 调整 {1} 像素', f"{actual['line_period_px']:.3f}",actual['line_pixels'])
            elif actual.get('dark_rim_pixels'):
                hint=tr('未检出网点 · 局部深色边缘 {0} 像素' if actual['surface_used']=='flat'
                        else '局部深色边缘 {0} 像素',f"{actual['dark_rim_pixels']:,}")
            elif actual.get('balance_pixels'):
                hint=tr('双向边缘 · 提亮 {0} · 压暗 {1}',actual['balance_up'],actual['balance_down'])
            elif actual.get('tone_rim_pixels') and actual.get('surface_used')=='flat':
                hint=tr('未检出网点 · 亮度边缘 {0} 像素',f"{actual['tone_rim_pixels']:,}")
            elif actual.get('micro_phase_pixels'):
                hint=tr('极小窄框 · {0} px · {1} 像素',f"{actual['period_px']:.3f}",f"{actual['micro_phase_pixels']:,}")
            elif actual.get('phase_gap_pixels'):
                hint=tr('局部复测 · {0}/{1} 区 · 补滤 {2} 像素',actual['phase_gap_regions'],
                        actual['phase_gap_candidates'],f"{actual['phase_gap_pixels']:,}")
            elif actual.get('secondary_phase_pixels'):
                periods=' / '.join(f'{p:.3f}' for p in actual['screen_local_periods'])
                hint=tr('分区 {0} px · 局部 {1} 像素',periods,f"{actual['secondary_phase_pixels']:,}")
            elif actual.get('strip_phase_sections') and actual.get('phase_pixels'):
                hint=tr('超窄框 · {0}/2 段 · {1} 像素',sum(actual['strip_phase_sections']),f"{actual['phase_pixels']:,}")
            elif actual.get('small_grid_votes'):
                hint=tr('小框复核 · {0} px · {1} 像素',f"{actual['period_px']:.3f}",f"{actual['phase_pixels']:,}")
            elif actual.get('weak_local_votes'):
                hint=tr('弱网点复核 · {0} px · {1} 像素',f"{actual['period_px']:.3f}",f"{actual['phase_pixels']:,}")
            elif actual.get('phase_match_period_px'):
                hint=tr('内外验证 {0} px · 调整 {1} 像素',f"{actual['period_px']:.3f}",f"{actual['phase_pixels']:,}")
            elif actual.get('narrow_tone'):
                hint=tr('窄框测光 · 白底 {0} 像素',actual.get('fallback_white_pixels',0))
            elif actual.get('fallback_pixels'):
                hint=tr('边缘 {0} · 白底 {1} · 散点 {2} 像素',actual['fallback_edge_pixels'],
                        actual['fallback_white_pixels'],actual['fallback_speck_pixels'])
            elif actual.get('verified_rim_sides'):
                hint=tr('窄边复查 · {0} 条边 · {1} 像素',actual['verified_rim_sides'],actual['narrow_edge_pixels'])
            elif actual.get('local_band_pixels'):
                hint=tr('局部暗边 · {0} 条边 · {1} 像素',len(actual['local_band_sides']),f"{actual['local_band_pixels']:,}")
            elif len(actual.get('strip_edge_sides',()))==1:
                hint=tr('窄框 · 单边 {0} · 网点 {1} 像素', f"{actual.get('paired_rim_pixels',0):,}", f"{actual.get('strip_phase_pixels',0):,}")
            elif actual.get('paired_rim_pixels') or actual.get('strip_phase_pixels'):
                hint=tr('窄框 · 边缘 {0} · 网点 {1} 像素', f"{actual.get('paired_rim_pixels',0):,}", f"{actual.get('strip_phase_pixels',0):,}")
            elif actual.get('near_corner_pixels'):
                hint=tr('角部白底 · 修正 {0} 像素', f"{actual['near_corner_pixels']:,}")
            elif actual.get('paper_halo_pixels'):
                hint=tr('白底灰边 · 修正 {0} 像素', f"{actual['paper_halo_pixels']:,}")
            elif actual.get('side_paper_pixels'):
                hint=tr('局部白底 · 修正 {0} 像素', f"{actual['side_paper_pixels']:,}")
            elif actual.get('corner_paper_pixels') and actual.get('phase_regular_pixels') and 'phase_regular_agreement' in actual:
                hint=tr('角部白底 {0} · 自适应同相位', f"{actual['corner_paper_pixels']:,}")
            elif actual.get('corner_paper_pixels'):
                hint=tr('角部白底 · 修正 {0} 像素', f"{actual['corner_paper_pixels']:,}")
            elif actual.get('phase_regular_pixels') and 'phase_regular_agreement' in actual:
                hint=tr('自适应同相位滤波')
            elif actual.get('near_phase_samples') and actual.get('phase_regular_pixels'):
                hint=tr('近邻同相位 · 修正 {0} 像素', f"{actual['phase_regular_pixels']:,}")
            elif actual.get('paper_edge_pixels'):
                hint=tr('白底边缘 · 修正 {0} 像素', f"{actual['paper_edge_pixels']:,}")
            elif actual.get('gradient_edge_pixels'):
                hint=tr('渐变网点边缘 · 修正 {0} 像素', f"{actual['gradient_edge_pixels']:,}")
            elif actual.get('narrow_edge_pixels'):
                hint=tr('同相位边缘 · 窄暗带 {0} 像素', f"{actual['narrow_edge_pixels']:,}")
            elif actual.get('pale_rim_pixels'):
                hint=tr('浅网点边缘 · {0} 像素', f"{actual['pale_rim_pixels']:,}")
            elif actual.get('white_pixels') and requested==surfaces.GRID:
                label=tr('白区降噪') if actual.get('noisy_white_pixels') else tr('白区提亮')
                hint=tr('{0} · 调整 {1} 个像素', f'{label}', f"{actual['white_pixels']:,}")
            elif (requested==surfaces.GRID and actual.get('phase_edge_pixels')
                  and actual.get('segment_pixels')):
                hint=tr('分段 {0} · 同相位 {1} 像素', f"{actual['segment_pixels']:,}", f"{actual['phase_edge_pixels']:,}")
            elif actual.get('phase_edge_pixels'):
                hint=tr('同相位边缘 · 追加修正 {0} 个像素', f"{actual['phase_edge_pixels']:,}")
            elif actual.get('segment_pixels'):
                hint=tr('分段边缘 · 已调整 {0} 个像素', f"{actual['segment_pixels']:,}")
            elif actual.get('white_pixels'):
                hint=tr('白区已提亮 · 平均 +{0} 灰度', f"{actual['white_mean_lift']:.1f}")
            elif actual.get('period_fallback'):hint=tr('未检出稳定网点，回退平涂')
            elif len(actual.get('screen_local_periods',()))>1:hint=tr('局部周期 ')+ ' / '.join(f'{p:.2f}' for p in actual['screen_local_periods'])+' px'
            elif actual.get('screen_route')=='local':hint=tr('局部网点 · 其余区域保留平涂')
            elif actual.get('period_px'):
                hint=tr('网点 · 实测 {0} px', f"{actual['period_px']:.3f}")
                if actual.get('inverse_sides'):
                    hint=tr('{0} px · 精细反算 {1} 条边', f"{actual['period_px']:.3f}", f"{actual['inverse_sides']}")
                elif actual.get('tone_clip_pixels') or actual.get('tone_rim_pixels'):
                    hint=tr('{0} px · 标准边缘', f"{actual['period_px']:.3f}")
        elif actual and requested=='smart':
            if actual['opacity_used']==0:hint=tr('不透明度为零，保留原图')
            elif actual.get('period_fallback'):hint=tr('网点证据不足，沿用平涂')
            elif actual['surface_used']=='screen':hint=tr('实测 {0} px · 沿用 5.5', f"{actual['period_detected_px']:.3f}")
            elif actual.get('screen_gain_pixels'):hint=tr('网点优选 · 振幅校正上限 +{0}%', f"{(actual['screen_gain'] - 1) * 100:.1f}")
            else:hint=tr('网点优选 · 保留原振幅')
        elif actual and requested=='adaptive':
            if actual.get('period_fallback'):hint=tr('未检出稳定网点，沿用平涂')
            elif actual['opacity_used']==0:hint=tr('不透明度为零，保留原图')
            elif actual.get('screen_filtered_pixels'):hint=tr('自适应网点 · 周期 {0} px', f"{actual['period_px']:.2f}")
            else:hint=tr('自适应网点 · 未额外降噪')
        elif actual and actual.get('period_fallback'):hint=tr('网点周期不明确，使用默认 4 px')
        elif actual and requested=='auto':
            hint=tr('自动判断 · ')+(tr('网点恢复') if actual.get('period_px') else tr('平涂，局部纹理微调') if actual.get('phase_pixels') else tr('平涂恢复'))
        if actual and actual.get('algorithm')=='simple':hint=tr('超大框 · 分块反算，不增强网点')
        if r.color_page:
            hint=tr('彩色 · 自动估计墨色和透明度')
            if actual:
                p=actual.get('period_px')
                if actual.get('color_skip')=='large':hint=tr('选区过大，请拆成小框')
                elif actual.get('color_skip'):hint=tr('参考不足，请手动调不透明度')
                elif not actual.get('opacity_used'):hint=tr('不透明度为零，保留原图')
                elif actual.get('color_small'):hint=tr('彩色 · 小框联合测光')
                elif actual.get('color_local_samples'):
                    hint=tr('彩色 · 局部校色 + 网纹保留' if p and (actual.get('color_seam') or actual.get('color_ringing')) else '彩色 · 局部色差校准')
                elif not actual.get('color_toned'):hint=tr('彩色 · 局部 RGB 反算')
                else:hint=tr('彩色 · 网点 {0} px', f'{p:.3f}') if p else tr('彩色 · 渐变与线稿')
        elif actual and actual.get('small_tone'):
            hint=tr('黑白 · 小框联合测光')
        self.fine_hint.config(text=hint)
        op=r.override
        value=op if op is not None else (actual['opacity_used'] if actual else r.estimate if r.estimate is not None else .48)
        screen=''
        if actual:
            p=actual['period_px']
            screen=tr('网点 {0} px', f'{p}') if p else tr('分块') if actual['algorithm']=='simple' else tr('平涂')
            if r.color_page:screen=tr('彩色 {0} px', f'{p:.3f}') if p else tr('彩色')
            if actual.get('surface_used')=='adaptive':screen=tr('自适应 {0} px', f'{p:.2f}')
            if actual.get('surface_used')=='smart':screen=tr('优选 {0} px', f'{p:.2f}')
            if actual.get('surface_used') in surfaces.INVERSE:
                periods=actual.get('screen_local_periods',())
                screen=tr('{0} 组网纹', f'{len(periods)}') if len(periods)>1 else tr('网点 {0} px', f'{p:.3f}') if p else tr('局部网点')
            if actual.get('screen_route')=='5.5':screen=f'5.5 · {p} px'
        elif r.score is not None:screen=tr('评分 {0}', f'{r.score * 100:.1f}')
        self.readout.config(text=self.layer_readout(r,screen))
        mode=tr('手动') if op is not None else (tr('自动') if actual else tr('预估'))
        self.alpha_text.config(text=tr('不透明度  {0}%  {1}', f'{value * 100:.1f}', f'{mode}'))
        self.silent=True
        self.display_alpha=round(value*100,1)
        self.alpha.set(self.display_alpha)
        self.silent=False

    def from_list(self,event):
        if self.busy or not self.im or not self.list.curselection():return
        i=self.list.curselection()[0]-1
        self.draw=False
        if i<0:
            self.sel=None
            self.fit()
        elif i<len(self.regions):
            self.sel=i
            self.fit(self.regions[i])
        self.select_ui()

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

    def queue_live(self):
        """只为最后确认的选区安排预览。编辑、缩放、翻页都不等待后台任务。"""
        if self.live_wait:
            self.root.after_cancel(self.live_wait)
            self.live_wait=None
        if self.mode!='edit' or not self.im or not self.regions or self.regions in self.results:
            return
        if self.live_job or self.busy or self.live_error==self.regions:return
        self.live_wait=self.root.after(85,self.begin_live)

    def active_pipeline(self):
        if self.batch_page:
            return getattr(self.batch_page[0], 'pipeline', surfaces.CURRENT_FLOW)
        return surfaces.CURRENT_FLOW

    def begin_live(self):
        self.live_wait=None
        if self.mode!='edit' or self.busy or self.live_job or not self.regions or self.regions in self.results:return
        image,items=self.im,self.regions
        choice=self.block_type
        clean=self.clean_strength
        surface=self.surface
        pipeline=self.active_pipeline()
        out=queue.SimpleQueue()
        self.live_job=out
        def compute():
            try:out.put((repair.restore(image,items,block_type=choice,clean_strength=clean,surface=surface,pipeline=pipeline),None))
            except Exception as exc:out.put((None,str(exc) or type(exc).__name__))
        def receive():
            try:render,problem=out.get_nowait()
            except queue.Empty:
                self.root.after(30,receive)
                return
            self.live_job=None
            if self.im is image and self.regions==items and self.mode=='edit' and self.block_type==choice and self.clean_strength==clean and self.surface==surface and self.active_pipeline()==pipeline:
                if problem:
                    self.live_error=items
                    self.msg(tr('预览未完成。')+problem)
                else:
                    self.live_error=None
                    self.remember(render)
                    if not self.drag and not self.busy and self.slider_start is None and not self.tuning:
                        self.controls()
                        self.describe()
                self.draw_right()
            self.queue_live()
        threading.Thread(target=compute,daemon=True).start()
        self.root.after(30,receive)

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
        title,note,color=(self.type_label() if self.comparing() else tr('修复预览')),tr('已同步'),MINT
        if self.comparing() and self.compare_kind=='unclean':title=tr('净化后 · {0}%', f'{self.clean_strength}')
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
            title=tr('原图') if self.temp else self.compare_label(self.compare_kind)
            pic=self.im if self.temp or self.baseline is None else self.baseline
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
        sw,sh=self.size()
        for i,r in enumerate(self.regions):
            current=i==self.sel and not self.draw
            if current and self.drag and self.drag.get('candidate') is not None:
                r=self.drag['candidate']
            pts=self.screen(np.asarray(r.outline()))
            if not current and ((pts.max(0)<0).any() or (pts.min(0)>self.size()).any()):continue
            col=GOLD if current else (WARN if r.score is not None and r.score<.8 else MINT)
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

    def hit(self,e):
        if self.mode!='edit' or self.temp or self.draw:return None
        p=self.image_xy(e)
        if self.valid():
            r=self.regions[self.sel]
            q=frames.points(r,self.target)
            distances=np.linalg.norm(self.screen(np.asarray(q))-[e.x,e.y],axis=1)
            j=int(distances.argmin())
            if distances[j]<=min(6.,max(3.5,min(r.h,r.w)*self.zoom*.36)):return ('vertex',self.sel,j)
            if math.dist((e.x,e.y),self.rotation_handle(r)[1])<9:return ('rotate',self.sel)
            nearest=min((math.dist(p,poly.project(p,a,b)),j) for j,(a,b) in enumerate(poly.edges(q)))
            if nearest[0]*self.zoom<=min(4.5,max(2.5,min(r.h,r.w)*self.zoom*.33)):return ('edge',self.sel,nearest[1])
            if self.target!='both' and frames.within(r,p,self.target):return ('move',self.sel)
        hits=[(r.w*r.h,i) for i,r in enumerate(self.regions) if frames.within(r,p,self.target)]
        # 等大的框局部重叠时，优先拖动刚选中的副本。
        if hits:return ('move',min(hits,key=lambda hit:(hit[0],hit[1]!=self.sel))[1])
        if self.target=='inner':
            for i,r in enumerate(self.regions):
                if r.inside(p):return ('select',i)
        for i,x,y in self.labels:
            if abs(e.x-x)<=14 and abs(e.y-y)<=10:return ('badge',i)
        return None

    def hover(self,e):
        if not self.im or self.busy or self.drag:return
        m=self.hit(e)
        cursor='crosshair' if self.draw else ('arrow' if not m else {
            'rotate':'exchange','move':'fleur','select':'hand2','vertex':'crosshair','edge':'hand2','badge':'hand2'}[m[0]])
        self.canvas.config(cursor=cursor)

    def reset_shape(self):
        if self.busy or not self.valid():return
        r=self.regions[self.sel]
        if self.target=='inner':
            if r.inner_vertices:
                self.change_one(replace(r,inner_vertices=()))
                self.msg(tr('已还原内框为矩形，外框保持不变。Ctrl+Z 可恢复。'))
            else:
                self.change_one(frames.inner_shape(r,frames.inner(r)))
                self.msg(tr('已切换为自由改形。可独立拖角点、双击绿线加点。'))
        elif r.vertices:
            candidate=frames.reset_outer(r)
            if frames.usable(candidate,self.im.size):
                self.change_one(candidate)
                self.msg(tr('已按当前内框重建矩形外框。Ctrl+Z 可恢复。'))
            else:self.msg(tr('外框超出有效范围，已保留当前轮廓。'))

    def double(self,e):
        if self.busy or not self.im or self.temp:return
        m=self.hit(e)
        if m is None and self.mode=='edit' and not self.draw:
            self.drag=None
            p=self.image_xy(e)
            if np.all(p>=0) and np.all(p<self.im.size):
                self.canvas.focus_set()
                self.local_click(p)
                return 'break'
        if not m or m[0]!='edge':
            return self.down(e)
        self.drag=None
        r=self.regions[m[1]]
        q=list(frames.points(r,self.target))
        j=m[2]
        point=poly.project(self.image_xy(e),q[j],q[(j+1)%len(q)])
        q.insert(j+1,point)
        candidate=frames.contour(r,q,self.target)
        if not frames.usable(candidate,self.im.size):
            self.msg(tr('离已有顶点太近，请放大后在边的中间双击。'))
            return
        self.change_one(candidate)
        self.msg(tr('已添加顶点，当前共 {0} 个。拖动方点改变轮廓，右键点方点删除。', f'{len(q)}'))
        return 'break'

    def right_down(self,e):
        if self.busy or not self.im:return
        m=self.hit(e)
        if not m or m[0]!='vertex':return self.pan(e)
        self.drag=None
        r=self.regions[m[1]]
        q=list(frames.points(r,self.target))
        if len(q)<=3:
            self.msg(tr('每层轮廓至少要有三个顶点。Delete 会删除整个选区。'))
            return
        q.pop(m[2])
        candidate=frames.contour(r,q,self.target)
        if not frames.usable(candidate,self.im.size):
            self.msg(tr('删除后边线会交叉或选区过小，保留原顶点。'))
            return
        self.change_one(candidate)
        self.msg(tr('已删除顶点，还剩 {0} 个。Ctrl+Z 可撤销。', f'{len(q)}'))

    def toggle_draw(self):
        if self.busy or not self.im:return
        new=not self.draw
        self.switch('edit')
        self.draw=new
        self.controls()
        self.overlay()
        self.canvas.focus_set()
        self.msg(tr('拖出绿色内框，黄色外框自动留边。I 调内框，O 调外框。') if new else tr('已切回双击补框模式。'))

    def pan(self,e):
        if self.busy or not self.im:return
        self.canvas.focus_set()
        self.drag=dict(op='pan',offset=self.origin.copy(),pos=np.array([e.x,e.y]))
        self.canvas.config(cursor='fleur')

    def down(self,e):
        if self.busy or not self.im or self.temp:return
        self.canvas.focus_set()
        p=self.image_xy(e)
        inside=np.all(p>=0) and np.all(p<self.im.size)
        if self.draw:
            if inside:self.drag=dict(op='new',pos=p)
            return
        m=self.hit(e)
        if not m:
            self.pan(e)
            if self.mode=='edit' and inside:self.drag['tap']=p
            return
        op,i=m[:2]
        self.sel=i
        self.select_ui()
        self.overlay()
        if op=='select':return
        if op=='badge':
            self.fit(self.regions[i])
            return
        self.drag=dict(op=op,pos=p,initial=self.regions[i],handle=m[2:])
        self.msg(frames.HELP[self.target])

    def motion(self,e):
        d=self.drag
        if not d:return
        if d['op']=='pan':
            offset=np.array([e.x,e.y])-d['pos']
            if 'tap' in d:
                if np.linalg.norm(offset)<4:return
                d.pop('tap')
            self.origin=np.clip(d['offset']+offset,24-self.zoom*np.asarray(self.im.size),self.size()-24)
            self.refresh()
            return
        p=self.image_xy(e)
        a=d['pos']
        if np.linalg.norm(p-a)*self.zoom<2.5:
            d['candidate']=None
            d['invalid']=False
            self.overlay()
            return
        if d['op']=='new':
            p=np.clip(p,0,self.im.size)
            w,h=abs(p-a)
            from refit import allow_rim
            r=allow_rim(Region(*map(float,(p+a)/2),float(w),float(h)))
        else:
            base=d['initial']
            if d['op']=='move':
                r=frames.move(base,p-a,self.im.size,self.target)
            elif d['op']=='rotate':
                center=frames.pivot(base,self.target)
                delta=p-center
                ref=a-center
                angle=math.degrees(math.atan2(delta[1],delta[0])-math.atan2(ref[1],ref[0]))
                if e.state&1:
                    start=0. if self.target=='outer' else base.angle
                    angle=round((start+angle)/15.)*15.-start
                r=frames.turn(base,angle,self.target)
            else:
                r=frames.resize(base,d['op'],d['handle'][0],p-a,self.im.size,self.target)
        d['invalid']=not frames.valid(r,self.im.size)
        d['candidate']=r
        self.overlay()
        if d['invalid']:
            self.readout.config(text=tr('轮廓有交叉或选区太小\n松开将保留原形状'))
        else:
            if d['op']=='new':self.readout.config(text=tr('手绘矩形 · {0} × {1} px', f'{r.w:.1f}', f'{r.h:.1f}'))
            else:self.readout.config(text=self.layer_readout(r))

    def up(self,e):
        d=self.drag
        if not d:return
        if d['op']=='pan' and 'tap' not in d:
            self.drag=None
            self.controls()
            self.describe()
            return
        self.motion(e)
        self.drag=None
        if 'tap' in d:
            self.sel=None
            self.select_ui()
            self.overlay()
            return
        r=d.get('candidate')
        if d['op']=='new':
            if r is None or min(r.w,r.h)<3:
                self.msg(tr('拖动至少 3 × 3 个原图像素才能新增框。按 Esc 取消。'))
                self.overlay()
                self.describe()
                return
            self.draw=False
            self.commit(self.regions+(replace(r,method=self.default_method),),len(self.regions))
            self.msg(frames.HELP[self.target])
        elif r is not None and frames.usable(r,self.im.size):
            self.change_one(r)
            self.msg({'inner':tr('已调整内框，外框保持原位。'),'outer':tr('已调整外框，内框保持原位。'),'both':tr('选区已更新。')}[self.target]+tr('右侧自动预览，Ctrl+Z 撤销。'))
        else:
            if r is not None:self.msg(tr('轮廓交叉或没有覆盖有效像素，已保留原选区。'))
            self.controls()
            self.overlay()
            self.describe()

    def snapshot(self):
        return (self.regions,self.sel)

    def commit(self,new,index,keep_mode=False):
        new=bookmode.bind_color(new,self.book_color)
        if self.busy or self.regions==new:return
        self.undo.append(self.snapshot())
        self.undo=self.undo[-80:]
        self.redo.clear()
        self.live_error=None
        self.regions,self.sel=new,index
        self.schedule_save()
        self.draw=False
        single=not self.dual()
        if not keep_mode:self.mode='edit'
        if single and not keep_mode:self.fit(self.regions[self.sel] if self.valid() else None)
        self.rebuild()
        if keep_mode and self.mode=='fixed':self.defer_preview()

    def change_one(self,r,keep_mode=False):
        if self.valid():
            i=self.sel
            self.commit(self.regions[:i]+(r,)+self.regions[i+1:],i,keep_mode)

    def duplicate(self):
        if (self.busy or not self.im or self.temp or self.drag or self.tuning
                or self.slider_start is not None or self.mode=='original'):return
        if not self.valid():
            self.msg(tr('请先在编辑框视图点选目标，选中后边框会变为黄色。'))
            return
        source=self.sel
        copy=frames.duplicate(self.regions[source],self.regions,self.im.size)
        if copy is None:
            self.msg(tr('画布内没有空间放置副本，请先缩小选框。'))
            return
        self.target='both'
        # 放大编辑时让副本保持可见，不改变当前缩放比例。
        if self.dual():
            lo,hi=frames.span(copy)
            center=self.screen((lo+hi)*.5)
            room=self.size()
            if np.any(center<12) or np.any(center>room-12):
                self.origin+=room*.5-center
        self.commit(self.regions+(copy,),len(self.regions))
        self.canvas.focus_set()
        self.msg(tr('已将 {0} 号框复制为 {1} 号框。拖动副本调整位置，Ctrl+Z 撤销。',f'{source+1:02d}',f'{self.sel+1:02d}'))

    def delete(self):
        if self.busy or not self.im:return
        if not self.valid() or self.mode=='original':
            self.msg(tr('请先在编辑框视图点选目标，选中后边框会变为黄色。'))
            return
        i=self.sel
        self.drag=None
        self.commit(self.regions[:i]+self.regions[i+1:],None)
        self.msg(tr('已删除 {0} 号框。Ctrl+Z 可恢复，原图没有改动。', f'{i + 1:02d}'))

    def history(self,forward):
        stack=self.redo if forward else self.undo
        if not stack or self.busy:return
        (self.undo if forward else self.redo).append(self.snapshot())
        self.live_error=None
        self.regions,self.sel=stack.pop()
        self.bind_book_color()
        self.schedule_save()
        single=not self.dual()
        self.mode='edit'
        if single:self.fit(self.regions[self.sel] if self.valid() else None)
        self.drag=None
        self.draw=False
        self.rebuild()
        self.msg(tr('已重做。') if forward else tr('已撤销。'))

    def turn(self,angle):
        if not self.valid() or self.busy or self.mode=='original':return
        r=self.regions[self.sel]
        r=frames.turn(r,angle,self.target)
        if frames.usable(r,self.im.size):self.change_one(r)
        else:self.msg(tr('旋转后选区不在画面内，已保留原位置。'))

    def toggle_ink(self):
        if self.active_type()!='edge' or self.busy or not self.valid():return
        r=self.regions[self.sel]
        self.change_one(replace(r,line_strength=0 if r.line_strength else 100),True)

    def toggle_fine(self):
        if self.busy or not self.valid() or self.mode=='original':return
        r=self.regions[self.sel]
        self.change_one(replace(r,fine=not r.fine),True)
        self.msg(tr('已关闭本框的斜纹微调。') if r.fine else tr('已允许本框自动检查斜纹。'))

    def opacity(self,value):
        if self.busy or not self.valid() or self.mode=='original':return
        self.change_one(replace(self.regions[self.sel],override=value),True)
        self.msg(tr('已恢复自动估算。') if value is None else tr('不透明度已调整。预览将自动更新。'))

    def change_edge(self,value):
        if self.valid() and not self.busy and self.mode!='original':
            self.change_one(replace(self.regions[self.sel],edge_strength=max(0,min(100,int(value)))),True)

    def slide_detail(self,e):
        slider=self.detail_slider
        if str(slider['state'])=='disabled' or not self.valid():return 'break'
        self.tuning=e.type in (tk.EventType.ButtonPress,tk.EventType.Motion)
        if e.type==tk.EventType.MouseWheel:
            value=self.detail_value.get()+(1 if e.delta>0 else -1)
        else:
            low,high=slider.coords(0)[0],slider.coords(100)[0]
            value=round((e.x-low)*100/max(1,high-low))
        value=max(0,min(100,value))
        self.detail_value.set(value)
        self.detail_text.config(text=tr('精修 {0}%', f'{value}'))
        if e.type in (tk.EventType.ButtonRelease,tk.EventType.MouseWheel):
            self.change_one(replace(self.regions[self.sel],blend_strength=value),True)
        return 'break'

    def slide_edge(self,e):
        if str(self.edge_slider['state'])=='disabled':return 'break'
        self.tuning=e.type in (tk.EventType.ButtonPress,tk.EventType.Motion)
        low=self.edge_slider.coords(0)[0]
        high=self.edge_slider.coords(100)[0]
        value=max(0,min(100,round((e.x-low)*100/max(1,high-low))))
        self.edge_value.set(value)
        self.edge_text.config(text=tr('分区恢复强度   {0}%', f'{value}'))
        if e.type==tk.EventType.ButtonRelease:
            self.change_edge(value)
        return 'break'

    def wheel_edge(self,e):
        if str(self.edge_slider['state'])!='disabled':
            self.change_edge(self.edge_value.get()+(1 if e.delta>0 else -1))
        return 'break'

    def slider_begin(self,_):
        self.slider_start=self.snapshot() if not self.busy and self.valid() else None

    def slider_change(self,*args):
        if self.silent or self.busy or not self.valid() or self.mode=='original':return
        if abs(self.alpha.get()-getattr(self,"display_alpha",-1))<.0001:return
        value=round(float(self.alpha.get())/100.,5)
        if self.slider_start is not None:
            self.alpha_text.config(text=tr('不透明度  {0}%  手动', f'{value * 100:.1f}'))
        else:
            self.opacity(value)

    def slider_end(self,_):
        if self.slider_start is not None:
            self.slider_start=None
            if abs(self.alpha.get()-getattr(self,"display_alpha",-1))<.0001:
                self.describe()
                return
            self.opacity(round(self.alpha.get()/100.,5))

    def defer_preview(self):
        if self.pending:self.root.after_cancel(self.pending)
        def later():
            self.pending=None
            if self.mode=='fixed' and not self.busy:
                if self.slider_start is None:self.preview()
                else:self.defer_preview()
        self.pending=self.root.after(180,later)

    def release_space(self,_=None):
        if self.temp:
            self.temp=False
            self.refresh()

    def show_help(self):
        if not self.busy:return help_dialog.show(self.root,FONT)

    def key(self,e):
        if self.busy or self.root.grab_current() is not None:return
        k=e.keysym.lower()
        if k=='f1':
            self.show_help()
            return 'break'
        if e.widget is self.typebar.clean_slider and k in ('left','right','up','down','home','end'):return
        if e.state&4:
            if k=='z':self.history(bool(e.state&1))
            elif k=='d':self.duplicate()
            elif k=='y':self.history(True)
            elif k=='o':self.open()
            elif k=='b':self.batch()
            elif k=='l':self.open_book()
            elif k=='s':
                if e.state&1:self.export()
                else:self.save_now()
            else:return
            return 'break'
        if not self.im:return
        if k in ('prior','next','kp_prior','kp_next'):
            self.turn_page(-1 if k in ('prior','kp_prior') else 1)
        elif self.comparing() and k in ('left','right'):
            self.turn_page(-1 if k=='left' else 1)
        elif k in ('delete','backspace','kp_delete'):self.delete()
        elif k in frames.KEYS:self.select_target(frames.KEYS[k])
        elif k=='n':self.toggle_draw()
        elif k=='a':self.auto_select()
        elif k=='escape':
            self.drag=None
            self.draw=False
            self.sel=None
            self.switch('edit')
            self.fit()
        elif k=='space':
            if not self.temp and self.mode!='original':
                self.temp=True
                self.refresh()
        elif k in ('left','right','up','down') and self.valid() and self.mode=='edit':
            if e.widget in (self.slider,self.list):return
            delta={'left':(-1,0),'right':(1,0),'up':(0,-1),'down':(0,1)}[k]
            r=self.regions[self.sel]
            moved=frames.move(r,np.array(delta)*(.1 if e.state&1 else 1.),self.im.size,self.target)
            if frames.usable(moved,self.im.size):self.change_one(moved)
        else:return
        return 'break'

    def switch(self,mode):
        if self.busy or not self.im:return
        old_size=self._view_size
        center=(np.asarray(old_size)/2-self.origin)/self.zoom if old_size else None
        self.mode=mode
        if center is not None and tuple(self.size())!=old_size:
            fitted=min((np.asarray(old_size)-12).clip(1)/np.asarray(self.im.size))
            if abs(fitted-self.zoom)<.001:self.fit()
            else:self.origin=self.size()/2-self.zoom*center
        self.draw=False
        self.temp=False
        self.drag=None
        self.select_ui()
        self.refresh()
        self.queue_live()
        self.msg({'edit':frames.HELP[self.target] if self.valid() else tr('双击色块生成选框，双击外框边线加点，右键点方点删除。'),
                  'original':tr('正在查看原图。点“双栏编辑”继续校正。'),
                  'fixed':tr('修复预览。按住空格对照原图，松开恢复。')}[mode])

    def work(self,message,job,callback):
        if self.busy:return
        if self.pending:
            self.root.after_cancel(self.pending)
            self.pending=None
        self.busy=True
        self.drag=None
        self.temp=False
        self.list.configure(state='disabled')
        self.controls()
        self.msg(message)
        def worker():
            try:self.queue.put((True,job()))
            except Exception as exc:self.queue.put((False,str(exc)))
        def poll():
            try:ok,data=self.queue.get_nowait()
            except queue.Empty:
                self.root.after(40,poll)
                return
            self.busy=False
            self.list.configure(state='normal')
            self.controls()
            if ok:callback(data)
            else:
                self.mode='edit'
                self.rebuild()
                self.msg(data)
                messagebox.showerror(tr('未完成'),data,parent=self.root)
            self.queue_live()
        threading.Thread(target=worker,daemon=True).start()
        self.root.after(40,poll)

    def remember(self,result):
        if len(self.results)>=2 and self.regions not in self.results:
            del self.results[next(iter(self.results))]
        self.results[self.regions]=result
        self.last_result=result[0]

    def preview(self,compare=None,view=None,kind=None):
        if self.regions and all(r.color_page for r in self.regions):compare=False
        if self.busy or not self.im:return
        pair=self.comparing() if compare is None else compare
        image,items=self.im,self.regions
        kind=kind or self.compare_kind
        choice=self.block_type
        clean=self.clean_strength
        surface=self.surface
        pipeline=self.active_pipeline()
        base_key=(choice,kind,items,clean,surface,pipeline)
        cached=self.results.get(items)
        old=self.baseline if base_key==self.baseline_key else None
        def calculate():
            result=cached if cached is not None else repair.restore(image,items,block_type=choice,clean_strength=clean,surface=surface,pipeline=pipeline)
            reference=old
            if pair and reference is None:
                if kind=='unclean':
                    reference=repair.restore(image,items,block_type=choice,clean_strength=0,surface=surface,pipeline=pipeline)[0]
                elif kind in ('other','uniform'):
                    # 每个框临时对调自己的实际类型，导出和撤销记录保持原样。
                    alt=bookmode.opposite(choice) if kind=='other' else 'uniform'
                    boxes=tuple(replace(r,block_type_override=bookmode.opposite(bookmode.requested(r,choice))
                                if kind=='other' else None) for r in items)
                    reference=repair.restore(image,boxes,block_type=alt,clean_strength=clean,surface=surface,pipeline=pipeline)[0]
                elif kind=='adaptive':
                    reference=repair.restore(image,tuple(replace(r,method=kind) for r in items),block_type=choice,clean_strength=clean,surface=surface,pipeline=pipeline)[0]
                else:
                    reference=repair.restore(image,items,block_type=choice,lines=False,classic=True,surface=surface,pipeline=pipeline)[0]
            return result,reference
        def done(pair_result):
            rend,reference=pair_result
            if pair:self.baseline_key,self.baseline=base_key,reference
            self.remember(rend)
            self.compare_kind=kind
            self.compare=pair
            self.switch('fixed')
            if view is not None:
                center,zoom=view
                self.zoom=zoom
                self.origin=self.size()/2-self.zoom*np.asarray(center)
                self.refresh()

            if not self.regions:self.msg(tr('尚未选框。编辑时双击色块或按 N 手绘。'))
            elif any(i.get('color_skip') for i in rend[1]):self.msg(tr('部分框缺少参照或选区过大，已保留原图。可选中框查看详情。'))
            elif pair:
                name=self.compare_label(kind)
                self.msg(tr('左侧为{0}，右侧为当前结果。按住空格查看原图，左右键翻页。', f'{name}'))
            elif any(i['algorithm']=='simple' for i in rend[1]):self.msg(tr('超大框使用分块反算。'))
        if cached is not None and (not pair or old is not None):
            done((cached,old))
        else:
            self.work(tr('正在从原图修复 {0} 个区域…', f'{len(items)}'),calculate,done)

    def auto_select(self):
        if self.busy or not self.im or self.drag or self.slider_start is not None or self.tuning:return
        image,existing,scanner=self.im,self.regions,self.scanner
        self.switch('edit')
        def done(data):
            found,held=data
            if self.im is not image or self.regions!=existing:return
            if held:self.withheld=held
            if found:
                self.commit(existing+tuple(replace(t,method=self.default_method) for t in found),len(existing))
                self.fit()
                self.canvas.focus_set()
                note=tr('自动添加 {0} 个框，已保留原有 {1} 个框。请核对后导出，Ctrl+Z 撤销本次添加。', f'{len(found)}', f'{len(existing)}')
            else:
                note=tr('没有发现可新增的色块。可双击漏掉的色块，或按 N 手绘。')
            if held:
                self.schedule_save()
                self.rebuild()
                note+=tr(' 另有 {0} 个待定框。', f'{len(available(held, self.regions))}')
            if found and any(r.score is not None and r.score<.8 for r in found):note+=tr(' 橙框请优先复核。')
            self.msg(note)
        if self.book_color:
            import color_restore
            self.work(tr('正在检测本页彩色色块…'),lambda:color_restore.scan(image,existing,scanner,sys.modules[__name__]),done)
        else:
            self.work(tr('正在扫描当前页并贴合黑条边缘…'),lambda:scan_more(image,existing,scanner),done)

    def local_click(self,p):
        for i,r in enumerate(self.regions):
            if r.inside(p):
                self.draw=False
                self.sel=i
                self.select_ui()
                self.fit(r)
                return
        from manual_pick import pick
        image=self.im
        def add(result):
            r,source=result
            if r is None:return
            self.commit(self.regions+(replace(r,method=self.default_method),),len(self.regions))
            if source=='manual':
                self.msg(tr('边缘不清晰，已放置手动框。请拖动边线调整大小和位置，Ctrl+Z 可撤销。'))
            elif source=='local':
                self.msg(tr('已按双击处的局部轮廓补框，请核对边缘。Ctrl+Z 可撤销。'))
            else:
                self.msg(tr('已添加选框。')+frames.HELP[self.target])
        self.work(tr('正在双击位置附近查找边缘…'),lambda:pick(self.detection_view(image),p,Region),add)

    def snap_selected(self):
        if self.busy or not self.valid() or self.target=='outer':return
        r=self.regions[self.sel]
        if r.inner_vertices or (r.vertices and self.target!='inner'):return
        def done(new):
            if self.target=='inner':new=frames.anchor(r,new)
            if not frames.usable(new,self.im.size):
                self.msg(tr('未找到有效边界，保留原选区。'))
                return
            self.change_one(new)
            self.msg(tr('已贴合附近边缘。请核对位置，Ctrl+Z 可恢复。'))
        self.work(tr('正在选区附近重新检测…'),lambda:snap(self.detection_view(self.im,r),frames.plain(r)),done)

    def leave(self):
        return self.flush_draft(alert=True)

    def batch(self):
        if self.busy or not self.flush_draft(alert=True):return
        if self.batch_window is None:
            from batch_window import BatchWindow
            self.batch_window=BatchWindow(self,sys.modules[__name__])
        self.batch_window.show()

    def close(self, *, restart=False):
        if self.batch_window and (self.batch_window.running or self.batch_window.importing):
            self.batch_window.show()
            self.batch_window.notify(tr('请先取消标注导入。') if self.batch_window.importing else tr('请先暂停标注，再退出程序。') if self.batch_window.annotating else tr('请先暂停导出，再退出程序。'))
            return
        if self.busy:
            self.msg(tr('正在处理，请完成后关闭。'))
            return
        if not self.flush_draft():
            if restart:
                messagebox.showerror(product.TITLE, tr('自动保存失败。')+self.save_problem, parent=self.root)
                return
            if not messagebox.askyesno(tr('标注尚未保存'),tr('自动保存失败。')+self.save_problem+tr('\n仍要放弃此页未保存的修改并退出吗？'),parent=self.root):return
        if self.batch_window and not self.batch_window.allow_discard():
            self.batch_window.show()
            return
        if restart:
            try:
                language_menu.restart(self)
            except OSError as exc:
                messagebox.showerror(product.TITLE,str(exc),parent=self.root)
                return
        if self.batch_window and self.batch_window._paint:
            self.batch_window.top.after_cancel(self.batch_window._paint)
            self.batch_window._paint=None
        for handle in (self.pending,self._resize_id):
            if handle:self.root.after_cancel(handle)
        if self.live_wait:self.root.after_cancel(self.live_wait)
        self.live_wait=None
        if self.live_job:
            self.mode='closing'
            self.root.withdraw()
            def finish():
                if self.live_job:self.root.after(35,finish)
                else:self.root.destroy()
            finish()
        else:self.root.destroy()

    def open(self):
        if self.busy:return
        f=filedialog.askopenfilename(title=tr('打开原始漫画页'),filetypes=[(tr('图片'),'*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff'),(tr('所有文件'),'*')])
        if not f or not self.leave():return
        self.mark_directory=None
        self.previous_marks={}
        self.load(Path(f))

    @staticmethod
    def folder_pages(path):
        # 只枚举同层图片，排序方式与批量处理一致。枚举权限不足时仍可编辑当前页。
        from clean_batch import FORMATS,natural
        try:
            paths=[p for p in path.parent.iterdir() if p.suffix.lower() in FORMATS and p.is_file()]
        except OSError:
            return (path,)
        if path not in paths:paths.append(path)
        return tuple(sorted(paths,key=lambda p:(natural(p.name),p.name)))

    def batch_pages(self,job,index):
        from clean_batch import DONE
        # 进入编辑器时固定列表顺序。保存校正后，即使这页离开筛选结果，仍可顺序翻页。
        if getattr(job,'draft',False):return job.indices
        window=self.batch_window
        if window is not None and window.job is job:
            ids=tuple(int(s) for s in window.tree.get_children())
            if index not in ids:ids=range(len(job.pages))
        else:ids=range(len(job.pages))
        return tuple(i for i in ids if job.pages[i]['status'] in DONE and not job.pages[i].get('missing'))

    def turn_page(self,step):
        if self.busy or self.drag or self.slider_start is not None or not self.im:return
        dest=self.page_pos+step
        if step not in (-1,1) or not 0<=dest<len(self.page_items):return
        def go():
            if self.batch_page is None:
                self.load(self.page_items[dest],position=dest)
            else:
                job,_=self.batch_page
                self.load(None,job,self.page_items[dest],position=dest)
        if self.flush_draft(alert=True):go()

    def load(self,path,job=None,index=None,*,position=None):
        if self.busy:return
        if not self.flush_draft(alert=True):return
        turning=position is not None
        batch=job is not None
        if not batch:path=Path(path).absolute()
        if not turning:self.sample_views={}
        items=self.page_items if turning else (self.batch_pages(job,index) if batch else ())
        cache=self.saved_visits if turning else {}
        mark_dir=self.mark_directory if not batch else None
        previous_index_map=self.previous_marks if not batch else {}
        def read():
            if batch:
                page=job.original(index)
                loaded=job.open_page(sys.modules[__name__],index,withheld=True)
                sha=job.previous[index] if getattr(job,'draft',False) else job.pages[index]['hash']
                return page,loaded,items,items.index(index) if not turning else position,sha,''
            from clean_batch import digest
            pages=items if turning else self.folder_pages(path)
            j=position if turning else pages.index(path)
            direction=1 if j>self.page_pos else -1
            skipped=0
            while True:
                page=pages[j]
                try:
                    sha=digest(page)
                    previous=cache.get(page)
                    reused=previous is not None and previous[0]==sha
                    loaded=(open_rgb(page),previous[1],previous[2]) if reused else (open_rgb(page),(),())
                except (OSError,Image.DecompressionBombError) as exc:
                    if not turning:raise
                    skipped+=1
                    j+=direction
                    if not 0<=j<len(pages):
                        raise OSError(tr('该方向有 {0} 张图片无法读取，已保留当前页。', f'{skipped}')) from exc
                    continue
                note=tr('已跳过 {0} 张无法读取的图片。', f'{skipped}') if skipped else ''
                if reused:note+=tr('已载入本轮浏览中导出的标注。')
                elif previous_index_map and page.resolve() in previous_index_map:
                    try:
                        regions=previous_regions(previous_index_map[page.resolve()],sha,loaded[0].size)
                        loaded=(loaded[0],regions,())
                        note+=tr('已沿用旧批次的 {0} 个选框。可直接切换色块类型，导出另存。', f'{len(regions)}')
                    except (OSError,ValueError,TypeError,KeyError) as exc:
                        note+=str(exc)+tr(' 已跳过旧选框。')
                elif mark_dir:
                    fp=mark_dir/(page.name+'.json')
                    if fp.is_file():
                        doc=json.loads(fp.read_text('utf-8-sig'))
                        if doc.get('source_sha256')==sha:
                            loaded=(loaded[0],decode_marks(doc,loaded[0].size),())
                            note+=tr('已从标注目录载入 {0} 个框，可编辑或按 A 补检。', f'{len(loaded[1])}')
                        else:note+=tr('图片内容与预存标注不符，已跳过。按 A 可重新检测。')
                return page,loaded,pages,j,sha,note
        def done(result):
            page,loaded,self.page_items,self.page_pos,self.page_hash,note=result
            if batch:
                self.clean_strength=job.clean_strength
                self.surface=job.surface
                self.book_color=getattr(job,'book_color',False)
                self.block_type,self.scanner=job.block_type,job.scanner
                if getattr(job,'draft',False):self.default_method=job.method
            elif self.initial_block_type:
                self.block_type=self.initial_block_type
                if self.persist_initial:bookmode.remember(page.parent,self.block_type)
            elif not self.path or self.path.parent!=page.parent or self.batch_page:
                self.block_type=bookmode.read(page.parent)
            if not batch:
                if self.batch_page:self.default_method='local'
                if self.initial_color is not None:self.book_color=self.initial_color
                elif not self.path or self.path.parent!=page.parent or self.batch_page:self.book_color=False
                if self.initial_surface is not None:self.surface=self.initial_surface
                elif not self.path or self.path.parent!=page.parent or self.batch_page:self.surface=surfaces.DEFAULT
            self.initial_block_type=None
            self.persist_initial=False
            self.saved_visits=cache
            self.path=page
            self.batch_page=(job,index) if batch else None
            self.im,self.regions,self.withheld=loaded
            self.results.clear()
            self.baseline=self.baseline_key=None
            self.last_result=None
            self.live_error=None
            self.tuning=False
            self.saved=self.regions
            explicit=bool(not batch and (self.mark_directory or page.resolve() in previous_index_map or tr('标注') in note))
            draft_note=self.connect_page(explicit)
            self.initial_clean=None
            self.initial_surface=None
            self.initial_color=None
            if draft_note:note=draft_note
            if not batch or getattr(job,'draft',False):
                self.surface=surfaces.current(self.surface)
                self.regions,self.withheld=surfaces.promote_page(self.regions,self.withheld)
                self.saved=self.regions
            self.bind_book_color()
            self.saved=bookmode.bind_color(self.saved,self.book_color)
            self.undo.clear()
            self.redo.clear()
            self.sel=None
            self.draw=False
            self.slider_start=None
            self.mode='edit'
            self.compare=False
            self.filename.config(text=page.name if len(page.name)<32 else page.name[:13]+'…'+page.name[-15:])
            self.root.title(f'{product.TITLE}    ·    {page.name}')
            self.fit()
            self.rebuild()
            self.msg(tr('已载入 {0} 个选区。点编号放大，双击边线加点。', f'{len(self.regions)}') if self.regions else tr('按 A 自动选框，或双击色块手动添加。按 N 手绘，双击边线加点。'))
            if batch:
                self.filename.configure(text=tr('第 {0} 页  ·  ', f'{index + 1}')+self.filename['text'])
                if getattr(job,'draft',False):
                    self.msg(tr('修改自动保存。Ctrl+S 确认本页，按 A 仅检测本页，点“返回列表”整本导出。'))
                else:self.msg(tr('复核修改自动保存为本地草稿。Ctrl+S 更新本页并备份原结果。'))
                if self.batch_window is not None and (self.batch_window.job is job or getattr(job,'draft',False)):
                    tree=self.batch_window.tree
                    if tree.exists(str(index)):
                        tree.selection_set(str(index))
                        tree.focus(str(index))
                        tree.see(str(index))
            if self.withheld:
                self.msg(tr('已采用 {0} 个框，另有 {1} 个待定框。点右侧“查看待定框”可逐个核对。', f'{len(self.regions)}', f'{len(self.withheld)}'))
            if note:self.msg(note)
            self.canvas.focus_set()
            if self.focus_frame is not None:
                n,self.focus_frame=self.focus_frame,None
                if 1<=n<=len(self.regions):
                    self.sel=n-1
                    self.select_ui()
                    self.fit(self.regions[self.sel])
                    self.select_target('inner' if self.target=='inner' else 'outer')
                elif not note:self.msg(tr('当前页没有这个编号的选框，已显示整页。'))
                return
            if self.compare_on_load:
                self.compare_on_load=False
                if self.regions and self.block_type=='edge':
                    self.sel=0
                    self.select_ui()
                    self.fit(self.regions[0])
                    self.preview(True,kind='unclean')
                    return
            if page in self.sample_views and reused_page(self,page):
                idx,center,zoom=self.sample_views[page]
                self.sel=min(idx,len(self.regions)-1) if self.regions else None
                self.select_ui()
                if center is None:
                    self.fit(self.regions[self.sel] if self.valid() else None)
                    self.msg(tr('多边形示例。拖白点调整凹口，点“还原矩形”对照，Ctrl+Z 可撤销。'))
                else:
                    self.zoom=zoom
                    self.origin=self.size()/2-self.zoom*np.asarray(center)
                    self.refresh()
                    self.msg(tr('左侧编辑，右侧同步预览。按住空格看原图，Page Up / Page Down 翻页。'))
        def reused_page(editor,page):
            return editor.saved_visits.get(page,(None,))[0]==editor.page_hash
        self.work(tr('正在载入原图及本页标注…') if batch else tr('正在打开原图…'),read,done)



    def review_held(self):
        if self.busy or not self.im:return
        from candidates import review
        review(self,available(self.withheld,self.regions))

    def import_marks(self):
        if self.busy or not self.flush_draft(alert=True):return
        if not self.im:
            self.batch()
            if not self.batch_window.job:self.batch_window.import_marks()
            return
        f=filedialog.askopenfilename(title=tr('导入本页 detections.json 或沿用整本选框 batch.json'),filetypes=[(tr('标注文件'),'*.json')])
        if not f:return
        try:
            doc=json.loads(Path(f).read_text('utf-8-sig'))
            if doc.get('format')=='clean-batch-v1':
                if self.batch_page:raise ValueError(tr('要比较旧批次，请在单页编辑器打开原图后导入 batch.json。'))
                index=previous_index(f,self.path)
                regions=previous_regions(index[self.path.resolve()],self.page_hash,self.im.size)
                regions=tuple(map(surfaces.promote,regions))
                clean=self.saved==self.regions
                self.previous_marks=index
                self.mark_directory=None
                self.saved_visits={}
                self.commit(regions,None)
                self.schedule_save()
                if clean:self.saved=self.regions
                self.switch('edit')
                self.fit()
                self.msg(tr('本页载入 {0} 个框，翻页将沿用旧批次标注。可以切换类型，导出另存。', f'{len(regions)}'))
                return
            if doc.get('source_sha256') and self.page_hash and doc['source_sha256']!=self.page_hash:
                raise ValueError(tr('标注文件与原始图片不匹配。'))
            regions=decode_marks(doc,self.im.size)
            if not self.batch_page or getattr(self.batch_page[0],'draft',False):
                regions=tuple(map(surfaces.promote,regions))
            self.commit(regions,None)
            self.schedule_save()
            self.switch('edit')
            self.fit()
            self.msg(tr('已导入 {0} 个框，保留各框的单独设置。Ctrl+Z 可恢复。', f'{len(regions)}'))
        except Exception as exc:messagebox.showerror(tr('导入失败'),str(exc),parent=self.root)

    def save_batch_page(self,after=None):
        job,i=self.batch_page
        if getattr(job,'draft',False):
            if self.flush_draft(force=True,alert=True):
                self.msg(tr('第 {0} 页已保存 {1} 个框。返回列表可整本导出。', f'{i + 1}', f'{len(self.regions)}'))
                if after:after()
            return
        if not self.flush_draft(alert=True):return
        if self.regions==self.saved:
            self.msg(tr('此页没有未保存的修改。可返回漫画管理，将本页标为已复核。'))
            return
        im,items=self.im,self.regions
        existing=self.results.get(items)
        def done(data):
            rend,warning=data
            self.remember(rend)
            self.saved=items
            self.review_base=job.pages[i]['marks_hash']
            self.badge(tr('批次已更新'))
            self.flush_draft(force=True)
            if not self.save_problem:self.badge(tr('批次已更新'))
            self.describe()
            self.refresh()
            if self.batch_window and self.batch_window.job is job:
                self.batch_window.refresh(i)
                self.batch_window.summary()
            self.msg(warning or tr('第 {0} 页已更新，上一版已备份。点“返回列表”继续复核。', f'{i + 1}'))
            if after is not None:
                if warning:messagebox.showwarning(tr('本页已保存'),warning,parent=self.root)
                after()
        self.work(tr('正在保存本页并保留历史版本…'),
                  lambda:job.manual(sys.modules[__name__],i,im,items,existing),done)

    def export(self,after=None):
        if self.busy or not self.im:return
        if self.batch_page is not None:
            self.save_batch_page(after)
            return
        self.flush_draft()
        folder=filedialog.askdirectory(title=tr('选择位置，将新建结果文件夹'),initialdir=str(self.path.parent))
        if not folder:return
        fmt=self.output_format.get()
        path,im,items=self.path,self.im,self.regions
        dest=folder_for(Path(folder)/path.name)
        existing=self.results.get(items)
        def saved(res):
            loc,rend=res
            self.remember(rend)
            self.saved=items
            self.describe()
            self.saved_visits[path]=(self.page_hash,items,self.withheld)
            self.msg(tr('已导出 {0}    {1}', f'{OPTIONS[fmt]}', f'{loc / result_name(fmt)}'))
            if after is not None:
                after()
                return
            messagebox.showinfo(tr('导出完成'),tr('修复图 {0}、标注图、遮罩和标注数据已保存到\n{1}', f'{result_name(fmt)}', f'{loc}'),parent=self.root)
        expected=self.page_hash
        self.work(tr('正在导出 {0} 和标注数据…', f'{OPTIONS[fmt]}'),lambda:save(path,im,items,dest,existing,self.withheld,fmt,self.block_type,self.scanner,self.clean_strength,self.surface,source_hash=expected),saved)


def launch(fmt=DEFAULT,block_type=None,scanner=None,clean_strength=None,surface=None):
    root=tk.Tk()
    editor=Editor(root,fmt,block_type,scanner,clean_strength,surface)
    root.mainloop()


if __name__=="__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    cli()
