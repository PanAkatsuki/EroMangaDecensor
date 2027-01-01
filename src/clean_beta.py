"""EroMangaDecensor · 本地漫画页编辑器。只读入原图，输出写入新文件夹。"""
from __future__ import annotations
from ui_locale import tr
import algorithms
import app_info as product
import sys,math,argparse,json,time,threading,queue
from dataclasses import replace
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
from multi_select import Selection
import pixel_inspector
import language_menu
import bookmode, edge_clean, angle_step, frame_edit as frames
from modes import METHODS, preview_label
import polyshape as poly
from export_format import DEFAULT, OPTIONS, result_name, write_image


from region_model import Region, book_default, load_marks, decode_marks, held_from, available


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


def scan_more(image,existing,scanner='modern',*,book_level=None,use_context=True):
    from auto_select import scan
    bookmode.check(bookmode.DEFAULT_TYPE,scanner)
    return scan(image,existing,Region,book_level,use_context=use_context)


def cli_clean(args):
    if args.edge_clean is not None:return args.edge_clean
    if args.marks and args.marks.is_file():
        data=json.loads(args.marks.read_text('utf-8-sig'))
        if isinstance(data,dict) and data.get('clean_strength') is not None:return edge_clean.level(data['clean_strength'])
    return None

def cli_surface(args):
    if args.algorithm:
        return algorithms.CLI[args.algorithm] if args.algorithm!='color' else surfaces.DEFAULT
    if args.surface is not None:return surfaces.current(args.surface)
    if args.marks and args.marks.is_file():
        data=json.loads(args.marks.read_text('utf-8-sig'))
        if isinstance(data,dict) and 'surface' in data:return surfaces.current(data['surface'])
    return None

def cli_options(parser):
    parser.add_argument('--algorithm',choices=tuple(algorithms.CLI),help=tr('选择平涂、网点或彩色。本框指定优先。'))
    # Keep v1 command files usable, without exposing the removed switches.
    parser.add_argument('--surface',choices=tuple(surfaces.OPTIONS),help=argparse.SUPPRESS)
    parser.add_argument('--edge-clean',type=edge_clean.level,help=argparse.SUPPRESS)
    parser.add_argument('--block-type',choices=tuple(bookmode.TYPES),help=argparse.SUPPRESS)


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
    plan=algorithms.default(surface,book_default(im,regions))
    if render is None:render=repair.restore(im,regions,block_type=block_type,clean_strength=clean_strength,surface=surface,pipeline=pipeline,algorithm=plan)
    image,info=render
    boxes=[r.box() for r in regions]
    withheld=available(withheld,regions)
    doc={'pipeline':pipeline,'plan':plan,'book_color':book_default(im,regions),'source_sha256':expected,'withheld':[algorithms.serialize(r,i,{'reason':why},surface) for i,(r,why) in enumerate(withheld,1)],
         'block_type':block_type,'scanner':scanner,'surface':surface,'clean_strength':clean_strength,'withheld_count':len(withheld),'version':product.TITLE,'output_format':fmt,'image_size_wh':im.size,'count':len(regions),
         'coordinate_system':'EXIF oriented, origin top left, clockwise angles, pixel centers at x+0.5 y+0.5',
         'detections':[algorithms.serialize(r,i,params,surface) for i,(r,params) in enumerate(zip(regions,info),1)]}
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
    p.add_argument('--method',choices=tuple(METHODS),help=argparse.SUPPRESS)
    p.add_argument('--marks',type=Path,help=tr('批量选择 batch.json，单页选择 detections.json'))
    p.add_argument('--color-mode',choices=('mono','color'),help=argparse.SUPPRESS)
    p.add_argument('--auto-detect',action='store_true',help=tr('新批次仅对没有可用标注的页面进行自动检测'))
    p.add_argument('--recursive',action='store_true',help=tr('批量时包含子文件夹'))
    p.add_argument('--resume',type=Path,help=tr('读取 batch.json，继续待处理页并重试失败页'))
    p.add_argument('--workers','-j',type=int,choices=range(9),default=None,
                   help=tr('批量并行页数。0 自动（默认），1 串行，2 至 8 指定进程数。'))
    p.add_argument('--format',choices=tuple(OPTIONS),help=tr('修复图格式，无损 webp 或 png'))
    cli_options(p)
    args=p.parse_args()
    if args.algorithm and (args.surface or args.color_mode or args.method or args.block_type):
        p.error(tr('请只指定一种恢复算法。'))
    book_color=None if args.color_mode is None else args.color_mode=='color'
    if args.algorithm:book_color=args.algorithm=='color'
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
        if args.resume and (args.algorithm or args.image or args.output or args.recursive or args.format or args.method or args.block_type or args.color_mode or args.surface or args.edge_clean is not None):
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
        launch(args.format or DEFAULT,args.block_type,bookmode.SCANNER,args.edge_clean,algorithms.CLI.get(args.algorithm,args.surface))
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

from editor_ui.theme import BG, PANEL, INK, MUTED, MINT, WARN, GOLD, BASE, FONT
from editor_ui.workspace import Workspace
from editor_ui.selection import SelectionSummary
from editor_ui.viewport import Viewport

from autosave import AutoSave

class Editor(Workspace,SelectionSummary,Viewport,Selection,AutoSave,angle_step.AngleStep,frames.FrameEdit):
    def __init__(self,root,fmt=DEFAULT,block_type=None,scanner=None,clean_strength=None,surface=None):
        self.initial_surface=None if surface is None else (surfaces.DEFAULT if surface==algorithms.COLOR else surfaces.current(surface))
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
        self.book_color=surface==algorithms.COLOR
        self.initial_color=self.book_color if surface is not None else None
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
        self.focus_frame=None
        self.default_method="local"
        self.sample_views={}
        self.buttons={}
        self.batch_window=None
        self.batch_page=None
        self.page_items=()
        self.page_pos=-1
        self.page_hash=None
        self.saved_visits={}

        self.build_workspace(root)
        self.rebuild()

    def msg(self,text):
        self.status.config(text=text)

    def valid(self):
        return self.sel is not None and 0<=self.sel<len(self.regions)

    @property
    def algorithm(self):
        return algorithms.default(self.surface,self.book_color)

    def active_color(self):
        return self.regions[self.sel].color_page if self.valid() else self.book_color

    def bind_book_color(self,previous_surface=None):
        # Freeze v1's explicit monochrome choice before changing the book.
        surface=previous_surface or self.surface
        def normalized(items):
            return tuple(algorithms.normalize(r,surface) for r in items)
        self.regions,self.withheld=bookmode.bind_page(
            self.im,normalized(self.regions),
            tuple((algorithms.normalize(r,surface),reason) for r,reason in self.withheld),self.book_color)
        self.saved=bookmode.bind_color(normalized(self.saved),self.book_color)

    def choose_surface(self,value,from_book=False):
        job=self.batch_page[0] if self.batch_page else None
        if self.busy or self.drag or self.slider_start is not None:return
        if job and (not getattr(job,'draft',False) or job.window.running or job.window.job):return
        value=algorithms.default(value)
        previous=self.surface
        self.book_color=value==algorithms.COLOR
        if not self.book_color:self.surface=value
        if self.im is not None:self.bind_book_color(previous)
        if job:
            job.surface,job.book_color=self.surface,self.book_color
            if not from_book:job.window.choose_surface(value)
        elif self.path is None:
            self.initial_surface,self.initial_color=self.surface,self.book_color
        elif not from_book:
            w=self.batch_window
            if w and not w.running and not w.job and w.source==self.path.parent and w.sid==self.sid:
                w.choose_surface(value)
        if not from_book:self.remember_choice()
        save_warning=''
        if self.path and not job and not self.sid and self.draft_folder and not from_book:
            try:
                self.sid=self.catalog.create(self.draft_folder,tr('单页编辑'),cursor=self.draft_name,
                    settings=dict(plan=value,surface=self.surface,block_type=self.block_type,book_color=self.book_color,
                                  scanner=self.scanner,clean_strength=self.clean_strength,fmt=self.output_format.get(),
                                  method=self.default_method))
            except Exception as exc:save_warning=tr('整本设置未保存。')+str(exc)
        if self.pending:
            self.root.after_cancel(self.pending)
            self.pending=None
        self.results.clear()
        self.last_result=self.live_error=None
        if not self.im:self.controls()
        elif self.mode=='fixed' and not from_book:self.preview()
        else:self.switch('edit')
        self.msg(save_warning or tr('整本默认使用')+algorithms.choices()[value]+tr('，单独设置的框保持原方式。'))

    def region_surfaces(self):
        if self.busy or not self.valid() or self.mode=='original':return
        from typebar import choice_menu,show_choices
        button=self.buttons['fine']
        selected=algorithms.override(self.regions[self.sel],self.surface)
        mixed=self.mixed_algorithms()
        labels=algorithms.choices()
        menu=choice_menu(button)
        count=len(self.selected_indices())
        title=tr('已选 {0}',count)+' · ' if count>1 else tr('第 {0} 个框 · ', f'{self.sel + 1}')
        menu.add_command(label=title+tr('恢复算法'),state='disabled')
        choices={None:tr('跟随整本（{0}）',labels[self.algorithm]),**labels}
        for value,name in choices.items():
            mark='✓  ' if not mixed and value==selected else '     '
            menu.add_command(label=mark+name,command=lambda k=value:self.choose_region_surface(k))
        show_choices(button,menu)

    def choose_region_surface(self,value):
        if self.busy or not self.valid() or self.mode=='original':return
        if value is not None:value=algorithms.default(value)
        self.update_selected(lambda r:algorithms.set_override(r,value))
        if len(self.selected_indices())>1:
            self.msg(tr('已更新所选 {0} 个框的恢复算法。',len(self.selected_indices())))
            return
        self.msg(tr('本框恢复算法跟随整本。') if value is None else
                 tr('本框已固定使用 {0}，更改整本默认值不会影响此框。',algorithms.choices()[value]))

    def detection_view(self,image,region=None):
        if not (region.color_page if region is not None else self.book_color):return image
        from color_restore import proxy
        return proxy(image)

    def current_preview_label(self):
        if self.valid():
            r=self.regions[self.sel]
            plan=algorithms.effective(r,self.surface)
            if plan==algorithms.COLOR:return tr('彩色 · 自适应')
            cached=self.results.get(self.regions)
            if cached and plan==algorithms.GRID:
                info=cached[1][self.sel]
                return preview_label(info.get('block_type_used','uniform'),r.method,info)
            return algorithms.choices()[plan]
        plans={algorithms.effective(r,self.surface) for r in self.regions}
        if len(plans)>1:return tr('多种恢复方式')
        return algorithms.choices()[next(iter(plans),self.algorithm)]

    def choose_format(self,fmt):
        if self.busy or self.batch_page:return
        self.output_format.set(fmt)
        self.remember_choice()
        self.controls()
        self.msg(tr('修复图将导出为 {0}。标注图和遮罩保存为 PNG。', f'{OPTIONS[fmt]}'))

    def controls(self):
        self.sync_targets()
        draft=bool(self.batch_page and getattr(self.batch_page[0],'draft',False))
        self.typebar.sync(self.algorithm,self.busy,bool(self.batch_page) and not draft)
        self.typebar.show_page(self.regions, self.surface)
        self.method_label.configure(text=self.current_preview_label())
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
            if name in ('duplicate','delete','auto','left','right','snap','fine'):enabled&=self.valid() and self.mode!='original'
            if name=='clear_page':enabled &= bool(self.regions) and self.mode!='original'
            if name=='select_all':enabled &= bool(self.regions) and self.mode!='original'
            if name=='apply_page':enabled &= self.valid() and len(self.regions)>1 and self.mode!='original'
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
            if name=='fine':
                label=tr('恢复算法')
                if self.valid():
                    region=self.regions[self.sel]
                    selected=algorithms.override(region,self.surface) is not None
                    used=algorithms.choices()[algorithms.effective(region,self.surface)]
                    label=used if selected else tr('跟随整本（{0}）',used)
                    if self.mixed_algorithms():label,selected=tr('多种恢复方式'),False
                b.configure(text=label+' ▾')
            bg,fg=BASE,INK
            if b.style=='delete':bg,fg='#46303a','#ffb5bd'
            if b.style=='accent' or selected:bg,fg=MINT,'#102a27'
            elif name=='fixed':bg,fg='#214641',MINT
            elif name in ('prev_page','next_page'):bg,fg='#23434a',MINT
            if not enabled:bg='#222d39'
            b.config(state='normal' if enabled else 'disabled',fg=fg,bg=bg)
        self.slider.configure(state='normal' if not self.busy and self.mode!='original' and self.valid() else 'disabled')
        self.canvas.config(cursor='watch' if self.busy else ('crosshair' if self.draw else 'arrow'))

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

    def restore_options(self):
        return dict(algorithm=self.algorithm,block_type=self.block_type,clean_strength=self.clean_strength,
                    surface=self.surface,pipeline=self.active_pipeline())

    def begin_live(self):
        self.live_wait=None
        if self.mode!='edit' or self.busy or self.live_job or not self.regions or self.regions in self.results:return
        image,items=self.im,self.regions
        opts=self.restore_options()
        out=queue.SimpleQueue()
        self.live_job=out
        def compute():
            try:out.put((repair.restore(image,items,**opts),None))
            except Exception as exc:out.put((None,str(exc) or type(exc).__name__))
        def receive():
            try:render,problem=out.get_nowait()
            except queue.Empty:
                self.root.after(30,receive)
                return
            self.live_job=None
            if self.im is image and self.regions==items and self.mode=='edit' and self.restore_options()==opts:
                if problem:
                    self.live_error=items
                    self.msg(tr('预览未完成。')+problem)
                else:
                    self.live_error=None
                    self.remember(render)
                    if not self.drag and not self.busy and self.slider_start is None:
                        self.controls()
                        self.describe()
                self.draw_right()
            self.queue_live()
        threading.Thread(target=compute,daemon=True).start()
        self.root.after(30,receive)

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
        if getattr(e,'state',0)&5:return self.down(e)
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
        modifiers=getattr(e,'state',0)&5
        if modifiers and not (m and m[0]=='rotate' and modifiers==1):
            if m:self.extend_selection(m[1],modifiers)
            return 'break'
        if not m:
            self.pan(e)
            if self.mode=='edit' and inside:self.drag['tap']=p
            return
        op,i=m[:2]
        if (op=='move' and self.target=='both' and len(self.selected_indices())>1
                and i in self.selected_indices()):
            self.drag=dict(op='group',pos=p,member=i)
            return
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
            d.pop('moves',None)
            d['candidate']=None
            d['invalid']=False
            self.overlay()
            return
        if d['op']=='group':
            d['moves']=self.moved_group(p-a)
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
        if d['op']=='group':
            if 'moves' in d:self.move_selection(d['moves'])
            else:self.sel=d['member']
            self.select_ui()
            self.overlay()
            return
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

    def history_state(self):
        return self.regions,self.sel,self.selected_indices(),self._anchor

    def commit(self,new,index,keep_mode=False,*,retain_selection=False):
        new=algorithms.bind(new,self.surface,self.book_color)
        if self.busy or self.regions==new:return
        self.undo.append(self.history_state())
        self.undo=self.undo[-80:]
        self.redo.clear()
        self.live_error=None
        self.regions=new
        if not retain_selection:self.sel=index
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
        if (self.busy or not self.im or self.temp or self.drag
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
        if self.busy or not self.im or self.temp or self.slider_start is not None:return
        if not self.valid() or self.mode=='original':
            self.msg(tr('请先在编辑框视图点选目标，选中后边框会变为黄色。'))
            return
        i=self.sel
        self.drag=None
        indices=set(self.selected_indices())
        self.commit(tuple(r for j,r in enumerate(self.regions) if j not in indices),None)
        if len(indices)>1:
            self.msg(tr('已删除所选 {0} 个框。Ctrl+Z 可全部恢复。',len(indices)))
            return
        self.msg(tr('已删除 {0} 号框。Ctrl+Z 可恢复，原图没有改动。', f'{i + 1:02d}'))

    def clear_page(self):
        if (self.busy or not self.im or not self.regions or self.mode=='original'
                or self.temp or self.drag or self.slider_start is not None):return
        count=len(self.regions)
        # Save an explicit zero-box page. Unaccepted suggestions stay in review.
        self.commit((),None)
        self.canvas.focus_set()
        self.msg(tr('已清空本页 {0} 个框。Ctrl+Z 可全部恢复。',str(count)))

    def history(self,forward):
        stack=self.redo if forward else self.undo
        if not stack or self.busy:return
        (self.undo if forward else self.redo).append(self.history_state())
        self.live_error=None
        self.regions,primary,indices,anchor=stack.pop()
        self.set_selection(indices,primary,anchor)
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

    def opacity(self,value):
        if self.busy or not self.valid() or self.mode=='original':return
        self.update_selected(lambda r:replace(r,override=value))
        self.msg(tr('已恢复自动估算。') if value is None else tr('不透明度已调整。预览将自动更新。'))

    def slider_begin(self,_):
        self.slider_start=self.snapshot() if not self.busy and self.valid() else None
        self.slider_moved=False

    def slider_change(self,*args):
        if self.silent or self.busy or not self.valid() or self.mode=='original':return
        if abs(self.alpha.get()-getattr(self,"display_alpha",-1))<.0001:return
        value=round(float(self.alpha.get())/100.,5)
        if self.slider_start is not None:
            self.slider_moved=True
            self.alpha_text.config(text=tr('不透明度  {0}%  手动', f'{value * 100:.1f}'))
        else:
            self.opacity(value)

    def slider_end(self,_):
        if self.slider_start is not None:
            self.slider_start=None
            if abs(self.alpha.get()-getattr(self,"display_alpha",-1))<.0001 and not (self.slider_moved and self.mixed_opacity()):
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
        if e.state&4:
            if k=='z':self.history(bool(e.state&1))
            elif k=='a':self.select_all_boxes()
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
            if len(self.selected_indices())>1 and self.target=='both':
                self.move_selection(self.moved_group(np.array(delta)*(.1 if e.state&1 else 1.)))
                return 'break'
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

    def preview(self,compare=None,view=None):
        if self.busy or not self.im:return
        pair=self.comparing() if compare is None else compare
        image,items=self.im,self.regions
        opts=self.restore_options()
        def done(rend):
            self.remember(rend)
            self.compare=pair
            self.switch('fixed')
            if view is not None:
                center,zoom=view
                self.zoom=zoom
                self.origin=self.size()/2-self.zoom*np.asarray(center)
                self.refresh()
            if not self.regions:self.msg(tr('尚未选框。编辑时双击色块或按 N 手绘。'))
            elif any(i.get('color_skip') for i in rend[1]):self.msg(tr('部分框缺少参照或选区过大，已保留原图。可选中框查看详情。'))
            elif pair:self.msg(tr('左侧显示原图，右侧显示修复结果。缩放和移动同步。'))
            elif any(i['algorithm']=='simple' for i in rend[1]):self.msg(tr('超大框使用分块反算。'))
        if items in self.results:done(self.results[items])
        else:
            self.work(tr('正在从原图修复 {0} 个区域…', f'{len(items)}'),
                      lambda:repair.restore(image,items,**opts),done)

    def auto_select(self):
        if self.busy or not self.im or self.drag or self.slider_start is not None:return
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
            level=self.scan_level()
            self.work(tr('正在扫描当前页并贴合黑条边缘…'),lambda:scan_more(image,existing,scanner,book_level=level),done)

    def scan_level(self):
        """Reuse the book calibration on a manual rescan of that book only."""
        if self.batch_page:
            job=self.batch_page[0]
            if not getattr(job,'draft',False):
                return getattr(job,'book_level',None)
            window=job.window
        else:
            window=self.batch_window
            if not window or not self.path or window.source!=self.path.parent or window.sid!=self.sid:
                return None
        value=window.scan_prefs.get('scan_level')
        return value if type(value) is int and 20<=value<=175 else None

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
                        note+=tr('本页载入 {0} 个框，翻页将沿用旧批次标注。可更换算法后另存。', f'{len(regions)}')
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
            self.last_result=None
            self.live_error=None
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
                self.msg(tr('本页载入 {0} 个框，翻页将沿用旧批次标注。可更换算法后另存。', f'{len(regions)}'))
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
