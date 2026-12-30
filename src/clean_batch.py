"""EroMangaDecensor · 批量任务、单页复核与结果保存。"""
from ui_locale import tr
import app_info as product
import surfaces
import algorithms
from pathlib import Path, PurePosixPath
from contextlib import contextmanager
from collections import Counter
from datetime import datetime
import csv
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from modes import METHODS
import bookmode, edge_clean
from dataclasses import replace
from export_format import DEFAULT, check_format, result_name, preview_name

FORMATS={'.png','.jpg','.jpeg','.webp','.bmp','.tiff','.tif'}
FORMAT='clean-batch-v1'
STATUS={'pending':tr('待处理'),'ok':tr('已处理'),'low':tr('低评分'),'empty':tr('无检测框'),
        'error':tr('失败'),'checked':tr('已复核'),'edited':tr('已校正')}
REVIEW={'low','empty'}
DONE={'ok','low','empty','checked','edited'}
META='batch.json'
from typing import NamedTuple


class Layout(NamedTuple):
    clean: str
    previews: str
    pages: str
    report: str
    inputs: str
    history: str


ENGLISH = Layout('Restored', 'Previews', 'PageData', 'report.csv', 'InputMarks', 'History')
LEGACY = Layout('修复图', '标注图', '页面数据', '处理清单.csv', '输入标注', '历史版本')
CLEAN, PREVIEW, DATA, REPORT, INPUTS, HISTORY = ENGLISH


def output_layout(root, doc):
    # Physical names are independent of the interface language.
    tag = doc.get('output_layout')
    if tag == 'en-v1':
        return ENGLISH
    if tag is not None:
        raise ValueError('Unknown batch directory layout.')
    return ENGLISH if (Path(root)/DATA).is_dir() and not (Path(root)/LEGACY.pages).is_dir() else LEGACY


def natural(s):
    return tuple((0,int(t),len(t)) if t.isdigit() and t.isdecimal() else (1,t.casefold())
                 for t in re.split(r'(\d+)',s))


def files_in(source,recursive):
    source=Path(source).resolve()
    if not source.is_dir():raise ValueError(tr('请选择原图文件夹。'))
    for folder in (source,*source.parents):
        if (folder/META).exists() and any((folder/layout.pages).is_dir() for layout in (ENGLISH, LEGACY)):
            raise ValueError(tr('这里是批量结果目录。请打开已有批次或选择原图文件夹。'))
    def walk(folder):
        entries=sorted(folder.iterdir(),key=lambda f:natural(f.name))
        for f in entries:
            if f.is_symlink() or getattr(f,'is_junction',lambda:False)():continue
            if f.is_file() and f.suffix.lower() in FORMATS:yield f
            elif recursive and f.is_dir():
                if (f/META).exists() and any((f/layout.pages).is_dir() for layout in (ENGLISH, LEGACY)):continue
                if (f/'detections.json').is_file() and any((f/n).is_file() for n in ('clean.png','clean.webp')):continue
                yield from walk(f)
    return sorted([f.relative_to(source).as_posix() for f in walk(source)],key=natural)


def planned(names,fmt=DEFAULT):
    """保留原页名和子目录。异格式同名时加入原扩展名，仍冲突时追加序号。"""
    ext='.'+check_format(fmt)
    stems=[str(PurePosixPath(n).with_suffix('')) for n in names]
    counts=Counter(s.casefold() for s in stems)
    used=set()
    outputs=[]
    for src,stem in zip(names,stems):
        base=stem if counts[stem.casefold()]==1 else stem+'_'+PurePosixPath(src).suffix[1:].lower()
        name=base+ext
        seq=1
        while name.casefold() in used:
            seq+=1
            name=f'{base}_{seq}{ext}'
        used.add(name.casefold())
        outputs.append(name)
    return outputs


def default_dest(source):
    p=Path(source).resolve()
    base=(p.name or 'Pages')+'_'+product.NAME
    dest=p.parent/base
    n=1
    while dest.exists():
        n+=1
        dest=p.parent/(base+'_'+str(n))
    return dest


def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.tmp-'+uuid.uuid4().hex)
    try:
        with tmp.open('xb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def checked(root,rel):
    if not isinstance(rel,str) or not rel or '\\' in rel or ':' in rel or any(
          x in ('','.','..') or x.rstrip(' .')!=x for x in rel.split('/')):
        raise ValueError(tr('无效的相对文件名。'))
    p=root/rel
    if not p.resolve().is_relative_to(root):raise ValueError(tr('文件超出了任务目录。'))
    return p


def explain(exc):
    if exc.__class__.__name__=='UnidentifiedImageError':return tr('无法解码图片，文件可能损坏。')
    return (str(exc).replace('\r',' ').replace('\n',' ').strip() or type(exc).__name__)[:600]


def stamp():
    return datetime.now().isoformat(timespec='seconds')


def tag(regions):
    if not regions:return 'empty',tr('未检出色块，可检查是否漏检。')
    weak=[str(i) for i,r in enumerate(regions,1) if r.score is not None and r.score<.80]
    if weak:return 'low',tr('建议检查第 ')+'、'.join(weak)+tr(' 号框。')
    return 'ok',''


MAX_WORKERS=8


def available_mb():
    """仅用于估算自动并行度。读取不到可用内存时使用保守默认值。"""
    try:
        if os.name=='nt':
            import ctypes
            class MemoryStatus(ctypes.Structure):
                _fields_=[('length',ctypes.c_uint32),('load',ctypes.c_uint32),
                          ('total',ctypes.c_uint64),('available',ctypes.c_uint64),
                          ('other',ctypes.c_uint64*5)]
            m=MemoryStatus()
            m.length=ctypes.sizeof(m)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.available//(1024*1024)
        elif hasattr(os,'sysconf'):
            n=os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')
            if n>0:return n//(1024*1024)
    except (AttributeError,ValueError,OSError):
        pass
    return None


def worker_count(request=0):
    if type(request) is not int or not 0<=request<=MAX_WORKERS:
        raise ValueError(tr('并行数应为 0 至 {0} 的整数，0 表示自动。', f'{MAX_WORKERS}'))
    if request:return request
    cpu=getattr(os,'process_cpu_count',os.cpu_count)() or 2
    mem=available_mb()
    limit=max(1,(mem-1536)//896) if mem is not None else 2
    return min(6,max(1,cpu//2),limit)


def _stage(api,source,staging,image,regions,withheld,render=None,fmt=DEFAULT,block_type='uniform',scanner='modern',clean_strength=edge_clean.DEFAULT,surface=surfaces.DEFAULT,pipeline=surfaces.CURRENT_FLOW):
    """仅写入本页独占的临时目录。图片和像素数组不经过进程间管道。"""
    withheld=api.available(withheld,regions)
    staging.mkdir(parents=True,exist_ok=True)
    _,rend=api.save(source,image,regions,staging,render,withheld,fmt,block_type,scanner,clean_strength,surface,staging=True,pipeline=pipeline)
    auto,note=tag(regions)
    adaptive_ids=[j for j,r in enumerate(regions,1) if r.origin=='adaptive']
    if adaptive_ids:
        note=tr('暗部补检第 ')+'、'.join(map(str,adaptive_ids))+tr(' 号框。')+note
    if withheld:
        note+=tr(' {0} 个待定框未参与修复。', f'{len(withheld)}')
    scores=[r.score for r in regions if r.score is not None]
    info=dict(auto=auto,count=len(regions),withheld_count=len(withheld),adaptive_ids=adaptive_ids,
              marks_hash=digest(staging/'detections.json'),old_note=note,
              min_score=round(100*min(scores),1) if scores else None,
              weak='、'.join(str(j) for j,r in enumerate(regions,1)
                            if r.score is not None and r.score<.80))
    return info,rend


def _worker_setup():
    # Ctrl+C 由主进程统一接收，已派发的页面会正常提交。
    import signal
    signal.signal(signal.SIGINT,signal.SIG_IGN)


def prepare_input(api,source,source_sha,method,scanner,auto_detect,entry,book_level=None,book_color=None):
    """已存选框优先，包括显式的零框页。检测器只有一个调用点。"""
    if entry:
        from annotations import read_snapshot
        image=api.open_rgb(source)
        try:
            regions,held=read_snapshot(api,entry[:2],image,source_sha)
            if book_color is not None:regions,held=bookmode.bind_page(image,regions,held,book_color)
        except Exception:
            image.close()
            raise
        if entry[2]=='manual':return image,regions,held
    elif auto_detect:
        image,regions,held=api.prepare_full(source,scanner=scanner,book_level=book_level,book_color=book_color)
    else:
        image=api.open_rgb(source)
        if book_color is not None:image.info['md_book_color']=book_color
        return image,(),()
    return image,tuple(replace(r,method=method) for r in regions),held


def _worker(source,staging,fmt,method,block_type,scanner,clean_strength,surface,auto_detect,entry,pipeline,book_level=None,book_color=False):
    import clean_beta as api
    sha=digest(source)
    image,regions,held=prepare_input(api,source,sha,method,scanner,auto_detect,entry,book_level,book_color)
    try:
        info,_=_stage(api,source,staging,image,regions,held,fmt=fmt,block_type=block_type,scanner=scanner,clean_strength=clean_strength,surface=surface,pipeline=pipeline)
        return sha,info
    finally:
        image.close()



class Batch:
    def __init__(self,root,doc):
        self.root=Path(root).resolve()
        self.doc=doc
        self.layout=output_layout(self.root,doc)
        self.source=Path(doc['source']).resolve()
        self.pages=doc['pages']
        # 旧批次没有此字段，续跑保持旧行为。
        self.book_level=doc.get('detector_level')
        if self.book_level is not None and (type(self.book_level) is not int or not 20<=self.book_level<=175):
            raise ValueError(tr('自动选框亮度参照无效。'))
        self.auto_detect=doc.get('auto_detect',True)
        if type(self.auto_detect) is not bool:raise ValueError(tr('批次的自动检测设置无效。'))
        self.book_color=bookmode.check_color(doc.get('book_color',False))
        self.block_type,self.scanner=bookmode.for_document(doc)
        self.doc['scanner']=self.scanner
        self.clean_strength=edge_clean.level(doc.get('clean_strength',0))
        # 续跑旧任务保留当时的自动判断。另建新批次默认平涂。
        self.surface=surfaces.check(doc.get('surface','auto'))
        self.pipeline=surfaces.check_flow(doc.get('pipeline',surfaces.CURRENT_FLOW))
        self.pipeline_note = (tr('此批次使用旧版流程，续跑或更新的页面使用 {0} 算法，已完成页保持原样。', f'{self.pipeline}')
                              if doc.get('pipeline') in surfaces.PREVIOUS_FLOWS else '')
        self.fmt=check_format(doc.get('output_format','png'))
        self.method=doc.get('recovery_method','classic')
        if product.legacy_13(doc) and self.method=='local':self.method='v13'
        if self.method not in METHODS:raise ValueError(tr('批次修复模式无法识别。'))

    @classmethod
    def create(cls,source,dest=None,recursive=False,names=None,fmt=DEFAULT,method="local",block_type='uniform',scanner='modern',
               *,auto_detect=False,marks=None,issues=None,book_color=None,clean_strength=edge_clean.DEFAULT,surface=surfaces.DEFAULT):
        surface=surfaces.current(surface)
        clean_strength=edge_clean.level(clean_strength)
        if type(auto_detect) is not bool:raise ValueError(tr('自动检测设置无效。'))
        block_type,scanner=bookmode.check(block_type,scanner)
        if method not in METHODS:raise ValueError(tr('修复模式无法识别。'))
        source=Path(source).resolve()
        names=files_in(source,recursive) if names is None else names
        if not names:raise ValueError(tr('没有找到支持的图片。可以勾选“包含子文件夹”后再试。'))
        if isinstance(marks,(str,Path)):
            from annotations import load_book
            import clean_beta as api
            if book_color is None:
                meta=Path(marks)
                if meta.is_dir():meta=meta/'batch.json'
                book_color=json.loads(meta.read_text('utf-8-sig')).get('book_color',False)
            marks,issues=load_book(api,source,names,marks)
        if book_color is None:book_color=False
        bookmode.check_color(book_color)
        marks={} if marks is None else marks
        issues=issues or {}
        if not isinstance(marks,dict) or set(marks).difference(names):
            raise ValueError(tr('标注与当前页面列表不一致。'))
        root=Path(dest).resolve() if dest else default_dest(source)
        if root.exists():
            if not root.is_dir() or any(root.iterdir()):raise FileExistsError(tr('结果目录非空，请选用新目录。'))
        if source.is_relative_to(root):raise ValueError(tr('输出必须与原图目录分开。'))
        pages=[{'name':s,'output':out,'status':'pending','note':'','count':None}
               for s,out in zip(names,planned(names,fmt))]
        doc={'format':FORMAT,'plan':algorithms.default(surface,book_color),'output_layout':'en-v1','pipeline':surfaces.CURRENT_FLOW,'version':product.TITLE,'output_format':fmt,'recovery_method':method,'book_color':book_color,'block_type':block_type,'scanner':scanner,'surface':surface,'clean_strength':clean_strength,'created':stamp(),'source':str(source),
             'auto_detect':auto_detect,'recursive':bool(recursive),'pages':pages,'revision':0}
        root.mkdir(parents=True,exist_ok=True)
        for folder in (CLEAN,PREVIEW,DATA):(root/folder).mkdir()
        # 拷贝一份已校验的输入标注。暂停后不再依赖旧批次的文件。
        for j,p in enumerate(pages,1):
            name=p['name']
            if name in marks:
                entry=surfaces.promote_document(marks[name])
                kind=entry.get('input_kind','import')
                if kind not in ('import','manual','detected'):raise ValueError(tr('未知标注来源。'))
                raw=json.dumps(entry,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf8')
                atomic(checked(root,f'{INPUTS}/{j:06}.json'),raw)
                p.update(input_hash=hashlib.sha256(raw).hexdigest(),input_kind=kind,input_count=entry['count'],count=entry['count'])
            else:
                p.update(input_kind='auto' if auto_detect else 'blank')
                if name in issues:p['input_issue']=issues[name]
        job=cls(root,doc)
        job._write()
        job.csv()
        return job

    @classmethod
    def load(cls,path):
        path=Path(path).resolve()
        if path.is_dir():path=path/META
        if path.name!=META:raise ValueError(tr('请从批次根目录选择 batch.json。'))
        doc=json.loads(path.read_text(encoding='utf-8-sig'))
        if (not isinstance(doc,dict) or doc.get('format')!=FORMAT or not isinstance(doc.get('source'),str)
            or not Path(doc['source']).is_absolute() or not isinstance(doc.get('pages'),list) or not doc['pages']):
            raise ValueError(tr('批次清单无效。'))
        obj=cls(path.parent,doc)
        if obj.source.is_relative_to(obj.root):
            raise ValueError(tr('原图不能放在结果目录中，请检查批次路径。'))
        if not isinstance(doc.get('revision'),int) or not isinstance(doc.get('recursive'),bool):
            raise ValueError(tr('批次信息不完整。'))
        names=[]
        for page in obj.pages:
            if (not isinstance(page,dict) or page.get('status') not in STATUS or 'count' not in page
                or not isinstance(page.get('note',''),str)
                or not isinstance(page.get('min_score') or 0,(int,float))):
                raise ValueError(tr('批次页记录无效。'))
            kind=page.get('input_kind','auto' if obj.auto_detect else 'blank')
            if kind not in ('auto','blank','import','manual','detected') or (kind in ('import','manual','detected'))!=bool(page.get('input_hash')):
                raise ValueError(tr('批次的标注来源不完整。'))
            src=checked(obj.source,page.get('name'))
            if src.suffix.lower() not in FORMATS:raise ValueError(tr('无效的图片类型。'))
            names.append(page['name'])
        if planned(names,obj.fmt)!=[p.get('output') for p in obj.pages] or len(set(map(os.path.normcase,names)))!=len(names):
            raise ValueError(tr('批次页名或输出名不匹配。'))
        for idx,page in enumerate(obj.pages):
            paths=obj.paths(idx)
            if page['status'] in DONE and not all(f.is_file() for f in paths.values()):
                page['note']=tr('输出文件缺失。请检查批次目录或从历史副本恢复。')
                page['missing']=True
            elif page.pop('missing',False):page['note']=''
        return obj

    def _write(self):
        data=json.dumps(self.doc,ensure_ascii=False,allow_nan=False,indent=1).encode('utf-8')
        atomic(self.root/META,data)

    @contextmanager
    def lock(self):
        # 不同窗口或命令行同时打开时，防止旧清单覆盖已保存的手工校正。
        path=checked(self.root,'batch.lock')
        with path.open('a+b') as f:
            try:
                f.seek(0)
                if os.name=='nt':
                    import msvcrt
                    msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
                else:
                    import fcntl
                    fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError(tr('此批次在另一个窗口处理中。请等待完成后重新打开批次。')) from exc
            on_disk=json.loads((self.root/META).read_text(encoding='utf8'))
            if on_disk.get('revision')!=self.doc['revision']:
                raise RuntimeError(tr('其他窗口已更新此批次，请重新打开后再试。'))
            yield

    def _update(self,i,entry):
        before=self.pages[i]
        self.pages[i]=entry
        self.doc['revision']+=1
        try:self._write()
        except Exception:
            self.pages[i]=before
            self.doc['revision']-=1
            raise

    def csv(self):
        buf=io.StringIO(newline='')
        writer=csv.writer(buf)
        writer.writerow([tr('序号'),tr('原图'),tr('状态'),tr('框数'),tr('最低评分'),tr('需复核的框'),tr('耗时（秒）'),tr('修复图'),tr('标注图'),tr('标注数据'),tr('备注'),tr('待定框数'),tr('初始选框来源')])
        def textfield(s):
            s=str(s)
            return "'"+s if s.lstrip().startswith(('=','+','-','@')) else s
        for i,p in enumerate(self.pages):
            done=p['status'] in DONE and not p.get('missing')
            state=tr('文件缺失') if p.get('missing') else STATUS[p['status']]
            writer.writerow([i+1,textfield(p['name']),state,p['count'],p.get('min_score'),
                 p.get('weak',''),p.get('seconds',''),self.layout.clean+'/'+p['output'] if done else '',
                 self.layout.previews+'/'+preview_name(p['output']) if done else '',f'{self.layout.pages}/{i+1:06}/detections.json' if done else '',
                 textfield(p.get('note','')),p.get('withheld_count',''),
                 {'manual':tr('手动标注'),'import':tr('导入标注'),'detected':tr('自动标注'),'auto':tr('自动检测'),'blank':tr('未选框')}[p.get('input_kind','auto')]])
        atomic(checked(self.root,self.layout.report),buf.getvalue().encode('utf-8-sig'))

    def report(self):
        try:self.csv()
        except OSError as exc:return tr('批次已保存，清单写入失败。请关闭占用 CSV 的程序后再点“更新清单”。')+explain(exc)
        return ''

    def original(self,i):
        return checked(self.source,self.pages[i]['name'])

    def input_entry(self,i):
        page=self.pages[i]
        if page.get('input_kind') in ('manual','import','detected'):
            return checked(self.root,f'{self.layout.inputs}/{i+1:06}.json'),page['input_hash'],page['input_kind']
        return None

    def paths(self,i):
        file=self.pages[i]['output']
        return {name:checked(self.root,rel) for name,rel in (
            (result_name(self.fmt),self.layout.clean+'/'+file),('preview.png',self.layout.previews+'/'+preview_name(file)),
            ('mask.png',f'{self.layout.pages}/{i+1:06}/mask.png'),('detections.json',f'{self.layout.pages}/{i+1:06}/detections.json'))}

    def open_page(self,api,i,withheld=False):
        p=self.pages[i]
        if p['status'] not in DONE:raise ValueError(tr('请先完成此页的处理。'))
        src=self.original(i)
        if digest(src)!=p['hash']:raise ValueError(tr('原图内容已更改，不能直接套用原标注。请恢复原图或另建批次。'))
        marks=self.paths(i)['detections.json']
        if digest(marks)!=p['marks_hash']:raise ValueError(tr('标注文件已更改。请核对文件或从历史副本恢复。'))
        return api.prepare_full(src,marks) if withheld else api.prepare(src,marks)

    def _save_page(self,api,i,image,regions,sha,start,manual=False,render=None,withheld=()):
        with tempfile.TemporaryDirectory(prefix='.page-',dir=self.root) as tmp:
            staging=Path(tmp)
            if manual:
                doc=json.loads(self.paths(i)['detections.json'].read_text(encoding='utf-8-sig'))
                withheld=api.held_from(doc,image.size)
            info,rend=_stage(api,self.original(i),staging,image,regions,withheld,render,self.fmt,self.block_type,self.scanner,self.clean_strength,self.surface,self.pipeline)
            self._commit(i,staging,sha,info,start,manual)
        return rend

    def _commit(self,i,staging,sha,info,start,manual=False):
        # 只有持有批次锁的主进程可以替换文件、写历史副本和更新清单。
        paths=self.paths(i)
        if digest(self.original(i))!=sha:raise ValueError(tr('原图已变动，未写入本页。'))
        if not all((staging/name).is_file() for name in paths):
            raise ValueError(tr('本页临时输出不完整，未写入结果。'))
        p=self.pages[i]
        kind=p.get('input_kind','auto')
        if not manual:
            note=info['old_note'] if info['count'] or kind=='auto' else ''
            if kind=='blank':note=tr('未使用自动检测，保留原图。可双击手动选框。')
            if kind in ('import','manual','detected'):
                label={'import':tr('导入标注'),'manual':tr('手动标注'),'detected':tr('自动标注')}[kind]
                note=(label+tr(' {0} 个框。', f"{info['count']}")+note) if info['count'] else label+tr('为零框，保留原图。')
            info['old_note']=p.get('input_issue','')+note
        record=dict(self.pages[i],**info,pipeline=self.pipeline,status='edited' if manual else info['auto'],
                    hash=sha,updated=stamp(),missing=False,
                    seconds=round(time.perf_counter()-start,2),
                    note=tr('已保存本页校正。') if manual else info['old_note'])
        # 编辑或重试时保留已有结果。发生写入异常时恢复已替换的文件。
        existing={name for name,f in paths.items() if f.exists()}
        if existing:
            history=checked(self.root,f'{self.layout.history}/{i+1:06}/{datetime.now():%Y%m%d_%H%M%S_%f}')
            history.mkdir(parents=True)
            for name in existing:shutil.copy2(paths[name],history/name)
        committed=[]
        try:
            for name,path in paths.items():
                path.parent.mkdir(exist_ok=True,parents=True)
                os.replace(staging/name,path)
                committed.append(name)
            self._update(i,record)
        except Exception:
            for name in reversed(committed):
                if name in existing:shutil.copy2(history/name,paths[name])
                else:paths[name].unlink(missing_ok=True)
            raise

    def manual(self,api,i,im,regions,render=None):
        with self.lock():
            p=self.pages[i]
            if p['status'] not in DONE or p.get('missing'):raise ValueError(tr('本页结果不完整，请先恢复文件。'))
            if digest(self.paths(i)['detections.json'])!=p['marks_hash']:
                raise ValueError(tr('标注已在其他程序中改变，已停止写入。'))
            rend=self._save_page(api,i,im,regions,p['hash'],time.perf_counter(),True,render)
            return rend,self.report()

    def check(self,i):
        with self.lock():
            p=self.pages[i]
            if p['status'] not in DONE or p.get('missing'):raise ValueError(tr('请选择处理成功的页面。'))
            if p['status'] in ('checked','edited'):
                state=p.get('auto','ok')
                note=p.get('old_note','')
            else:
                state='checked'
                note=tr('已人工复核。')
            self._update(i,dict(p,status=state,old_note=p.get('note',''),note=note))
            return self.report()

    def _failure(self,i,t,exc):
        self._update(i,dict(self.pages[i],status='error',note=explain(exc),
                            seconds=round(time.perf_counter()-t,2)))

    def _serial(self,api,todo,stop,notify):
        for done,i in enumerate(todo):
            if stop.is_set():break
            notify('start',i,done,len(todo))
            t=time.perf_counter()
            try:
                src=self.original(i)
                sha=digest(src)
                im,regions,held=prepare_input(api,src,sha,self.method,self.scanner,self.auto_detect,self.input_entry(i),self.book_level,self.book_color)
                try:self._save_page(api,i,im,regions,sha,t,withheld=held)
                finally:im.close()
            except Exception as exc:
                self._failure(i,t,exc)
            notify('page',i,done+1,len(todo))

    def _parallel(self,todo,stop,notify,limit,automatic):
        from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
        from concurrent.futures.process import BrokenProcessPool
        import multiprocessing
        from PIL import Image
        # 同时在途的页数不超过进程数。不预先提交整本，暂停后只需等当前几页。
        pending={}
        sent=completed=0
        total=len(todo)
        weight=None
        try:
            with tempfile.TemporaryDirectory(prefix='.batch-',dir=self.root) as folder, \
                    ProcessPoolExecutor(max_workers=limit,mp_context=multiprocessing.get_context('spawn'),
                                        initializer=_worker_setup) as pool:
                while pending or (sent<total and not stop.is_set()):
                    while sent<total and len(pending)<limit and not stop.is_set():
                        i=todo[sent]
                        staging=Path(folder)/str(i)
                        t=time.perf_counter()
                        try:
                            source=self.original(i)
                            if weight is None:
                                weight=1
                                if automatic:
                                    # 大幅图占用多个名额。只读取文件头，实际解码由子进程负责。
                                    with Image.open(source) as head:
                                        weight=min(limit,1+(head.width*head.height-1)//6000000)
                            if weight+sum(item[3] for item in pending.values())>limit:
                                break
                            if stop.is_set():break
                            fut=pool.submit(_worker,source,staging,self.fmt,self.method,self.block_type,self.scanner,self.clean_strength,self.surface,self.auto_detect,self.input_entry(i),self.pipeline,self.book_level,self.book_color)
                        except BrokenProcessPool:
                            raise
                        except Exception as exc:
                            notify('start',i,sent,total)
                            self._failure(i,t,exc)
                            completed+=1
                            notify('page',i,completed,total)
                        else:
                            pending[fut]=(i,staging,t,weight)
                            notify('start',i,sent,total)
                        sent+=1
                        weight=None
                    if not pending:break
                    ready,_=wait(pending,return_when=FIRST_COMPLETED)
                    for fut in ready:
                        i,staging,t,_=pending.pop(fut)
                        try:
                            sha,info=fut.result()
                            self._commit(i,staging,sha,info,t)
                        except BrokenProcessPool:
                            raise
                        except Exception as exc:
                            self._failure(i,t,exc)
                        completed+=1
                        notify('page',i,completed,total)
        except BrokenProcessPool as exc:
            self.report()
            raise RuntimeError(tr('并行进程意外退出。已保存完成页，请调低并行数后继续处理。')) from exc

    def run(self,api,stop=None,notify=None,retry=True,*,workers=1):
        """workers=0 按资源选择，1 沿用串行。桌面和命令行都默认传入 0。"""
        stop=stop or threading.Event()
        notify=notify or (lambda *a:None)
        targets={'pending','error'} if retry else {'pending'}
        with self.lock():
            todo=[i for i,p in enumerate(self.pages) if p['status'] in targets]
            limit=min(worker_count(workers),len(todo))
            if (todo and not stop.is_set() and self.auto_detect and not self.book_color
                    and 'detector_level' not in self.doc and not self.doc.get('recursive')):
                from book_level import calibrate
                paths=[self.original(i) for i in todo if self.pages[i].get('input_kind')=='auto']
                self.book_level=calibrate(paths,api.open_rgb,stop)
                if not stop.is_set():
                    # 随第一次正常的页面提交保存，续跑使用同一个亮度参照。
                    self.doc['detector_level']=self.book_level
            if limit<=1:
                self._serial(api,todo,stop,notify)
            else:
                self._parallel(todo,stop,notify,limit,workers==0)
            return self.report()
