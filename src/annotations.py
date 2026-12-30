"""批量载入标注与启动前编辑。不请求任何自动检测。"""
from ui_locale import tr
import app_info as product
import bookmode
from pathlib import Path
import json, os, hashlib
from PIL import Image
from clean_batch import checked, digest, output_layout, DONE, FORMAT, explain

def sha(data):
    return hashlib.sha256(data).hexdigest()

def read_doc(api,source,content,claim=None,kind='import'):
    doc=json.loads(content.decode('utf-8-sig'))
    if not isinstance(doc,dict) or not isinstance(doc.get('detections'),list):
        raise ValueError(tr('缺少选框列表，请选择 batch.json 或对应的 detections.json。'))
    actual=digest(source)
    if (claim is not None and actual!=claim) or (doc.get('source_sha256') and doc['source_sha256']!=actual):
        raise ValueError(tr('原图内容不符，未套用标注。'))
    with Image.open(source) as image:
        size=image.size
        if image.getexif().get(274) in (5,6,7,8):size=size[::-1]
    regs=api.decode_marks(doc,size)
    api.held_from(doc,size)
    if 'count' in doc and doc['count']!=len(regs):raise ValueError(tr('框数与记录不符。'))
    doc.update(source_sha256=actual,count=len(regs),input_kind=kind)
    return doc

def load_book(api,source,names,metadata,progress=None,stop=None):
    """先匹配相对路径，再用原图与标注的摘要确认。空列表也是有效标注。"""
    path=Path(metadata).resolve()
    if path.is_dir():path=path/'batch.json'
    source=Path(source).resolve()
    book=json.loads(path.read_text('utf-8-sig'))
    if not isinstance(book,dict) or book.get('format')!=FORMAT or not isinstance(book.get('pages'),list):
        raise ValueError(tr('请选择原有结果目录中的 batch.json。'))
    pairs={}
    for j,row in enumerate(book['pages'],1):
        if not isinstance(row,dict) or not isinstance(row.get('name'),str):raise ValueError(tr('旧批次清单格式无效。'))
        key=os.path.normcase(row['name'])
        if key in pairs:raise ValueError(tr('旧批次包含重名页。'))
        pairs[key]=(j,row)
    entries={}
    errors={}
    for i,name in enumerate(names,1):
        if stop and stop.is_set():raise InterruptedError(tr('已取消导入。'))
        if progress and (i==1 or i%5==0 or i==len(names)):progress(i,len(names))
        pair=pairs.get(os.path.normcase(name))
        if not pair:continue
        j,row=pair
        # 仅透传过、又未人工确认的页面，不代表用户确认它是零框页。
        if row.get('input_kind')=='blank' and row.get('count')==0 and row.get('status') not in ('checked','edited'):
            continue
        if row.get('status') not in DONE:
            errors[name]=tr('旧批次未处理该页。')
            continue
        try:
            fp=checked(path.parent,f'{output_layout(path.parent,book).pages}/{j:06}/detections.json')
            content=fp.read_bytes()
            if not row.get('hash') or sha(content)!=row.get('marks_hash'):
                raise ValueError(tr('旧标注缺失或已更改，未套用。'))
            doc=read_doc(api,checked(source,name),content,row['hash'])
            if row.get('count')!=doc['count']:raise ValueError(tr('标注与清单的框数不符。'))
            entries[name]=doc
        except FileNotFoundError:errors[name]=tr('原图或旧标注文件缺失。')
        except Exception as e:errors[name]=explain(e)
    if not entries:
        why=next(iter(errors.values()),tr('检查文件名和子目录结构是否相同。'))
        raise ValueError(tr('没有匹配到可用的标注。')+why)
    return entries,errors

def decode(api,doc,image,source_sha):
    if source_sha!=doc.get('source_sha256'):raise ValueError(tr('导入后原图内容发生变化，已停止套用该页选框。'))
    image.info['md_book_color']=bookmode.check_color(doc.get('book_color',False))
    return api.decode_marks(doc,image.size),api.held_from(doc,image.size)

def read_snapshot(api,entry,image,source_sha):
    path,expected=entry
    data=path.read_bytes()
    if sha(data)!=expected:raise ValueError(tr('批次保存的输入标注已改变。'))
    return decode(api,json.loads(data.decode('utf8')),image,source_sha)

def snapshot(api,image,regions,held,source_sha,*,surface=None):
    import algorithms
    held=api.available(held,regions)
    color=api.book_default(image,regions)
    settings={} if surface is None else dict(plan=algorithms.default(surface,color),surface=surface)
    return {**settings,'version':product.TITLE,'book_color':color,'source_sha256':source_sha,'image_size_wh':image.size,
            'count':len(regions),'input_kind':'manual','detections':[algorithms.serialize(r,i,{},surface) for i,r in enumerate(regions,1)],
            'withheld':[algorithms.serialize(r,i,{'reason':why},surface) for i,(r,why) in enumerate(held,1)]}

class Draft:
    """批量列表中尚未启动的任务。编辑器保存到本机标注库，用户确认导出后才创建结果目录。"""
    draft=True
    def __init__(self,window):
        self.window=window
        self.names=tuple(window.names)
        self.source=window.source
        self.scanner=window.scanner
        self.block_type=window.block_type
        self.book_color=getattr(window,"book_color",False)
        self.clean_strength=window.clean_strength
        self.surface=window.surface
        self.fmt=window.export_format()
        self.method=window.selected_method()
        self.previous={}
        self.indices=tuple(map(int,window.tree.get_children()))

    def original(self,i):
        return checked(self.source,self.names[i])

    def open_page(self,api,i,withheld=True):
        from dataclasses import replace
        src=self.original(i)
        h=digest(src)
        im=api.open_rgb(src)
        doc=self.window.inputs.get(self.names[i])
        regs,held=decode(api,doc,im,h) if doc is not None else ((),())
        if doc is not None and doc.get('input_kind')!='manual':
            regs=tuple(replace(r,method=self.method) for r in regs)
        regs,held=bookmode.bind_page(im,regs,held,self.book_color)
        self.previous[i]=h
        return im,regs,held

    def stage(self,api,i,image,regions,held):
        if self.window.job or self.window.source!=self.source or tuple(self.window.names)!=self.names:
            raise ValueError(tr('批量列表已变更，请从新列表重新打开页面。'))
        h=self.previous[i]
        if digest(self.original(i))!=h:raise ValueError(tr('原图已变更，未暂存。'))
        return snapshot(api,image,regions,held,h,surface=self.surface)
