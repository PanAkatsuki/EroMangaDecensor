"""只创建可编辑标注。工作进程只读原图，由协调线程逐页提交到现有草稿。"""
from ui_locale import tr
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context

from PIL import Image
import annotations
from clean_batch import checked, digest, explain, worker_count, _worker_setup


def detect_one(path,scanner,level,color):
    import clean_beta as api
    sha=digest(path)
    image,boxes,held=api.prepare_full(path,scanner=scanner,book_level=level,book_color=color)
    try:
        doc=annotations.snapshot(api,image,boxes,held,sha)
        doc.update(input_kind='detected',scanner='modern',detector_level=level)
        return doc
    finally:
        image.close()


def _results(source,todo,options,limit,automatic,stop,emit):
    if limit==1:
        for i,name in todo:
            if stop.is_set():break
            emit(('start',i))
            try:doc=detect_one(checked(source,name),*options)
            except Exception as exc:yield i,name,None,explain(exc)
            else:yield i,name,doc,''
        return
    # 与批量导出相同，自动并行按图像面积预留内存。暂停时只等待已派发的页面。
    sent=0
    pending={}
    cost=0
    with ProcessPoolExecutor(max_workers=limit,mp_context=get_context('spawn'),initializer=_worker_setup) as pool:
        while pending or (sent<len(todo) and not stop.is_set()):
            while sent<len(todo) and len(pending)<limit and not stop.is_set():
                i,name=todo[sent]
                try:
                    path=checked(source,name)
                    if not cost:
                        cost=1
                        if automatic:
                            with Image.open(path) as head:
                                cost=min(limit,1+(head.width*head.height-1)//6000000)
                    if cost+sum(item[2] for item in pending.values())>limit:break
                    if stop.is_set():break
                    work=pool.submit(detect_one,path,*options)
                except BrokenProcessPool:raise
                except Exception as exc:yield i,name,None,explain(exc)
                else:
                    pending[work]=(i,name,cost)
                    emit(('start',i))
                cost=0
                sent+=1
            if not pending:continue
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for task in done:
                i,name,_=pending.pop(task)
                try:doc=task.result()
                except BrokenProcessPool:raise
                except Exception as exc:yield i,name,None,explain(exc)
                else:yield i,name,doc,''


def run(catalog,sid,source,todo,settings,workers,stop,emit):
    """todo 只含没有保存过标注的页。版本 0 可避免覆盖并发提交的手调页。"""
    if not todo:return
    import clean_beta as api
    from book_level import calibrate
    scanner='modern'
    color=settings['book_color']
    level=None
    if not color and not settings['recursive']:
        if 'scan_level' in settings:
            level=settings['scan_level']
        else:
            paths=[checked(source,n) for _,n in todo]
            level=calibrate(paths,api.open_rgb,stop)
            if stop.is_set():return
            catalog.touch(sid,settings=dict(settings,scan_level=level))
            emit(('level',level))
    limit=min(worker_count(workers),len(todo))
    try:
        for i,name,doc,reason in _results(source,todo,(scanner,level,color),limit,workers==0,stop,emit):
            if doc is not None:
                try:
                    if digest(checked(source,name))!=doc['source_sha256']:
                        raise ValueError(tr('检测期间原图发生变化，未保存本页。'))
                except Exception as exc:
                    doc,reason=None,explain(exc)
            if doc is None:
                emit(('failed',i,reason))
            else:
                # 每页单独提交。保存失败时停止，禁止把未写入的标注显示为已完成。
                version=catalog.save(sid,name,doc,0)
                emit(('saved',i,doc,version))
    except BrokenProcessPool as exc:
        raise RuntimeError(tr('标注进程意外退出，已保存的页面仍可使用。可降低并行页数后继续。')) from exc
