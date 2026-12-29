"""单页先写暂存文件，再提交到目标位置。批处理另有自己的整页提交流程。"""
from ui_locale import tr
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import shutil


def check_destination(folder,names):
    if folder.exists() and not folder.is_dir():
        raise FileExistsError(tr('输出位置是已有文件，请选择文件夹。'))
    for name in (*names,'clean.png','clean.webp'):
        p=folder/name
        if p.exists() or p.is_symlink():
            raise FileExistsError(tr('目录中已有 {0}，请另选目录。', f'{name}'))


def _put_new(src,dest,owned):
    # Windows 的 rename 在文件已存在时失败。其他系统以独占方式创建，兼容无硬链接的卷。
    if os.name=='nt':
        src.rename(dest)
        owned.append(dest)
    else:
        with src.open('rb') as read,dest.open('xb') as write:
            owned.append(dest)
            shutil.copyfileobj(read,write)


@contextmanager
def transaction(folder,names,source,expected):
    from clean_batch import digest
    folder=Path(folder)
    existing=folder.exists()
    base=folder if existing else folder.parent
    base.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=base,prefix='.manga-export-') as tmp:
        stage=Path(tmp)/'page'
        stage.mkdir()
        yield stage
        if not all((stage/n).is_file() for n in names):
            raise OSError(tr('导出文件不完整，未提交本页。'))
        if digest(source)!=expected:
            raise ValueError(tr('编辑期间原图已改变，请重新打开后再导出。'))
        check_destination(folder,names)
        if not existing and os.name=='nt':
            # 同卷一次改名，避免留下只包含部分结果的文件夹。
            stage.rename(folder)
            return
        if not existing:folder.mkdir()
        owned=[]
        try:
            for name in names:_put_new(stage/name,folder/name,owned)
        except BaseException:
            for path in reversed(owned):path.unlink(missing_ok=True)
            if not existing:
                try:folder.rmdir()
                except OSError:pass
            raise
