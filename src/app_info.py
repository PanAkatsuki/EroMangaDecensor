"""产品和文件版本只在此处维护。内部算法标识和旧版清单格式独立保留。"""
import os
import re
from pathlib import Path

NAME='EroMangaDecensor'
VERSION='v1.1'
TITLE=f'{NAME} {VERSION}'
FILE_STEM=f'{NAME}-{VERSION}'


def legacy_13(doc):
    """只有旧产品 1.3 的已发布标注才需要兼容旧的分区方法。"""
    version=str(doc.get('version',''))
    return 'mangadecensor' not in version.casefold() and bool(re.search(r'(?<![0-9.])1\.3(?![0-9])',version))


def custom_data():
    return os.getenv('MANGADECENSOR_PREFS_DIR')


def _local():
    return Path(os.getenv('LOCALAPPDATA') or Path.home())


def data_root():
    custom=custom_data()
    return Path(custom) if custom else _local()/NAME


def legacy_root():
    return _local()/'Decensor175'


def previous_file(filename):
    """Look up an existing MangaDecensor file without writing to the old profile."""
    if custom_data():
        return None
    root = _local()/'MangaDecensor'
    folders = [f'Preview-1.0.{n}' for n in range(37, 0, -1)] + ['Stable']
    if filename in ('library.sqlite3', 'rotation.json'):
        first = 1 if filename == 'library.sqlite3' else 11
        folders.extend(f'Test-1.{n}' for n in range(26, first-1, -1))
    if filename == 'library.sqlite3':
        folders.append('')
    return next((root/f/filename for f in folders if (root/f/filename).is_file()), None)


def windows_version():
    parts=tuple(int(x) for x in VERSION.removeprefix('v').split('-')[0].split('.'))
    numeric=parts+(0,)*(4-len(parts))
    meta={'FileDescription':TITLE,'FileVersion':'.'.join(map(str,numeric)),
          'OriginalFilename':FILE_STEM+'.exe','ProductName':NAME,
          'ProductVersion':VERSION,'InternalName':NAME}
    fields=',\n  '.join(f'StringStruct({k!r},{v!r})' for k,v in meta.items())
    return f"""VSVersionInfo(
 ffi=FixedFileInfo(filevers={numeric},prodvers={numeric},mask=0x3f,flags=0,OS=0x40004,fileType=1,subtype=0,date=(0,0)),
 kids=[StringFileInfo([StringTable('080404B0',[
  {fields}
 ])]),VarFileInfo([VarStruct('Translation',[2052,1200])])])
"""
