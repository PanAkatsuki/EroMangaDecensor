"""一本漫画共用一种修复方式。选框控制与修复控制彼此独立。"""
from ui_locale import tr
import app_info as product
import json, os, tempfile, hashlib
from pathlib import Path

TYPES={'uniform':tr('无边缘'),'edge':tr('有边缘')}
SCANNER = 'modern'
COLORS={False:tr('黑白'),True:tr('彩色')}

def check_color(value):
    if type(value) is not bool:raise ValueError(tr('漫画颜色设置无效。'))
    return value

def bind_color(regions,default):
    # 不把整本默认固化为单框指定。显式黑白 False 与跟随 None 必须区分。
    from dataclasses import replace
    check_color(default)
    def bind(r):
        if r.book_color==default:
            return r
        # Old snapshots could pin only the monochrome surface. Resolve it
        # before replacing the book color, including for pending candidates.
        if r.color_override is None and r.surface_override is not None:
            import algorithms
            r=algorithms.normalize(r,r.surface_override)
        return replace(r,book_color=default)
    return tuple(map(bind,regions))

def bind_page(image,regions,held,default):
    image.info['md_book_color']=check_color(default)
    return (bind_color(regions,default),
            tuple(zip(bind_color((r for r,_ in held),default),(why for _,why in held))))

DEFAULT_TYPE='uniform'
_cache={}

def check(kind,scanner='modern'):
    if not isinstance(kind,str) or kind not in TYPES or not isinstance(scanner,str) or scanner not in (SCANNER, 'legacy'):
        raise ValueError(tr('无法识别色块类型或选框方式。'))
    # Old annotations keep their boxes, but every new scan uses the enhanced detector.
    return kind,SCANNER


def requested(region,default):
    """旧标注没有单框类型，继续使用整本默认值。"""
    local=getattr(region,'block_type_override',None)
    return check(default if local is None else local)[0]


def opposite(kind):
    return 'edge' if kind=='uniform' else 'uniform'

def for_document(doc):
    version=str(doc.get('version',''))
    old='5.5' in version and 'Decensor175' not in version and product.NAME not in version
    return check(doc.get('block_type','uniform' if old or 'Decensor175' not in version else 'edge'),
                 doc.get('scanner',SCANNER))

def _file(folder):
    directory=product.data_root()/('' if product.custom_data() else 'books')
    key=os.path.normcase(os.path.abspath(str(folder)))
    return directory/(hashlib.sha256(os.fsencode(key)).hexdigest()+'.json')

def read(folder,fallback=DEFAULT_TYPE):
    fp=_file(folder)
    if fp in _cache:return _cache[fp]
    try:
        source=fp
        if not fp.exists() and not product.custom_data():
            source=(product.previous_file(Path('books')/fp.name)
                    or product.legacy_root()/'2.6-Test'/'books'/fp.name)
        kind=json.loads(source.read_text('utf8'))['block_type']
        if kind in TYPES:return kind
    except (ValueError,KeyError,TypeError,OSError):pass
    return fallback

def remember(folder,kind):
    check(kind)
    fp=_file(folder)
    _cache[fp]=kind
    tmp=None
    try:
        fp.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile('w',encoding='utf8',dir=fp.parent,delete=False) as handle:
            tmp=Path(handle.name)
            json.dump({'block_type':kind},handle)
        tmp.replace(fp)
        return True
    except OSError:
        if tmp:
            try:tmp.unlink(missing_ok=True)
            except OSError:pass
        return False

