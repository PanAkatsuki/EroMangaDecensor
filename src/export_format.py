"""单页和批量共享同一份格式约定。"""
from ui_locale import tr
from pathlib import PurePosixPath
from PIL import features

OPTIONS={'webp':tr('无损 WebP'),'png':'PNG'}
DEFAULT='webp' if features.check('webp') else 'png'


def check_format(value):
    if not isinstance(value,str) or value not in OPTIONS:
        raise ValueError(tr('请选择无损 WebP 或 PNG。'))
    return value


def result_name(fmt):
    return 'clean.'+check_format(fmt)


def preview_name(output):
    # 保留文件名中的其他后缀。同名冲突已经在输出计划中处理。
    return str(PurePosixPath(output).with_suffix('.png'))


def write_image(image,path,fmt):
    check_format(fmt)
    if fmt=='webp':
        if not features.check('webp'):
            raise ValueError(tr('当前环境未包含 WebP 编码器，请改用 PNG。'))
        if max(image.size)>16383:
            raise ValueError(tr('WebP 单边最大为 16383 像素，这张图请改用 PNG 保留原尺寸。'))
        image.save(path,format='WEBP',lossless=True,quality=100,method=4,exact=True)
    else:
        image.save(path,format='PNG')

