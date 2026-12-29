"""合成样本的历史输出验证工具，仅供测试。"""
from dataclasses import replace
import numpy as np
import repair
import surfaces
import polyshape

def render(image, regions, kind, clean, phase=False):
    """整页按同一顺序处理，以保留同页先验、重叠关系和手动不透明度。"""
    def one(mode):
        boxes=tuple(replace(r,surface_override=mode) for r in regions)
        return repair.restore(image,boxes,block_type=kind,clean_strength=clean,surface=mode)
    if phase:return one(surfaces.V16),one(surfaces.GRID)
    return one(surfaces.PREVIOUS),one(surfaces.V26)


def differences(left,right,items):
    """在最终两栏图像上计数。外框重叠部分计入各自选区。"""
    a,b=np.asarray(left),np.asarray(right)
    if np.array_equal(a,b):return True,(0,)*len(items)
    counts=[]
    for r in items:
        q=r.outline()
        sl=polyshape.bounds(q,left.size)
        diff=a[sl]!=b[sl]
        if diff.ndim==3:diff=diff.any(axis=2)
        counts.append(int(np.count_nonzero(diff & polyshape.raster(q,sl))))
    return False,tuple(counts)


