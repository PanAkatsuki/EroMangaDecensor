"""老标注外框兼容。2.0 的两种色块类型共用测量、选项和写回。"""
from dataclasses import replace
import numpy as np

def bounds_for_solver(r):
    # 独立编辑的外框只裁剪输出，不能反向改变内框测量位置。
    if not r.vertices or getattr(r,'independent',False):return r
    # 内缩保持原矩形和估计值。仅当顶点移出原框时扩大同向外接矩形。
    axes=np.asarray(r.axes())
    q=(np.asarray(r.vertices)-r.center())@axes.T
    radius=np.array([r.w,r.h])*.5
    low=np.minimum(-radius,q.min(0)+r.margin)
    high=np.maximum(radius,q.max(0)-r.margin)
    if np.allclose(high,radius,atol=1e-8,rtol=0.) and np.allclose(low,-radius,atol=1e-8,rtol=0.):return r
    center=r.center()+.5*(low+high)@axes
    return replace(r,x=float(center[0]),y=float(center[1]),w=float(high[0]-low[0]),h=float(high[1]-low[1]))

def restore(image,regions,*,surface='flat'):
    import repair
    return repair.restore(image,regions,block_type='uniform',surface=surface)
