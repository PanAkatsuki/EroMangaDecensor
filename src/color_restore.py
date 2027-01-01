"""逐页彩色恢复。用实际纸色和墨色测光。色度低频与明度网纹分别反算。"""
from dataclasses import replace

import numpy as np
from PIL import Image

import color_decode
import color_measure
import frame_edit
import inner_tone
import pixel_trace as audit
import polyshape as poly
from rim_geometry import Contour


# Keep public helpers used by scripts and existing integrations.
from color_measure import Palette, blur, luma, estimate, fit_side, coverage, collect
from color_decode import tone_restore


def proxy(im):
    """保留墨线对纸面的相对反差。优先采用有足够动态范围的绿色通道。"""
    src=np.asarray(im.convert('RGB'))
    sample=src[::3,::3].reshape(-1,3)
    lo,hi=np.percentile(sample,[2,90],axis=0)
    span=hi-lo
    idx=1 if span[1]>=.68*max(span) else int(span.argmax())
    if span[idx]<28:
        return im.convert('L').convert('RGB')
    signal=(src[:,:,idx].astype('f')-lo[idx])*(255./span[idx])
    return Image.fromarray(np.rint(signal).clip(0,255).astype('uint8')).convert('RGB')


def shape(r):
    q=inner_tone.simplified(frame_edit.inner(r))
    if sum(a*d-b*c for (a,b),(c,d) in poly.edges(q))<0:
        q=q[::-1]
    j=min(range(len(q)),key=lambda i:tuple(q[i]))
    return q[j:]+q[:j]


def scan(im,existing,scanner,api):
    view=proxy(im)
    boxes,held=api.scan_more(view,existing,scanner,use_context=False)
    # 两条平行白线围住的正常底色常被当成色块。分别检查远离白线的两侧。
    raw=np.asarray(view.convert('L'),dtype='f')
    def supported(r):
        q=shape(r)
        sl=poly.bounds(q,im.size,10)
        y,x=np.ogrid[sl]
        u,v=r.axes()
        ax=x+.5-r.x
        ay=y+.5-r.y
        pos=ax*u[0]+ay*u[1]
        z=ax*v[0]+ay*v[1]
        g=raw[sl]
        valid=abs(pos)<r.w*.5-2.
        drop=[]
        for d in (r.h*.5-z,r.h*.5+z):
            inner=g[valid&(d>=1.9)&(d<=min(7.,r.h*.7))]
            outer=g[valid&(d<=-2.4)&(d>=-7.)]
            if min(len(inner),len(outer))>=12:
                lo,hi=np.percentile(inner,60),np.percentile(outer,60)
                drop.append(float(hi-lo))
        return bool(drop and max(drop)>32. and np.mean(drop)>21.)
    return (tuple(replace(r,book_color=True) for r in boxes if supported(r)),
            tuple((replace(r,book_color=True),note) for r,note in held if supported(r)))


def _recover(raw,y,pal,q,sl,manual,report):
    """Read only the source and inner contour. The outer polygon limits writes later."""
    depth=inner_tone.geometry(q,sl)[0]
    coords=tuple((x-sl[1].start,z-sl[0].start) for x,z in q)
    contour=Contour(y.shape,np.s_[:,:],None,None,coords,depth)
    reading=color_measure.meter(raw,y,pal,depth,contour,manual,report)
    if reading is None:
        return None
    aperture=reading.prepare(y,depth,contour,coords,manual,report)
    period=color_measure.grid_period(y,depth,aperture.floor)
    report['period_px']=period
    return color_decode.recover(raw,y,pal,depth,contour,reading,aperture,manual,period,report)


def solve_page(src,pal,r):
    """Return a candidate patch with write weights clipped to the outer contour."""
    q=shape(r)
    sl=poly.bounds(q,src.shape[:2][::-1],20)
    raw=src[sl].astype('f')
    y=pal.y[sl]
    report=dict(algorithm='color',color_page=True,color_toned=pal.toned,period_px=0.,
                opacity_used=0.,surface_used='color',fine_pixels=0,block_type_used='color')
    audit.patch(sl,np.s_[:,:])
    audit.facts(toned=pal.toned,full_chroma=pal.full_chroma)

    def unchanged(reason=None):
        if reason:
            report.update(color_skip=reason,opacity_used=0.)
        return sl,raw,np.zeros_like(y),report

    if y.size==0 or r.override==0:
        return unchanged()
    if y.size>2400000:
        return unchanged('large')

    decoded=_recover(raw,y,pal,q,sl,r.override,report)
    if decoded is None:
        return unchanged('reference')
    fixed,write=decoded
    inside=poly.raster(r.outline(),sl)&(write>.001)
    return sl,np.clip(fixed,0.,255.),np.where(inside,write,0.),report


def restore(image,regions):
    src=np.asarray(image.convert('RGB'))
    result=src.copy()
    notes=[]
    if not regions:return Image.fromarray(result),notes
    palette=Palette(src)
    weights=np.zeros(src.shape[:2],dtype='f')
    for r in regions:
        notes.append(write_region(src,palette,r,result,weights))
    return Image.fromarray(result),notes


def write_region(src,palette,r,result,weights):
    # 混合页和全彩页使用同一套覆盖权重。始终从原图反算，不叠加前一个框的结果。
    sl,fixed,win,report=solve_page(src,palette,r)
    take=win>weights[sl]
    result[sl][take]=np.rint(fixed[take]).astype('uint8')
    weights[sl][take]=win[take]
    report['color_pixels']=int(take.sum())
    return report
