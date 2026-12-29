"""仅用几何图检验内框多边形、凹口、手动透明度和写入范围。"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from dataclasses import replace
import cv2
import numpy as np
from PIL import Image
import clean_beta as api, frame_edit as frames, repair, polyshape as poly, inner_tone as tone
from refit import allow_rim

def sample_case(angle=0.,blur=.0,screen=False):
    size=(198,164)
    r=allow_rim(api.Region(99,82,120,68,angle))
    q=[(-1,-1),(-.5,-1),(-.5,.15),(.18,.15),(.18,-1),(1,-1),(1,1),(-1,1)]
    r=frames.inner_shape(r,[r.point(a,b) for a,b in q])
    q=r.inner_vertices
    y,x=np.mgrid[:size[1],:size[0]]
    fg=poly.raster(q,np.s_[0:size[1],0:size[0]])
    m=fg.astype('f')
    if blur:m=cv2.GaussianBlur(m,(7,7),blur)
    ref=np.full_like(m,220.)
    ref[(y>=84)&(y<86)]=42
    if screen:ref-=(np.cos(x*2*np.pi/4)*np.cos(y*2*np.pi/4)>0.4)*35
    raw=np.rint(ref*(1.-m*.6)).astype('uint8')
    im=Image.fromarray(raw).convert('RGB')
    return im,r,ref,raw,fg

def run():
    for angle,blur in [(0,0),(0,.54),(17.,.54),(89.,.75)]:
        im,r,ref,raw,fg=sample_case(angle,blur)
        outside=~cv2.dilate(fg.astype('uint8'),np.ones((7,7),'uint8')).astype(bool)
        inp=cv2.erode(fg.astype('uint8'),np.ones((9,9),'uint8')).astype(bool)
        near=~(outside|inp)
        assert tone.changed(r)
        assert api.decode_marks({'image_size_wh':im.size,'detections':[r.json(1,{})]},im.size)==(r,)
        for kind in ('uniform','edge'):
            a,info=repair.restore(im,[r],block_type=kind)
            g=np.asarray(a.convert('L'))
            assert info[0].get('inner_polygon') and abs(info[0]['opacity_used']-.6)<.02
            delta=abs(g-ref)
            assert np.all(g[outside]==raw[outside])
            assert delta[inp].mean()<5
            print(kind,angle,blur,'mae core / edge / max edge / changed outside',*[round(float(k),3) for k in
                 [delta[inp].mean(),delta[near].mean(),delta[near].max(),np.sum(g[~fg]!=raw[~fg])]],flush=True)
            narrow=frames.contour(r,[r.point(a,b) for a,b in [(-1,-1),(.65,-1),(.55,1),(-1,1)]],'outer')
            m=np.asarray(poly.mask(im.size,[narrow]))>0
            fx=repair.restore(im,[narrow],block_type=kind)[0]
            assert np.array_equal(np.asarray(fx)[m],np.asarray(a)[m])
            assert np.array_equal(np.asarray(fx)[~m],np.asarray(im)[~m])
            assert np.array_equal(im,repair.restore(im,[replace(r,override=0.)],block_type=kind)[0])
            reverse=frames.inner_shape(r,r.inner_vertices[::-1])
            rev=repair.restore(im,[reverse],block_type=kind)[0]
            assert abs(np.asarray(a,dtype='f')-np.asarray(rev,dtype='f')).mean()<.25
    im,r,ref,raw,fg=sample_case(16.,.4,True)
    for mode in ('local','classic','v13','adaptive'):
        x=replace(r,method=mode)
        out,rep=repair.restore(im,[x])
        assert np.isfinite(np.asarray(out)).all() and rep[0]['inner_points']==8
    for q in (r.inner_vertices[0:2],tuple((x,y) for x,y in [(3,4),(34,24),(3,24),(33,1)]),[(float('nan'),3),(5,8),(7,3)]):
        bad=r.json(1,{})
        bad['inner_vertices_xy']=q
        try:api.decode_marks({'image_size_wh':im.size,'detections':[bad]},im.size)
        except ValueError:continue
        raise AssertionError(q)
    print('concavity, outer clipping, opacity, winding, modes and malformed input OK',flush=True)
if __name__=='__main__':run()

