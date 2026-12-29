"""无边缘网点的局部暗边回归。输入只有合成的灰阶信号和几何轮廓。"""
from dataclasses import replace
from unittest.mock import patch
import numpy as np
import cv2
from PIL import Image
import clean_beta as api
import finish_restore, phase_rim, segment_rim, frame_edit, inner_tone, polyshape, repair, surfaces
from test_adaptive_screen import solve



def sample(width=51.,height=12.,angle=4.,period=3.44,shape=False,case='halo',seed=17):
    h,w = 156,190
    r = api.Region(95.,78.,width,height,angle,override=.46,independent=True)
    q = ((-1,-1),(1,-1),(1,1),(-1,1))
    if shape:
        q = ((-1,-1),(-.38,-1),(-.15,.25),(.36,.25),(.36,-.9),(1,-1),(.9,1),(-1,1))
    q = tuple(tuple(r.point(*p)) for p in q)
    if shape:
        r = frame_edit.inner_shape(r,q)
    y,x = np.mgrid[:h,:w]
    d,win,_ = inner_tone.geometry(q,np.s_[0:h,0:w])
    ref = 172.+.15*(x-91.)
    if period:
        ref += 78.*np.cos(2.*np.pi*(x+.3)/period)*np.cos(2.*np.pi*(y+.1)/period)
    if case=='line':
        ref -= 45.*np.exp(-.5*((d-.18)/.27)**2)
    if case=='shadow':
        ref -= 17.*np.exp(-.5*((d-.38)/.83)**2)
    ink = abs(x+.24*y-129.)<.95
    ref[ink] = 12.
    defect = .17*np.exp(-.5*((d-.83)/.64)**2) if case=='halo' else 0.
    noise = np.random.default_rng(seed).normal(0.,1.9,d.shape)
    raw = ref*(1.-win*r.override)*(1.-defect)+noise
    return Image.fromarray(np.rint(raw).clip(0,255).astype('uint8')),r,ref,d,ink


def legacy(raw,pixels,win,bar,keep,alpha,grid,report,**kw):
    # v1.12 的正常矩形执行两个历史阶段，非矩形和无周期不调用。
    if bar is None or grid is None:
        return pixels
    fixed=segment_rim.refine(raw,pixels,win,bar,keep,alpha,grid,None,report)
    return phase_rim.refine(pixels,fixed,win,bar,keep,alpha,grid,None,report)


def compare():
    for args in ((46,8,37,3.44),(26,7,13,3.),(62,6,52,2.97),
                 (100,50,19,3.44,True),(105,55,0,0,True),(51,13,3,0)):
        for case in ('halo','line','shadow','clean'):
            im,r,ref,d,ink=sample(*args,case=case)
            # Exclude the later luminance-only pass from the legacy baseline.
            with patch.object(finish_restore,'edges',legacy), patch.object(
                    finish_restore,'needs_tone_rim',return_value=False):
                a,m=solve(im,r,surfaces.GRID)
            b,n=solve(im,r,surfaces.GRID)
            dif=a!=b
            assert 'rim_sides' in n and n['rim_sides']==(8 if r.inner_vertices else 4)
            assert n['opacity_used']==m['opacity_used']==r.override
            assert not dif[ink|(d< -1.451)|(d>=3.001)].any()
            assert not (a>b).any()
            if case!='halo':
                assert not dif.any(),(args,case,dif.sum())
                continue
            use=(d>-.2)&(d<1.75)&~ink
            err=[abs(z-ref)[use].mean() for z in (a,b)]
            assert err[1]<err[0] and dif.sum()>0,(args,err)
            assert n.get('phase_edge_pixels',0)+n['segment_pixels']+n.get('tone_rim_pixels',0)+n.get('dark_rim_pixels',0)==int(dif.sum())
            print('edge MAE',args,np.round(err,3),flush=True)


def geometry():
    im,r,_,d,_=sample(100,50,19,3.44,True)
    # 实际轮廓只进入一次边缘流程，不在原矩形上提前执行。
    with patch.object(segment_rim,'refine',wraps=segment_rim.refine) as seg, \
         patch.object(phase_rim,'refine',wraps=phase_rim.refine) as phase:
        a,n=solve(im,r,surfaces.GRID)
        assert seg.call_count==phase.call_count==1
        assert seg.call_args.kwargs['contour'] is phase.call_args.kwargs['contour']
        assert seg.call_args.kwargs['contour'].count==8
    q=r.inner_vertices
    reverse=replace(r,inner_vertices=q[::-1])
    assert np.array_equal(a,solve(im,reverse,surfaces.GRID)[0])
    # 凹口处远离参考矩形的真实边段也必须发生修正。
    with patch.object(finish_restore,'edges',legacy):
        before,_=solve(im,r,surfaces.GRID)
    rect=tuple(tuple(r.point(i,j)) for i,j in ((-1,-1),(1,-1),(1,1),(-1,1)))
    original=inner_tone.geometry(rect,np.s_[0:im.height,0:im.width])[0]
    assert np.any((abs(original)>5.)&(abs(d)<2.)&(a!=before))
    cut=replace(r,vertices=((35.,9.),(93.,9.),(93.,129.),(35.,129.)))
    keep=polyshape.raster(cut.outline(),np.s_[0:im.height,0:im.width])
    b,_=solve(im,cut,surfaces.GRID)
    assert np.array_equal(b[~keep],np.asarray(im)[~keep])
    assert np.array_equal(b[keep],a[keep])
    # 重叠选框不重复写回。
    twice,_=repair.restore(im,[r,r],block_type='uniform',surface=surfaces.GRID)
    assert np.array_equal(twice.convert('L'),a)
    clipped=im.crop((70,20,im.width,im.height))
    shifted=replace(r,x=r.x-70,y=r.y-20,inner_vertices=tuple((x-70,y-20) for x,y in q))
    solve(clipped,shifted,surfaces.GRID)


def routing():
    im,r,*_=sample(46,8,37,3.44)
    with patch.object(finish_restore,'edges',side_effect=AssertionError('unexpected rim')):
        for kind,mode in [('uniform','flat'),('edge','flat'),('edge',surfaces.GRID)]:
            solve(im,r,mode,kind)
            solve(im,replace(r,surface_override=mode,block_type_override=kind),surfaces.GRID)
        assert np.array_equal(solve(im,replace(r,override=0.),surfaces.GRID)[0],im)
    override=replace(r,surface_override=surfaces.GRID,block_type_override='uniform')
    a,n=solve(im,override,'flat','edge')
    assert n['rim_sides']==4 and n['phase_edge_pixels']>0
    im,r,*_=sample(18.,5.,-33.,0.,case='clean')
    _,n=solve(im,r,surfaces.GRID)
    assert n['rim_sides']==4 and 'segment_pixels' in n
    assert 'phase_edge_pixels' not in n
    # 跨多个计算块的超大矩形，外框裁剪仍然有效。
    canvas=Image.new('L',(1120,1120),130)
    r=api.Region(560.,560.,1060.,1060.,0.,override=.4,independent=True,
                 vertices=((0.,0.),(600.,0.),(600.,1120.),(0.,1120.)))
    big,n=solve(canvas,r,surfaces.GRID)
    assert n['algorithm']=='simple' and n['rim_sides']==4
    assert (big[:,600:]==130).all() and big[560,560]>130


def polygons():
    for n in (3,5,10,13):
        for angle in (0.,):
            r=api.Region(94.,78.,125.,64.,angle,override=.48,independent=True)
            t=np.arange(n)*2*np.pi/n+.17
            radius=(np.where(np.arange(n)%2,.57,1.) if n>5 else np.ones(n))
            q=tuple(tuple(r.point(x,y)) for x,y in zip(radius*np.cos(t),radius*np.sin(t)))
            r=frame_edit.inner_shape(r,q)
            y,x=np.mgrid[:156,:190]
            d,win,_=inner_tone.geometry(q,np.s_[0:156,0:190])
            ref=160.+70.*np.cos(2*np.pi*(x+.3)/3.44)*np.cos(2*np.pi*(y+.1)/3.44)
            raw=ref*(1.-win*r.override)*(1.-.19*np.exp(-.5*((d-.87)/.65)**2))
            im=Image.fromarray(np.rint(raw).clip(0,255).astype('uint8'))
            with patch.object(finish_restore,'edges',legacy):
                a,_=solve(im,r,surfaces.GRID)
            b,rep=solve(im,r,surfaces.GRID)
            assert rep['rim_sides']==n and not np.any((a!=b)&(abs(d)>3.01))
            assert np.array_equal(b,solve(im,replace(r,inner_vertices=q[::-1]),surfaces.GRID)[0])
            errors=[np.abs(z-ref)[(d>0.)&(d<1.6)].mean() for z in (a,b)]
            shifted=q[2:]+q[:2]
            assert np.array_equal(b,solve(im,replace(r,inner_vertices=shifted),surfaces.GRID)[0])
            assert errors[1]<errors[0]


if __name__=='__main__':
    cv2.setNumThreads(1)
    with np.errstate(invalid='raise',divide='raise'):
        compare()
        geometry()
        routing()
        polygons()
    print('Integrated rim geometry, single pass, route isolation and clipping OK',flush=True)
