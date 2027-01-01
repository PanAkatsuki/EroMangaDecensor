"""共用写回器。参考框负责测光，实际轮廓只改变与参考框有差异的局部。"""
import pixel_trace as audit
import surfaces
import numpy as np
import polyshape as poly
import poly_tone, engine55, recovery, edge_clean
from split_tone import sample

def simplified(q):
    # 双击在任意线段上插点时，先合并共线段用于采样，保留编辑器中的全部顶点。
    pts=np.asarray(q,dtype='d')
    a=pts-np.roll(pts,1,axis=0)
    b=np.roll(pts,-1,axis=0)-pts
    straight=(abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])<1.e-7)&(np.sum(a*b,axis=1)>0)
    return tuple(p for p,skip in zip(q,straight) if not skip) if straight.any() else q

def changed(r):
    """加点而未改形仍精确走矩形路径。每条线段须完整位于原矩形的某条边上。"""
    if not getattr(r,'inner_vertices',()):return False
    q=(np.asarray(r.inner_vertices)-r.center())@np.asarray(r.axes()).T
    half=np.array([r.w,r.h])*.5
    if np.any(abs(q)>half+1e-6):return True
    on=np.concatenate((abs(q-half)<1.e-6,abs(q+half)<1.e-6),axis=1)
    return not np.all(np.any(on&np.roll(on,-1,axis=0),axis=1))

def geometry(q,box):
    y,x=np.mgrid[box[0],box[1]].astype('f')+.5
    inside=poly.raster(q,box)
    distance,nx,ny=(a.reshape(x.shape) for a in poly_tone.nearest(q,x.ravel(),y.ravel()))
    dist=np.where(inside,distance,-distance).astype('f')
    mask=engine55.cdf(np.clip(dist/engine55.SIGMA,-5,5)).astype('f')
    mask[mask<.001]=0.
    return dist,mask,(nx.astype('f'),ny.astype('f'))

def coverage_map(raw,dist,mask,normals,alpha):
    # 在平涂底上直接测量部分覆盖率，避免硬边的外侧被提亮。
    # 只信任内外底色一致的样本。高反差笔触及狭窄凹口保留几何先验。
    if alpha<.08:return mask
    from split_tone import fade
    y,x=np.nonzero(abs(dist)<1.7)
    if len(y)==0:return mask
    z=dist[y,x]
    nx,ny=normals[0][y,x],normals[1][y,x]
    def at(t,s=0.,image=raw):
        return sample(image,x+(t-z)*nx-s*ny,y+(t-z)*ny+s*nx)
    hi=np.stack([at(-3.2),at(-3.6,-1.),at(-3.6,1.)])
    lo=np.stack([at(3.2),at(3.6,-1.),at(3.6,1.)])
    paper=np.median(hi,axis=0)
    shade=np.median(lo,axis=0)
    pix=raw[y,x]
    t=1.-alpha
    trust=fade(paper,95.,170.)*fade(abs(shade-t*paper),15.,3.)
    trust*=fade(np.ptp(hi,axis=0),22.,4.)*fade(np.ptp(lo,axis=0),17.,3.)
    trust*=fade(at(3.2,image=dist),.5,2.)*fade(-at(-3.2,image=dist),.5,2.)
    observed=(paper-pix)/np.maximum(1.,paper*alpha)
    trust*=fade(abs(observed-mask[y,x]),.56,.28)
    trust*=fade(pix-shade,-11.,-2.)*fade(pix-paper,13.,3.)
    # 拒绝跨越凹口的采样。沿清楚的硬边，覆盖率应为 0 或 1。
    reliable=trust>.8
    binary=abs(np.clip(observed,0,1)-(~np.signbit(z)).astype('f'))<.022
    if reliable.sum()>=24 and binary[reliable].mean()>.972:
        return (~np.signbit(dist)).astype('f')
    value=mask[y,x]+trust*(np.clip(observed,0.,1.)-mask[y,x])
    mask[y,x]=np.where(value<.001,0.,value)
    return mask

def tiles(gray,q,ref):
    rows,cols=poly.bounds(q+ref,gray.shape[::-1],pad=7)
    # 只在图像附近分块，避免大轮廓产生整页的特征数组。
    pad=28
    for y in range(rows.start,rows.stop,384):
        for x in range(cols.start,cols.stop,384):
            b,e=min(y+384,rows.stop),min(x+384,cols.stop)
            box=np.s_[y-pad:b+pad,x-pad:e+pad]
            yy=np.clip(np.arange(y-pad,b+pad),0,gray.shape[0]-1)
            xx=np.clip(np.arange(x-pad,e+pad),0,gray.shape[1]-1)
            raw=gray[np.ix_(yy,xx)].astype('f')
            yield np.s_[y:b,x:e],np.s_[pad:pad+b-y,pad:pad+e-x],raw,box


def _mix(d0,d1):
    # 只让旧边、新边附近和内外归属改变的区域参与。避免亚像素移动触发硬切。
    delta=np.clip(abs(d1-d0)/1.15,0.,1.)
    band=np.clip((3.75-np.minimum(abs(d0),abs(d1)))/2.5,0.,1.)
    band[np.signbit(d0)!=np.signbit(d1)]=1.
    return delta**2*(3.-2.*delta)*band**2*(3.-2.*band)

def _baseline(box,patch,raw):
    # 将同一份矩形结果映射到当前小块。允许多边形扩展到原采样窗口之外。
    original,values,window=patch
    target=raw.astype(float)
    cov=np.zeros_like(target)
    dest=[]
    src=[]
    for s,t in zip(original,box):
        start,stop=max(s.start,t.start),min(s.stop,t.stop)
        if start>=stop:return target,cov
        dest.append(slice(start-t.start,stop-t.start))
        src.append(slice(start-s.start,stop-s.start))
    target[tuple(dest)]=values[tuple(src)]
    cov[tuple(dest)]=window[tuple(src)]
    target[cov<=0]=raw[cov<=0]
    return target,cov

def _local(raw,keep,dist,mask,normals,take,alpha,step,report,cleanup,screen,grid=None):
    trans=1.-alpha
    mode=report.get('recovery_method','classic')
    strength=report.get('split_strength',0)
    level=report.get('blend_strength',0)
    line_level=report.get('line_strength',0)
    count=report.get('profile_count',0)
    confidence=report.get('profile_confidence',0.)
    base=np.minimum(255.,raw/np.maximum(.05,1.-alpha*mask))
    fixed=base
    info={}
    if grid is not None:
        from surfaces import BALANCED
        if report.get('surface_requested') in BALANCED:
            from screen_balance import filter_tone
        else:
            from adaptive_screen import filter_tone
        fixed=filter_tone(base,mask,grid)
    elif step:
        scale=engine55.noise_scale(base,dist,step)
        fixed=engine55.phase_filter(base,mask,scale,step)
        fixed=engine55.local_continuity(fixed,dist,mask,scale,step)
        if alpha>.64:fixed=engine55.dense_screen(fixed,mask,dist,step,alpha)
        if step>=3:fixed=engine55.match_dots(fixed,mask,dist,step)
    elif strength:
        # 有符号距离以真实边段为准。凹角两侧分别沿最近边的内法向取样。
        profile=(trans,mask,dist,count,confidence,np.zeros((1,3)))
        protect=(dist>.9)&(raw>255.*trans+18.)
        fixed=base.copy()
        if min(raw.shape)>1:
            y,x=np.nonzero((abs(dist)<3.85)&(mask>0)&~protect)
            nx,ny=normals[0][y,x],normals[1][y,x]
            z=dist[y,x]
            # 跳过内侧太窄或外侧有另一片色块的窄缝。
            ok=(sample(dist,x+(4.5-z)*nx,y+(4.5-z)*ny)>1.)&(sample(dist,x-(z+3.)*nx,y-(z+3.)*ny)<-1.)
            y,x,nx,ny,z=(v[ok] for v in (y,x,nx,ny,z))
            if len(y):
                fixed[y,x]=poly_tone.boundary(raw,x,y,z,nx,ny,trans,base[y,x])
                info['edge_pixels']=len(y)
        if level and mode!='classic' and .18<=alpha<=.95:
            if line_level:
                from strokes import adjust
                fixed=adjust(raw,fixed,dist,mask,alpha,info,None,normals,line_level)
            fixed,_=recovery.apply(raw,fixed,mask,profile,mode in ('v13','local'),level/100.,
                  0,info,None,normals,detail_mode=mode in ('local','adaptive'),lines=bool(line_level),screen=screen)
            if cleanup and mode in ('local','adaptive'):
                allowed=np.zeros_like(mask,dtype=bool)
                allowed[keep]=take
                cleaned=edge_clean.clean(fixed,raw,profile,None,normals,allowed,edge_clean.level(cleanup))
                info['edge_clean_pixels']=int(np.count_nonzero(np.rint(cleaned)!=np.rint(fixed)))
                fixed=cleaned
        fixed=np.where(protect,raw,fixed)
        fixed=base+(fixed-base)*(strength/100.)
    return np.where(mask>0,fixed,raw)

def _write(src,gray,result,weights,r,region,fixed,cov):
    take=(cov>weights[region])&poly.raster(r.outline(),region)
    if not take.any():return
    delta=np.rint(fixed[take])-gray[region][take]
    result[region][take]=np.clip(src[region][take]+delta[:,None],0,255).astype(np.uint8)
    weights[region][take]=cov[take]

def _grid_tile(gray,r,ref,q,patch,alpha,step,report,grid,raw,box,sl,keep,
               dist,mask,normals,weights,modified,initial,edge_candidates=()):
    from finish_restore import (available,edges,screen_edges,paper_edges,
                                needs_tone_rim,tone_edges,remaining_edges)
    flat=report.get('v2_algorithm')=='flat'
    if patch is None:
        y,x=np.ogrid[box]
        u,v=r.axes()
        a,b=x+.5-r.x,y+.5-r.y
        g=lambda d:engine55.cdf(np.clip(d/engine55.SIGMA,-5,5))
        cov=g(r.w*.5-abs(a*u[0]+b*u[1]))*g(r.h*.5-abs(a*v[0]+b*v[1]))
        cov[cov<.001]=0.
        if modified:
            mix=_mix(geometry(ref,box)[0],dist)
            cov+=mix*(mask-cov)
            report['contour_pixels']+=int(np.count_nonzero(mix[keep]))
        fixed=np.minimum(255.,raw/np.maximum(.05,1.-alpha*cov))
    else:
        fixed,cov=_baseline(box,patch,raw)
        mix=_mix(geometry(ref,box)[0],dist)
        if np.any(mix):
            mask=coverage_map(raw,dist,mask,normals,alpha)
            cov+=mix*(mask-cov)
            local=_local(raw,keep,dist,mask,normals,mix[keep]>0,alpha,step,report,0,False,grid)
            fixed+=mix*(local-fixed)
            inside=(mix[keep]>0)&(cov[keep]>weights[sl])&poly.raster(r.outline(),sl)
            report['contour_pixels']+=int(inside.sum())
    audit.patch(sl,keep)
    audit.record('polygon' if modified else 'inverse',fixed)
    active=np.any((cov[keep]>0)&(abs(dist[keep])<3.))
    # 若边恰好贴着分块线，邻块可能只有参照像素，也必须参与整边测光。
    if flat or active or (initial is not None and np.any(abs(dist[keep])<6.2)):
        valid=tuple(slice(max(0,-s.start),min(n-s.start,s.stop-s.start)) for s,n in zip(box,gray.shape))
        polygon=tuple((x-box[1].start,y-box[0].start) for x,y in q)
        write=np.zeros(raw.shape,'f')
        write[keep]=(cov[keep]>weights[sl])&poly.raster(r.outline(),sl)
        owned=write
        from rim_geometry import Contour
        contour=Contour(raw.shape,valid,None,grid,polygon,dist)
        if active and report.get('v2_algorithm'):
            from adaptive_border import analyze_contour
            fixed=analyze_contour(raw,fixed,cov,contour,alpha,report,
                                  edge_hint=report.get('edge_hint'),grid=grid,write=write)
            write=available(contour,write)>0
        if flat:
            if write.any():
                from flat_restore import refine
                fixed=refine(raw,fixed,cov,dist,alpha,report,write,contour=contour)
            return fixed[keep],cov[keep]
        reference=fixed
        if active:
            fixed=edges(raw,reference,cov,None,valid,alpha,grid,report,
                        polygon=polygon,depth=dist,write=write,contour=contour)
        if initial is not None:
            initial.collect(contour,box,keep,raw,cov,reference,fixed,write)
        before_paper=fixed
        if active and grid is not None and len(report.get('phase_grids',()))<=1:
            fixed=screen_edges(reference,fixed,cov,alpha,grid,contour,report,write)
        if active and .12<alpha<.86 and len(report.get('phase_grids',()))<=1:
            fixed=paper_edges(before_paper,fixed,cov,grid,contour,report,write)
            if grid is not None or needs_tone_rim(report):
                if grid is None:
                    fixed=tone_edges(reference,fixed,cov,contour,report,write)
                fixed=remaining_edges(raw,reference,fixed,cov,contour,grid,report,write)
            if modified and report.get('v2_algorithm')==surfaces.GRID:
                import rim_local
                fixed=audit.apply('rim_local',rim_local.correct,reference,fixed,cov,write>0,
                                  contour,grid,report,raw,edge_candidates,recheck=True,alpha=alpha)
        if active and contour.responses is not None:
            import side_response
            fixed=audit.apply('side_response',side_response.finish,fixed,cov,contour,owned,report)
    return fixed[keep],cov[keep]


def commit(src,gray,result,weights,r,patch,alpha,step,report,cleanup=0,grid=None,*,edge_candidates=()):
    modified=changed(r)
    if not modified and patch is not None:
        _write(src,gray,result,weights,r,*patch)
        return
    ref=tuple(tuple(r.point(a,b)) for a,b in ((-1,-1),(1,-1),(1,1),(-1,1)))
    q=simplified(r.inner_vertices) if modified else ref
    if modified:report.update(inner_points=len(r.inner_vertices),inner_polygon=True,contour_pixels=0)
    use_rim=alpha>0 and (report.get('v2_algorithm') in ('flat',surfaces.GRID) or (
             report.get('surface_requested')==surfaces.GRID and report.get('block_type_used')=='uniform'))
    if use_rim and modified:
        # 凹角可能有两条等距法线。统一计算方向和首点，编辑器中的原始顶点保持原样。
        q=tuple((float(x),float(y)) for x,y in q)
        if sum(a*d-b*c for (a,b),(c,d) in poly.edges(q))<0:
            q=q[::-1]
        first=min(range(len(q)),key=lambda i:tuple(q[i]))
        q=q[first:]+q[:first]
    initial=None
    if use_rim and modified and report.get('v2_algorithm')!='flat' and grid is not None and .12<alpha<.86:
        from edge_bands import Polygon
        initial=Polygon(q,alpha,grid)
    for sl,keep,raw,box in tiles(gray,q,ref):
        dist,mask,normals=geometry(q,box)
        if use_rim:
            # 实际内框的反算在此完成。带上下文的分块进入原有分段及同相位修正，
            # 只提交当前块，避免在前面的参考矩形上先修一次。
            fixed,cov=_grid_tile(gray,r,ref,q,patch,alpha,step,report,grid,raw,box,sl,keep,
                                 dist,mask,normals,weights,modified,initial,edge_candidates)
        elif patch is None:
            # 超大选区沿用分块反算，仍按实际边界裁剪。
            y,x=np.ogrid[sl]
            u,v=r.axes()
            a,b=x+.5-r.x,y+.5-r.y
            g=lambda d:engine55.cdf(np.clip(d/engine55.SIGMA,-5,5))
            cov=g(r.w*.5-abs(a*u[0]+b*u[1]))*g(r.h*.5-abs(a*v[0]+b*v[1]))
            cov[cov<.001]=0.
            mix=_mix(geometry(ref,sl)[0],dist[keep])
            cov+=mix*(mask[keep]-cov)
            fixed=np.minimum(255.,raw[keep]/np.maximum(.05,1.-alpha*cov))
            report['contour_pixels']+=int(np.count_nonzero(mix))
        else:
            fixed,cov=_baseline(sl,patch,raw[keep])
            old_dist=geometry(ref,sl)[0]
            mix=_mix(old_dist,dist[keep])
            if np.any(mix):
                mask=coverage_map(raw,dist,mask,normals,alpha)
                cov+=mix*(mask[keep]-cov)
                take=(mix>0)&(cov>weights[sl])&poly.raster(r.outline(),sl)
                if alpha and take.any():
                    local=_local(raw,keep,dist,mask,normals,take,alpha,step,report,cleanup,
                                 bool((report['surface_requested'] in ('auto','screen') or report['surface_used']=='screen') and getattr(r,'fine',True)),grid)
                    fixed+=mix*(local[keep]-fixed)
                    report['contour_pixels']+=int(take.sum())
        if not use_rim and audit.active() is not None and audit.active().edged:
            audit.patch(sl,np.s_[:,:])
            audit.record('edge_shape',fixed)
        _write(src,gray,result,weights,r,sl,fixed,cov)
    if initial is not None:
        trace=audit.active()
        if trace is not None:prior_rgb=result[trace.region].copy()
        initial.finish(src,gray,result,report)
        if trace is not None:
            trace.polygon_initial(prior_rgb,result[trace.region])
