"""用矩形的边界找出短条和遮挡色块，选区内独立估计灰度。"""
from rectangles import fit, around
import numpy as np
from PIL import Image, ImageFilter


def dilate(mask, radius=1):
    return np.asarray(Image.fromarray(mask.astype('uint8')*255).filter(ImageFilter.BoxBlur(radius))) > 0


def mean(g, radius=1):
    return np.asarray(Image.fromarray(g).filter(ImageFilter.BoxBlur(radius)))


def axes(m):
    y,x = np.where(m)
    step=max(1,len(x)//3000)
    points=np.column_stack((x[::step],y[::step])).astype(float)
    center=points.mean(0)
    pts=points-center
    e,v=np.linalg.eigh(pts.T@pts)
    if e[1] < 1:
        return None
    u=v[:,1]
    n=np.array([-u[1],u[0]])
    s,t=pts@u,pts@n
    ends=np.percentile(s,[.5,99.5])
    sides=np.percentile(t,[.5,99.5])
    length,width=np.ptp(ends)+1,np.ptp(sides)+1
    if length < width:
        length,width=width,length
        u,n=n,u
    return length,width,u,n


def layers(gray, point, strict=False):
    from clean_flat import components
    avg=mean(gray)
    levels=[54,84,113,148,181]
    if not strict:
        i,j=point[1],point[0]
        v=float(avg[i,j])
        local=avg[max(0,i-54):i+55,max(0,j-54):j+55]
        hi=float(np.percentile(local,91))
        if v>218 or hi<v+12:
            return
        levels=sorted(set([int(v+(hi-v)*k) for k in (.21,.37,.5,.64,.78)]+[int(v+12)]))
    limit=gray.size*.72
    for upper in levels:
        low=0 if not strict else max(7,.08*upper)
        mask=(avg>=low)&(avg<upper)
        if not strict:
            mask &= gray<=max(upper+52, 1.6*upper)
        # 去掉网点、细墨线造成的单像素细桥。另试一次允许内部有暗笔画的分支。
        stable=mean(mask.astype('uint8')*255)>=165
        if not strict:
            stable=~dilate(~dilate(stable,1),1)
        for x,y,m in components(stable, 32, limit, point):
            h,w=m.shape
            if min(h,w)<4 or max(h,w)<8 or w*h>limit*2:
                continue
            if not strict:
                i,j=point[1]-y,point[0]-x
                if not (0<=i<h and 0<=j<w and m[i,j]):
                    continue
            yield x,y,m,upper,avg


def evaluate(gray, item, guided=False):
    x,y,m,upper,avg=item
    h,w=m.shape
    count=int(m.sum())
    if not guided and count/(w*h)<.06:
        return
    info=axes(m)
    if info is None:
        return
    length,width,u,n=info
    fill=count/(length*width)
    if width < (3 if guided else 4.2) or not (.23 if guided else .42)<fill<1.22:
        return
    if not guided and (length<12 or length>27*width):
        return
    x0,y0=max(0,x-10),max(0,y-10)
    sl=np.s_[y0:y+h+10,x0:x+w+10]
    g=gray[sl]
    a=avg[sl]
    core=np.zeros(g.shape,bool)
    core[y-y0:y-y0+h,x-x0:x-x0+w]=m
    near=dilate(core,1)
    ring=dilate(core,5)&~dilate(core,2)
    deep=core&~dilate(~core)
    if deep.sum()<18:
        deep=core
    interior=a[deep]
    shell=a[ring]
    if len(shell)<12:
        return
    lo,level,peak=np.percentile(interior,[14,50,85])
    back=np.percentile(shell,63)
    contrast=back-level
    edge=dilate(core,2)&~near
    if not edge.any() or contrast < max(14,back*.16):
        return
    threshold=level+contrast*.5
    bright=(shell>threshold).mean()
    jump=(a[edge]>threshold).mean()
    spread=np.median(abs(interior.astype(float)-level))
    ratio=level/max(1.,back)
    grade=(.43*jump+.24*bright+.15*min(fill,.93)+.27*min(contrast/140,1.)
           -.14*min(1.,spread/max(9.,contrast*.24))
           -.12*abs(upper-threshold)/max(contrast,20)+.024*np.log(count))
    # 重测像素归属。整块灰底内的穿线不被抹去，白色间隙仍作为边界。
    mid=(level+back)*.5
    sharp=np.clip((back-level)/85,0,1)
    field=(.6+.26*sharp)*g+(.4-.26*sharp)*a
    keep=(near&(field<mid))
    keep |= core&(a<mid)&(g<mid+.16*contrast)
    keep &= (core | (mean(core.astype('uint8')*255)>=49))
    # 估算法向厚度，剔除细小的外接线尾。局部开操作不会跨过亮色间隙。
    radius=int(np.clip(np.floor(width*.19),1,4))
    inner=keep&~dilate(~keep,radius)
    if inner.any():
        compact=keep&dilate(inner,radius)
        if compact.sum()>=.66*keep.sum():
            keep=compact
    if keep.sum()<30:
        return
    rect=fit(g,keep)
    if rect is not None:
        # 先拟合矩形，再裁掉越过平行边的尾巴。白色缺口、遮挡物不会被填进来。
        keep &= rect.distance(g.shape)>-.4
        if keep.sum()<30:
            return
        grade+=.31*rect.fill+.11*sum(rect.support)
    if guided:
        if jump<.24 or bright<.32 or ratio < .026:
            return
    else:
        if not .07 < ratio < .77 or level<12 or contrast<45:
            return
        # 没有任何可辨识的灰阶时，保留实心印刷图形，允许手动选择。
        if np.ptp(g[deep])<5 or (g[deep]<8).mean()>.25:
            return
        if rect is None:
            return
        # 紧贴直线的墨迹往往只有一条细脊。窄框至少要覆盖大部面积或两端都很准。
        narrow=rect.bounds[3]-rect.bounds[2]<10
        if narrow and rect.fill<.77 and min(rect.support[:2])<.62:
            return
        if rect.fill<.67 and (narrow or spread>11 or ratio>.53):
            return
        if ratio>.56 and (rect.fill<.88 or min(rect.support)<.5):
            return
        if bright<.36 or jump<.33:
            return
    ry,rx=np.where(keep)
    box=(int(x0+rx.min()),int(y0+ry.min()),int(np.ptp(rx)+1),int(np.ptp(ry)+1))
    return grade,sl,keep,box,length,width,rect


def transmission(g,m):
    """内外成对比较，过滤穿过明暗分界、反光和黑线的剖面。"""
    z=g.astype(float)
    small=mean(g).astype(float)
    deep=m&~dilate(~m,1)
    if deep.sum()<10:
        deep=m
    ring=dilate(m,5)&~dilate(m,2)
    if ring.sum()<8:
        ring=~m
    inner=small[deep]
    outer=small[ring]
    if not len(inner) or not len(outer):
        return .30
    hi=float(np.percentile(outer,63))
    mid=float(np.median(inner))
    variation=np.percentile(inner,83)-np.percentile(inner,17)
    # 暗线占比很高时，均值会导致过曝。改用尚存浅底处的灰阶。
    ink_heavy=(variation>.55*mid or (z[deep]<mid*.62).mean()>.20) and mid<.55*hi
    if ink_heavy:
        rough=np.percentile(z[deep],87)/max(1,np.percentile(z[ring],56))
    else:
        rough=mid/max(hi,1)
    ratios=[]
    for axis in (0,1):
        for sign in (1,-1):
            a,b,c,d=[np.roll(small,k*sign,axis=axis) for k in (-3,-2,3,4)]
            pair=m&~np.roll(m,sign,axis=axis)&np.roll(m,-2*sign,axis=axis)&~np.roll(m,3*sign,axis=axis)
            pair[:4]=pair[-4:]=False
            pair[:,:4]=pair[:,-4:]=False
            ok=pair&(c>max(20,hi*.52))&(abs(c-d)<19)&(abs(a-b)<12)
            k=(a[ok]+b[ok])/np.maximum(1.,c[ok]+d[ok])
            ratios.extend(k[(k>.05)&(k<.91)])
    values=np.array(ratios)
    if len(values)>=8:
        med=np.median(values)
        if not ink_heavy and abs(med-rough)<.13 and np.median(abs(values-med))<.07:
            rough=med*.88+.12*rough
    if ink_heavy:
        # 当内部过半为笔画时，不用笔画的平均灰度代表纸色。浅底像素给出透光率下界。
        rough=max(rough, np.percentile(z[deep],90)/max(1,np.percentile(z[ring],49)))
    return float(np.clip(rough,.08,.92))


def patch_for(gray,item,key,kind):
    from clean_flat import Patch, blur
    grade,sl,m,box,length,width,rect=item
    g=gray[sl]
    t=transmission(g,m)
    raw=g.astype(float)
    base=raw/t
    # 只在信号量化严重且附近亮度相近时抑制噪点，不依据邻域复制墨线。
    weight=blur(m)
    avg=blur(m*raw)/np.maximum(weight,1.e-6)
    diff=abs(raw-avg)
    strength=np.clip((.37-t)*2.8,0,.70)
    interior=base+(avg/t-base)*strength/(1+(diff/17)**4)
    ring=dilate(m,4)&~dilate(m,1)
    if ring.any():
        cap=float(np.percentile(raw[ring],84))
        edge=m&dilate(~m,1)
        interior[edge]=np.minimum(interior[edge],min(255,cap+7))
    # 对短方块和极细直条，利用本身轮廓拟合方向，估计边缘只被部分覆盖的像素。
    if rect and rect.bounds[3]-rect.bounds[2]<=21 and rect.fill>.82:
        distance=rect.distance(m.shape)
        mix=np.clip(distance+.5,.15,1)
        value=raw/(1.-(1-t)*mix)
        edge_weight=np.clip(1.25-distance,0,1)
        interior+=edge_weight*(np.minimum(value,255)-interior)
        if ring.any():
            inner=m&~dilate(~m,1)
            # 平坦浅底的斜边靠原图亮度约束，不给墨线或白色前景强加同一灰阶。
            support=raw[inner]
            if len(support)>8:
                target=np.median(raw[ring])
                concentration=np.mean(abs(support-t*target)<6)
                if concentration>.46 and np.percentile(raw[ring],75)-np.percentile(raw[ring],25)<18:
                    gap=np.abs(interior-target)
                    strength=np.clip((37-gap)/24,0,.82)
                    interior+=strength*(target-interior)
                    border=dilate(m,1)&~m&(distance>-.8)&(raw>target*.76)&(raw<target-8)
                    interior[border]=target
                    # 纯灰底上连续两三列的亮边和暗边多来自压缩振铃。
                    # 墨线两侧有持续的深色响应，不把它们当作平坦背景抹去。
                    flat=blur((raw<t*target*.69)&m,2)<.075
                    flat &= (distance<2.35)&(distance>-.48)&(raw>t*target*.76)
                    corners=(distance>=.22)&(distance<.95)&(raw>t*target*1.3)
                    border |= corners & dilate(m,1) & (raw<target)
                    m=m|border
                    fix=m&((flat&(raw<target))|corners)
                    interior[fix]=np.minimum(target+2,np.maximum(interior[fix],target-1))
        # 窄条与墨线重合时，直接除以透光率会放大压缩噪声。只用框内相邻的信号。
        if ring.any() and (raw[m]<t*np.median(raw[ring])*.62).mean()>.23:
            ceiling=np.percentile(raw[ring],66)
            signal=np.minimum(interior,ceiling+4)
            total=signal.copy()
            weights=np.ones(g.shape)
            for dy,dx in ((-1,0),(1,0),(0,1),(0,-1),(-1,1),(1,-1),(1,1),(-1,-1)):
                other=np.roll(signal,(dy,dx),axis=(0,1))
                ok=np.roll(m,(dy,dx),axis=(0,1))
                if dy:ok[0 if dy>0 else -1]=False
                if dx:ok[:,0 if dx>0 else -1]=False
                w=ok*(.42 if dy*dx else .75)/(1+((other-signal)/69.)**2)
                total+=other*w
                weights+=w
            interior=total/weights
    delta=np.clip(np.rint(interior)-raw,0,255-raw).astype(np.int16)
    return Patch(key,sl,m,np.ones_like(g,np.float32),delta,(*box,t,t),kind,tuple(rect.u) if rect else None,
                 rect.distance(m.shape) if rect else None)


def guided_patch(image,point):
    x,y=point
    if not (0<=x<image.width and 0<=y<image.height):
        return
    x0,y0=max(0,x-225),max(0,y-225)
    local=image.crop((x0,y0,min(image.width,x+226),min(image.height,y+226)))
    gray=np.asarray(local.convert('L'))
    # 点击时允许两段互不连通的暗部属于同一矩形。四边先确定几何，灰度只负责遮挡。
    point=(x-x0,y-y0)
    tight=[]
    for item in layers(gray,point,True):
        hit=evaluate(gray,item,False)
        if hit:
            py,px=point[1]-hit[1][0].start,point[0]-hit[1][1].start
            if hit[2][max(0,py-1):py+2,max(0,px-1):px+2].any():
                tight.append(hit)
    options=[]
    for item in layers(gray,point):
        scored=evaluate(gray,item,True)
        if scored:
            options.append(scored)
    options=tight or options
    best=max(options,key=lambda a:a[0]) if options else None
    fitted=around(gray,point) if not tight and gray[point[1],point[0]]<215 else None
    if fitted:
        from clean_flat import Patch
        rect,t=fitted
        distance=rect.distance(gray.shape,point)
        cover=np.clip(distance+.5,0.,1.)
        scale=1.-(1.-t)*cover
        # 比半透明层理论上限还亮的部分应视为前景，不能按矩形一并提亮。
        m=(distance>=0)&(gray<=255.*scale+13)
        # 网点有时也能投出小框。已存在更大且连贯的灰块时，不让这些小框截断选区。
        # 灰块一直连到搜索区边缘时，可能连进了贯穿画面的阴影，优先采纳有完整边界的框。
        large_enough=True
        if best is not None:
            bx,by,bw,bh=best[3]
            clipped=(bx==0 or by==0 or bx+bw==gray.shape[1] or by+bh==gray.shape[0])
            large_enough=clipped or min(rect.support)>.6 or m.sum()>.84*best[2].sum()
        if large_enough and m[point[1],point[0]] and m.sum()>.53*np.sum(distance>=0):
            yy,xx=np.where(m)
            sy,sx=int(yy.min()),int(xx.min())
            h,w=int(np.ptp(yy)+1),int(np.ptp(xx)+1)
            box=(x0+sx,y0+sy,w,h)
            # 保留亮带所在的外侧像素。m 仍是最初的可见区域。
            left,top=max(0,sx-14),max(0,sy-14)
            right,bottom=min(gray.shape[1],sx+w+14),min(gray.shape[0],sy+h+14)
            sl=np.s_[top:bottom,left:right]
            roi=np.s_[y0+top:y0+bottom,x0+left:x0+right]
            delta=np.clip(np.rint(gray[sl]/scale[sl]),0,255)-gray[sl]
            return Patch(('click',x,y),roi,m[sl].copy(),distance[sl].astype(np.float32),
                         delta.astype(np.int16),(*box,t,t),'click',tuple(rect.u))
    if not best:
        return
    patch=patch_for(gray,best,('click',x,y),'click')
    i,j=patch.roi
    patch.roi=np.s_[i.start+y0:i.start+y0+patch.mask.shape[0],j.start+x0:j.start+x0+patch.mask.shape[1]]
    u,v,*rest=patch.stats
    patch.stats=(u+x0,v+y0,*rest)
    if patch.hit(x,y,1):
        return patch
