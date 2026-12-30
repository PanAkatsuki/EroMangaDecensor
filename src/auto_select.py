"""多尺度自动选框。只生成可编辑的 Region，不修改或保存图像。"""
from ui_locale import tr
import numpy as np
from PIL import Image, ImageFilter
from clean_flat import components
from pointbox import candidate
from refit import allow_rim
from split_tone import sample


def seeds(gray):
    # 以邻域中深灰像素的占比抑制零碎网点、白纸和纯黑墨线。
    band=Image.fromarray(((gray>=15)&(gray<105)).astype('uint8')*255)
    core=np.asarray(band.filter(ImageFilter.BoxBlur(1)))>146
    zones=components(core,82,core.size*.66,(0,0),max(gray.shape))
    for left,top,mask in zones:
        h,w=mask.shape
        if min(h,w)<6 or max(h,w)<14 or mask.mean()<.09:continue
        # 抗锯齿边线往往很长却只有一两个像素厚。先检查是否存在真正的二维深灰内区。
        local=Image.fromarray(np.pad(mask.astype('uint8')*255,2))
        thick=np.asarray(local.filter(ImageFilter.BoxBlur(2)))[2:-2,2:-2]>=205
        if thick.sum()<max(6.,mask.sum()*.055):continue
        y,x=np.nonzero(mask)
        pix=gray[y+top,x+left]
        mid=((x-x.mean())/w)**2+((y-y.mean())/h)**2
        # 落点必须位于连通区域内部，取重心附近最接近局部主灰度的像素。
        cost=mid+np.minimum(abs(pix.astype(float)-np.median(pix))*.001,.2)
        j=cost.argmin()
        yield float(mask.sum()),(int(x[j]+left),int(y[j]+top))


def verify(gray,r):
    u,v=r.axes()
    c=r.center()
    coords=np.linspace(-.47,.47,19)
    x,y=c[:,None,None]+u[:,None,None]*(coords*r.w)+v[:,None,None]*(coords[:,None]*r.h)
    valid=(x>=0)&(y>=0)&(x<gray.shape[1])&(y<gray.shape[0])
    if valid.sum()<45:return False
    px=gray[y[valid].astype(int),x[valid].astype(int)]
    if ((px>14)&(px<110)).mean()<.53 or (px<122).mean()<.67:return False
    # 纯色印刷矩形与叠层难以区分，缺乏内部灰阶变化时留给用户判断。
    if np.percentile(px,95)-np.percentile(px,5)<2:return False
    hits=[]
    for normal,axis,width,span in ((u,v,r.w,r.h),(-u,v,r.w,r.h),(v,u,r.h,r.w),(-v,u,r.h,r.w)):
        t=np.linspace(-span*.44,span*.44,int(min(180,max(8,span))))
        x,y=c[:,None]+normal[:,None]*width*.5+axis[:,None]*t-.5
        valid=(x>=2.5)&(x<gray.shape[1]-2.5)&(y>=2.5)&(y<gray.shape[0]-2.5)
        inside,edge_in,edge_out,outside=[sample(gray,x+normal[0]*d,y+normal[1]*d) for d in (-2,-1,1,2)]
        good=valid&(outside>134)&(inside>=12)&(inside<126)&(outside-inside>65)&(edge_out-edge_in>47)
        hits.append(float(good.mean()))
    # 浅边被前景挡住时，利用留存的深灰平台作为证据。灰阶散乱的细线则要求多条边同时通过验证。
    strength=np.convolve(np.bincount(px,minlength=256),np.ones(11),mode='same')[20:102].max()/len(px)
    hits.sort()
    if strength<.28:return hits[1]>=.46 and hits[3]>=.68
    if strength>.34 and hits[-1]>.78 and sum(hits[:-1])>.14:return True
    rim=r.extent()
    clipped=np.any(c-rim<1) or np.any(c+rim>=np.array(gray.shape[::-1])-1)
    return hits[-1]>=.48 and (hits[-2]>=.2 or (clipped and hits[-1]>=.75))


def duplicate(r,other):
    # 比较基础矩形，尊重用户已手动内缩或切成凹多边形的范围。
    def fraction(a,b):
        u,v=a.axes()
        t=np.linspace(-.45,.45,9)
        q=(a.center()-b.center())[:,None,None]+(t*a.w)*u[:,None,None]+(t[:,None]*a.h)*v[:,None,None]
        dx,dy=np.asarray(b.axes())@q.reshape(2,-1)
        return np.mean((abs(dx)<=b.w/2+1)&(abs(dy)<=b.h/2+1))
    return max(fraction(r,other),fraction(other,r))>.55


def _parallel_evidence(im,gray,region):
    """Return candidate features only. The enhanced classifier decides what to keep."""
    import adaptive, screening
    import detector
    from ink_bands import opaque
    extra,trace=[],{}
    rows,_=detector.detect(im,flat=extra,trace=trace)
    keep,held=screening.partition(im,tuple(map(region.detected,rows)))
    active,pending=screening.combine(im,keep,held,tuple(map(region.detected,extra)))
    proposals,_=adaptive.extend(im,active,pending,trace,region.detected)
    return [np.array([r.x,r.y,r.w,r.h,r.angle,r.score or .7,4.])
            for r in proposals if not opaque(gray,r)]


def scan(im,existing,region,book_level=None,*,use_context=True):
    from ink_bands import obtain,decide,opaque,likely_stroke
    from barscan import proposals
    from bar_rank import ranked
    gray=np.asarray(im.convert('L'))
    found=[]
    waiting=[]
    def add(r):
        if likely_stroke(r) or opaque(gray,r):return
        if any(duplicate(r,prior) for prior in (*existing,*found)):return
        found.append(allow_rim(r))

    # 小幅裁切图的色块经常伸出画布，先走旧版的点选贴合分支。
    rgb=np.asarray(im.convert('RGB').resize((80,80))).astype('i')
    colorful=(np.ptp(rgb,axis=2)>20).mean()>.12
    if not colorful and gray.size<=600000 and min(im.size)>=12:
        pts=sorted(seeds(gray),reverse=True)
        if len(pts)<=16:
            for area,pt in pts:
                if any(r.inside(pt) for r in (*existing,*found)):continue
                r=candidate(im,gray,pt,region)
                if r and r.inside(np.array(pt)+.5) and verify(gray,r):add(r)
    if min(im.size)>=8:
        from screen_bars import upper, caps
        from bar_rank import link_parts
        choices=np.concatenate((proposals(gray),upper(gray),caps(gray)))
        threshold=.86 if colorful else .48
        ranked_rows=ranked(choices,.20)
        main=link_parts([z for z in ranked_rows if z[5]>=threshold],gray)
        seeded=tuple(found)
        for z in main:
            x,y,w,h,a,q=map(float,z[:6])
            if not (0<=x<=im.width and 0<=y<=im.height and max(w,h)<=np.hypot(*im.size)+1):continue
            score=min(.995,.46+.47*q)
            add(region(x,y,w,h,(a+90)%180-90,score=round(score,5),origin='auto'))
        # 在主检测完成后补充低亮度区域，不替换原有的人工框。
        for z in decide(obtain(gray),colorful):
            x,y,w,h,a,q=map(float,z[:6])
            if not (0<=x<=im.width and 0<=y<=im.height and max(w,h)<=np.hypot(*im.size)+1):continue
            add(region(x,y,w,h,(a+90)%180-90,score=round(min(.79,.36+.43*q),5),origin='tone_band'))
        alternates=[] if use_context and not colorful and gray.size>600000 else None
        if len(found)>len(seeded):
            from bar_review import classify, screen_evidence, context
            primary=np.array([(r.x,r.y,r.w,r.h,r.angle,r.score,int(r.origin=='tone_band'))
                              for r in found[len(seeded):]],dtype='f')
            weak=np.array([z for z in ranked_rows if z[5]<threshold],dtype='f')
            more=[]
            if not colorful and context(gray,primary) and screen_evidence(gray,primary):
                # Parallel edges can bridge gaps in a halftone. Never add them directly.
                more=_parallel_evidence(im,gray,region)
            approved,review=classify(gray,primary,weak,more,colorful,book_level,alternates)
            found=list(seeded)
            def build(z):
                x,y,w,h,a,q,kind=map(float,z[:7])
                if not (0<=x<=im.width and 0<=y<=im.height and 1<=min(w,h) and max(w,h)<=np.hypot(*im.size)+1):
                    return None
                return region(x,y,w,h,(a+90)%180-90,score=round(q,5),origin='tone_band' if kind==1 else 'auto')
            for z in approved:
                r=build(z)
                if r is not None:add(r)
            for z in review:
                r=build(z)
                if r is None or likely_stroke(r) or opaque(gray,r):continue
                if any(duplicate(r,s) for s in (*existing,*found,*(v for v,_ in waiting))):continue
                reason=tr('彩色页请手动确认') if colorful else tr('形状或透底亮度不确定，请核对后采用')
                waiting.append((allow_rim(r),reason))
        elif alternates is not None and (book_level or ranked_rows):
            alternates.append([])
        # Keep the point picker, clipped thumbnail detector and colour
        # confirmation paths independent from the full-page review.
        if alternates:
            from bar_context import sort_candidates
            found,waiting=sort_candidates(gray,found,waiting,ranked_rows,alternates[0],
                                           book_level,existing,region)
    found.sort(key=lambda r:(round(r.y),round(r.x)))
    return tuple(found),tuple(waiting)

