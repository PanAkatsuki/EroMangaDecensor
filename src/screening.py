"""自动候选的二次判别。只使用同页几何、亮度与颜色，不依赖文件名、目录或书名。"""
from ui_locale import tr
import math
import numpy as np
from PIL import ImageFilter
from detector import sample, profiles, sides, corners

TEXT = tr('疑似白边或浅底')
GRID = tr('重复窄条')
FLAT = tr('内部纹理较弱')
SHAPE = tr('细线或短笔画')
WEAK = tr('缺少独立佐证')


def measure(plane, box):
    """测量框内灰度及两圈外沿。限制大框采样数，避免额外分配整幅坐标网格。"""
    center, along, normal, length, width = box[:5]
    p = center - .5*(length*along + width*normal)
    step = max(.6, math.sqrt(length*width/240000))
    x = np.arange(2.2, length-2., step)[None, :]
    y = np.arange(2.2, width-2., step)[:, None]
    values = profiles(plane, p, along, normal, x, y).ravel()
    if not values.size:
        values = np.array([sample(plane, *center)])
    rims = []
    for start, tangent, inward, size in sides(p, along, normal, length, width):
        span = np.arange(1.6, size-1.25, .5)
        rims.append(profiles(plane, start, tangent, inward, span[:, None], np.array([-1.6, -6.])))
    near, far = np.concatenate(rims).T
    low, med, high = np.percentile(values, [10, 50, 90])
    return dict(rim=float(np.mean(near > 236)), outer=float(np.mean(far > 236)),
                ridge=float(np.mean((near > 236) & (near-far > 23))), med=float(med),
                span=float(high-low), mad=float(np.median(abs(values-med))))


def repeated(boxes, short):
    """相邻近等宽、同色且沿法线排成一列的至少四个窄条。"""
    result = set()
    for i, b in enumerate(boxes):
        w = b['width_px']
        if w > .018*short:
            continue
        theta = math.radians(b['angle_deg_clockwise'])
        dx, dy = math.cos(theta), math.sin(theta)
        row = [i]
        x, y = b['center_xy']
        for j, other in enumerate(boxes):
            if i == j or abs(b['med']-other['med']) > 9:
                continue
            if not .7*w <= other['width_px'] <= 1.4*w:
                continue
            if abs((b['angle_deg_clockwise']-other['angle_deg_clockwise']+90)%180-90) > 16:
                continue
            a, c = other['center_xy']
            across = abs((x-a)*dy - (y-c)*dx)
            offset = abs((x-a)*dx + (y-c)*dy)
            if .85*w < across < .31*short and offset < min(2.8*w,1.5*across):
                row.append(j)
        if len(row) >= 4:
            result.update(row)
    return result


def boundary(im,b):
    c,u,v,l,w,score,alpha,_=b
    p=c-.5*(u*l+v*w)
    # 黑色叠层应等比例衰减三个通道。检查四边内外对应点的色差与纹理。
    points=corners(b)
    xy=np.maximum(0,np.floor(points.min(0)).astype(int)-10)
    far=np.minimum(im.size,np.ceil(points.max(0)).astype(int)+10)
    patch=np.asarray(im.crop((*xy,*far)).filter(ImageFilter.GaussianBlur(.8)), np.float32)
    edges=[]
    for start,along,n,side in sides(p,u,v,l,w):
        pos=np.arange(2.,side-1.5,.9)
        if pos.size:
            edges.append(np.stack([profiles(ch,start-xy,along,n,pos[:,None],np.array([-3.,-1.9,1.9,3.])) for ch in patch.transpose(2,0,1)],-1))
    if not edges:return {}
    v=np.concatenate(edges)
    o=v[:,:2].mean(axis=1)
    i=v[:,2:].mean(axis=1)
    out=o.mean(axis=1)
    inside=i.mean(axis=1)
    err=i-(1-alpha)*o
    chroma=np.ptp(err,axis=1)
    valid=(out>90)&(abs(inside-out*(1-alpha))<25)
    fit=float(valid.mean())
    if valid.sum()<5:valid=np.ones(len(out),bool)
    norm=np.abs(err).mean(axis=1)
    a=out[valid];b=inside[valid]
    corr=(np.mean(a*b)-a.mean()*b.mean())/max(.1,a.std()*b.std())
    return dict(ch50=float(np.median(chroma[valid])), e75=float(np.percentile(norm,75)),
                fit=fit, sd1=float(a.std()), corr=float(corr))


def aligned(boxes, short):
    """三段以上水平或竖直笔画，中心在同一列或行。"""
    found = set()
    for i, b in enumerate(boxes):
        angle = b['angle_deg_clockwise']
        if abs((angle+45)%90-45) > 1:
            continue
        x, y = b['center_xy']
        length = b['length_px']
        vertical = abs(math.sin(math.radians(angle))) > .7
        group = {i}
        for j, other in enumerate(boxes):
            if i == j or abs((angle-other['angle_deg_clockwise']+90)%180-90) > 1:
                continue
            if not .6*length < other['length_px'] < 1.65*length:
                continue
            a, c = other['center_xy']
            along, cross = (abs(a-x), abs(c-y)) if not vertical else (abs(c-y), abs(a-x))
            if along < .28*length and .6*b['width_px'] < cross < .19*short:
                group.add(j)
        if len(group) >= 3:
            found.update(group)
    return found


def junction(i, boxes, short):
    """低纹理的窄条在端点处接细长竖线，且同一直线上还有同色短段。"""
    b = boxes[i]
    w, length = b['width_px'], b['length_px']
    if w > .018*short or b['span'] > 18 or b['mad'] > 3.5:
        return False
    theta = math.radians(b['angle_deg_clockwise'])
    x, y = b['center_xy']
    along = math.cos(theta), math.sin(theta)
    # 线段和竖线必须指向同一侧的接点，不能用不同方向的邻居拼成一个角。
    continuation, corner = set(), set()
    for j, other in enumerate(boxes):
        if j == i or abs(other['med']-b['med']) > 9:
            continue
        width, span = other['width_px'], other['length_px']
        angle = other['angle_deg_clockwise']
        diff = abs((angle-b['angle_deg_clockwise']+90)%180-90)
        a, c = other['center_xy']
        offset = (a-x)*along[0]+(c-y)*along[1]
        cross = (c-y)*along[0]-(a-x)*along[1]
        if diff < 5 and .7*w < width < 1.4*w and abs(cross) < .5*w:
            gap = abs(offset) - (length+span)*.5
            if 0 < gap < 4*w and other['span'] < 12:
                continuation.add(1 if offset > 0 else -1)
        if diff > 80 and width <= w and span > 8*width:
            phi = math.radians(angle)
            for end in (-1,1):
                px = a+end*.5*span*math.cos(phi)
                py = c+end*.5*span*math.sin(phi)
                for side in (-1,1):
                    dx = px-x-side*.5*length*along[0]
                    dy = py-y-side*.5*length*along[1]
                    if math.hypot(dx,dy) < 1.25*w:
                        corner.add(side)
        if continuation & corner:
            return True
    return False


def classify(boxes, size):
    """返回与原框同序的原因。空字符串代表可自动处理。"""
    short = min(size)
    rows = repeated(boxes, short) | aligned(boxes, short)
    # 多处出现不符合黑色叠层的颜色变化，印刷文字与版式笔画更容易误触发。
    colored = sum(b.get('ch50',0)>18 for b in boxes)
    layout = colored >= 3 and colored >= .25*len(boxes)
    reasons = []
    for i,b in enumerate(boxes):
        w, length = b['width_px'], b['length_px']
        ratio = length/w
        white = b['med']/max(.05, 1-b['opacity_estimate'])
        # 低对比度区域本身证据不足。仅在四边均符合透明叠加、底纹有变化时放行。
        coherent = (b['score'] >= .96 and b.get('fit',0) > .95 and b['e75'] < 7.5
                    and b['sd1'] > 2 and b['corr'] > .15 and b['ridge'] < .08
                    and w >= .01*short and ratio >= 2)
        # 成排不等于纯装饰。若边界两侧的纹理同向、同节奏变化，优先保留有透明叠加证据的框。
        continuous = (b['score'] >= .93 and b.get('fit',0) > .92 and b['e75'] < 11
                      and b['sd1'] > 10 and b['corr'] > .65 and b['span'] >= 14)
        if i in rows and not continuous:
            reason = GRID
        elif b.get('ch50',0) > 18:
            reason = tr('边缘颜色不一致')
        elif layout and abs((b['angle_deg_clockwise']+45)%90-45) < 1 and not coherent:
            reason = tr('彩色版面横竖笔画')
        elif ratio > 9 or w < .0065*short:
            reason = SHAPE
        elif not coherent and (b['rim'] > .5 or b['ridge'] > .15 or white > 238):
            reason = TEXT
        elif not coherent and (b['span'] < 10 or b['mad'] < 2):
            reason = FLAT
        elif not continuous and junction(i, boxes, short):
            reason = tr('细线端点相接')
        else:
            reason = ''
        reasons.append(reason)

    # 弱框不能连锁抬高彼此的评分。小框和孤立框需要更强的独立证据。
    def confident(b):
        w, length = b['width_px'], b['length_px']
        if length < .03*short or length < 1.85*w or w < .010*short:
            return False
        return b['score'] >= .86 or (b['score'] >= .81 and b['span'] > 25 and b.get('ch50',0) < 6)
    anchors = {j for j,b in enumerate(boxes) if not reasons[j] and confident(b)}
    for i,b in enumerate(boxes):
        if reasons[i] or i in anchors:
            continue
        supported = (b['score'] >= .75 or b['span'] >= 16) and any(
            abs(b['opacity_estimate']-boxes[j]['opacity_estimate']) < .055
            for j in anchors)
        if not supported:
            reasons[i] = WEAK
    return reasons


def partition(im, regions):
    if not regions:
        return (), ()
    plane = np.asarray(im.convert('L').filter(ImageFilter.GaussianBlur(.8)), np.float32)
    stats = [r.json(i, measure(plane, r.box())) for i,r in enumerate(regions, 1)]
    for b,r in zip(stats,regions):
        b.update(boundary(im, r.box()))
    reasons = classify(stats, im.size)
    kept = tuple(r for r,why in zip(regions,reasons) if not why)
    withheld = tuple((r,why) for r,why in zip(regions,reasons) if why)
    return kept, withheld

def continuity(im, r):
    """检验矩形内外的缓慢明暗变化是否一致。每条边独立去均值，避免四条边均值错位造成假相关。"""
    c,u,v,l,w,score,alpha,_=r.box()
    t=1.-alpha
    p=c-.5*(u*l+v*w)
    points=corners(r.box())
    xy=np.maximum(0,np.floor(points.min(0)).astype(int)-10)
    far=np.minimum(im.size,np.ceil(points.max(0)).astype(int)+10)
    if min(far-xy)<4:
        return {}
    rgb=np.asarray(im.crop((*xy,*far)).convert('RGB'),np.float32)
    samples=[]
    x_values=[]
    y_values=[]
    side_errors=[]
    for start,axis,normal,size in sides(p,u,v,l,w):
        # 按边长分段汇总，跳过最靠近角点及抗锯齿的像素。
        n=min(64,max(2,int((size-4)/5)))
        pos=np.linspace(2.5,size-2.5,n*5)
        band=np.array([-4.,-3.,-2.,2.,3.,4.])
        stripes=np.stack([profiles(ch,start-xy,axis,normal,pos[:,None],band)
                          for ch in rgb.transpose(2,0,1)],axis=-1)
        # 用一个外带和一个内带配对。整段平均，削弱压缩噪声。
        z=stripes.reshape(n,5,2,3,3).mean(axis=(1,3))
        samples.append(z)
        a,b=z.mean(axis=2).T
        x_values.append(a-a.mean())
        y_values.append(b-b.mean())
        side_errors.append(float(np.mean(abs(t*a-b))))
    z=np.concatenate(samples)
    raw=z[:,1]-t*z[:,0]
    x,y=np.concatenate(x_values),np.concatenate(y_values)
    cov=np.mean(x*y)
    sx,sy=np.std(x),np.std(y)
    return dict(signal=float(sx),inside=float(sy),correlation=float(cov/max(.01,sx*sy)),
                slope=float(cov/max(.01,t*sx*sx)),error=float(np.percentile(np.max(abs(raw),axis=1),90)),
                chroma=float(np.percentile(np.ptp(raw,axis=1),90)),worst=max(side_errors),
                light=float(np.median(z[:,0].mean(axis=1))))




def same_patch(a,b):
    """两个方向均重合的大框和不完整分段，只保留一次。"""
    if abs((a.angle-b.angle+90)%180-90)>9:
        return False
    along,across=abs(a.local(b.center()))
    return along < .5*max(a.w,b.w) and across < .45*max(a.h,b.h)


def end_fragment(piece, full):
    """旧搜索偶尔把一个完整矩形的两端错当作两个垂直短框。只隐藏被完整覆盖的端片。"""
    if (abs((piece.angle-full.angle+90)%180-90)<83 or
            not .88*full.h <= piece.w <= 1.12*full.h or
            piece.h > .4*full.w):
        return False
    along,across=abs(full.local(piece.center()))
    if abs(2*along+piece.h-full.w)>3 or across>1.5:
        return False
    return all(full.inside(point,1.5) for point in corners(piece.box()))


def supported(s):
    """有足够的跨边纹理，且变化幅度与透射比例相符。"""
    return (s['signal']>=.95 and s['inside']>=.32 and s['correlation']>=.50
            and .45<=s['slope']<=1.55)


def eligible(s):
    # 四边应全部吻合。只要有一边不完整就可能是文字、局部笔画或两个断开的边。
    return (bool(s) and s['error']<6 and s['worst']<5 and s['chroma']<5
            and s['light']>=145)


def combine(im, primary, held, additions):
    """只对从原图新检测的候选补检。手工框、导入标注和局部工具不走这个入口。"""
    from dataclasses import replace
    if not primary and not held and not additions:
        return primary, held
    short=min(im.size)
    accepted=[]
    pending=[]
    # 仅对核心近乎纯色的高分框增加反证检查。外沿的抗锯齿会造成虚假的相关。
    plane=None
    for r in primary:
        if r.score is not None and r.score>=.96:
            if plane is None:
                plane=np.asarray(im.convert('L').filter(ImageFilter.GaussianBlur(.8)),np.float32)
            stats=measure(plane,r.box())
            if stats['mad']<.2 and stats['span']<3:
                ev=continuity(im,r)
                if not ev or ev['signal']<.65 or ev['slope']<.23 or ev['inside']<.2:
                    pending.append((r,tr('近似实心填充，缺少跨边纹理')))
                    continue
        accepted.append(r)
    # 新支路与旧版待定框独立核验。补检结果不能替另一个弱框作证。
    probes=[r for r,why in held if why in (FLAT,TEXT,WEAK) and r.score>=.94]
    probes.extend(additions)
    new_pending=[]
    for r in sorted(probes,key=lambda x:-x.score):
        if (r.score<.94 or r.h<max(8.,.01*short) or not 1.95<=r.w/r.h<=8
                or not .23<=r.estimate<=.86):
            continue
        if any(same_patch(r,x) for x in accepted):
            continue
        s=continuity(im,r)
        if not eligible(s):
            continue
        if supported(s):
            accepted.append(replace(r,origin='flat'))
        elif (r in additions and r.score>=.96 and s['error']<4 and
              not any(same_patch(r,x) for x,why in held)):
            new_pending.append((replace(r,origin='flat'),tr('平涂缺少可辨纹理')))
    # 保留原版的待定框，避免同一目标作为正式框和待定框同时出现。
    promoted=[r for r in accepted if r.origin=='flat']
    for r,why in (*held,*new_pending):
        if not any(same_patch(r,x) or end_fragment(r,x) for x in promoted):
            pending.append((r,why))
    return tuple(sorted(accepted,key=lambda r:(r.y,r.x))),tuple(pending)


