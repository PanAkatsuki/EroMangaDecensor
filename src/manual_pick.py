"""只处理编辑区的双击补框。与整页自动选框和重新贴合操作分开。"""
from dataclasses import replace
import cv2
import numpy as np
import detector as det
from refit import allow_rim, refine


def original(image,p,region):
    from pointbox import at_click
    clicked=at_click(image,tuple(map(int,p)),region)
    if clicked is not None:return clicked
    if sum(image.getpixel(tuple(map(int,p))))>3*203:return None
    radius=int(np.clip(max(image.size)*.16,150,440))
    x,y=map(int,p)
    x0,y0=max(x-radius,0),max(y-radius,0)
    patch=image.crop((x0,y0,min(image.width,x+radius),min(image.height,y+radius)))
    boxes,_=det.detect(patch,.52)
    items=[]
    gray=np.asarray(image.convert('L'))
    for box in boxes:
        r=region.detected(box)
        r=replace(r,x=r.x+x0,y=r.y+y0,origin='snapped')
        if r.inside(p):
            fitted=allow_rim(refine(gray,r))
            if fitted.inside(p):items.append(fitted)
    return max(items,key=lambda r:r.score) if items else None


def outlines(gray, point):
    """仅从点击附近取种子。逐步改变灰阶上限及腐蚀半径，切开相连的墨线。"""
    h,w=gray.shape
    x,y=map(int,point)
    local=gray[max(0,y-4):y+5,max(0,x-4):x+5]
    value=float(np.percentile(local,80))
    smooth=cv2.GaussianBlur(gray,(3,3),.65)
    rows={}
    for radius in (0,1,2,4):
        if radius:
            kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(radius*2+1,)*2)
            layer=cv2.dilate(smooth,kernel)
        else:
            layer=gray
        levels={42,65,85,106,127,150,170,191,211,230,242}
        levels.update(min(246,round(value+delta)) for delta in (6,17,33))
        # 腐蚀后，点在边缘附近时可用最近的内部像素，最终轮廓仍须包含点击位置。
        d=radius+2
        sy,sx=np.mgrid[max(0,y-d):min(h,y+d+1),max(0,x-d):min(w,x+d+1)]
        dist=(sy-y)**2+(sx-x)**2
        for upper in sorted(levels):
            valid=(layer[sy,sx]<=upper)&(dist<=d*d)
            if not valid.any():continue
            j=np.where(valid,dist,1e6).argmin()
            seed=(int(sx.flat[j]),int(sy.flat[j]))
            binary=cv2.compare(layer,upper,cv2.CMP_LE)
            area,_,_,(a,b,span,depth)=cv2.floodFill(binary,None,seed,128,flags=4)
            if area<6 or area>.50*h*w or (span==w and depth==h):continue
            if area<.04*span*depth:continue
            pixels=cv2.findNonZero((binary[b:b+depth,a:a+span]==128).astype('uint8'))
            (cx,cy),(u,v),angle=cv2.minAreaRect(pixels)
            if v>u:u,v,angle=v,u,angle+90
            density=area/((u+1)*(v+1))
            if density<.35:continue
            cx+=a+.5
            cy+=b+.5
            u+=1+2*radius
            v+=1+2*radius
            if min(u,v)<3 or u<5 or u>32*v:continue
            z=(cx,cy,u,v,(angle+90)%180-90)
            rows.setdefault(tuple(round(t*2) for t in z),z)
    return np.asarray(list(rows.values()),'f').reshape(-1,5)


def fit_local(gray, point, region):
    """按穿过点击点的成对边界选框。无需整书参照，不应用自动扫描的置信度门槛。"""
    from barscan import axes,read
    h,w=gray.shape
    x,y=map(int,point)
    radius=int(np.clip(max(h,w)*.18,140,420))
    left,top=max(0,x-radius),max(0,y-radius)
    crop=gray[top:y+radius+1,left:x+radius+1]
    # 复用几何候选和第一轮排序，仅在点附近搜索。这里不经过整页的去误检、书内亮度或待定分流。
    from barscan import proposals
    from screen_bars import upper,caps
    from bar_rank import ranked
    candidates=np.concatenate((proposals(crop),upper(crop),caps(crop)))
    matches=[]
    for z in ranked(candidates,.12):
        x,y,long,short,angle,quality=map(float,z[:6])
        if long>1.8*radius or short>radius or not(0<=x<crop.shape[1] and 0<=y<crop.shape[0]):continue
        r=region(left+x,top+y,long,short,(angle+90)%180-90,origin='snapped')
        if not r.inside(point):continue
        off=abs(r.local(point))/np.array([long,short])
        if off.max()>.52:continue
        matches.append((quality-.15*off.sum(),r))
    if matches:
        _,r=max(matches,key=lambda pair:pair[0])
        return allow_rim(r)
    rows=outlines(crop,point-(left,top))
    if not len(rows):return
    rows[:,:2]+=(left,top)
    ax,span,depth=axes(rows)
    offset=np.abs((ax[:,:2]*(point-rows[:,:2])[:,None]).sum(2))
    inside=(offset<=.5*rows[:,2:4]+.6).all(1)
    center=rows[:,None,None,:2]
    mid=center+.5*ax[:,:,None]*depth[:,:,None,None]
    step=np.linspace(-.42,.42,23,dtype='f')[None,None,:,None]
    edge=mid+np.roll(ax,-1,axis=1)[:,:,None]*span[:,:,None,None]*step
    # 同时看边内、边外亮度与两侧支持度，避免只因一条黑线就框住一大片。
    signal=read(gray,edge[:,:,:,None]+ax[:,:,None,None]*np.array([-2.,-1.,1.,2.],'f')[None,None,None,:,None])
    dark,near,far,light=signal.transpose(3,0,1,2)
    jump=(far-near)*.55+(light-dark)*.45
    support=np.clip((jump-5)/65,0.,1.).mean(2)
    paired=np.minimum(support[:,:2],support[:,2:])
    score=support.sum(1)+paired.sum(1)*.55+paired[:,1]*.35
    score-=.14*(offset/rows[:,2:4]).sum(1)
    # 只截到局部窗口边界的大片连通区域，常是文字、网纹背景或分格线。
    plausible=(rows[:,2]<radius*1.75)&(rows[:,3]<radius*.65)
    score[~inside|~plausible]=-1
    for j in np.argsort(-score):
        if score[j]<1.35:break
        cx,cy,length,width,angle=map(float,rows[j])
        if not (0<=cx<=w and 0<=cy<=h and length<=np.hypot(w,h)+1):continue
        r=region(cx,cy,length,width,angle,origin='snapped')
        fitted=refine(gray,r)
        if fitted.inside(point):return allow_rim(fitted)
        if r.inside(point):return allow_rim(r)


def starter(size,point,region):
    """无可信边缘时放置可编辑的小框，避免把相连的文字或背景作为整块选中。"""
    width,height=size
    unit=float(np.clip(min(size)/90,6,18))
    w,h=min(width,3*unit),min(height,unit)
    center=np.clip(point,(w/2,h/2),(width-w/2,height-h/2))
    return allow_rim(region(float(center[0]),float(center[1]),w,h,origin='manual'))


def pick(image,point,region):
    point=np.asarray(point,float)
    if min(image.size)<3 or not (np.all(point>=0) and np.all(point<image.size)):
        return None,'outside'
    if image.mode!='RGB':image=image.convert('RGB')
    r=original(image,point,region)
    if r is not None:return r,'original'
    r=fit_local(np.asarray(image.convert('L')),point,region)
    if r is not None:return r,'local'
    return starter(image.size,point,region),'manual'
