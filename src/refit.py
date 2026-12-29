"""在点选得到的矩形附近测量亮度台阶。边界不清楚时保留原拟合。"""
from dataclasses import replace
import math
import numpy as np
from PIL import Image,ImageFilter
from split_tone import sample
from polyshape import MARGIN,MAX_RIM


def evidence(gray,r):
    # 防止点在很细的线稿上时沿墨迹连通到整片画框。
    u,v=r.axes()
    a=np.linspace(-.43,.43,min(64,max(6,round(r.w))))*r.w
    b=np.linspace(-.43,.43,min(48,max(6,round(r.h))))*r.h
    x,y=r.center()[:,None,None]+u[:,None,None]*a+v[:,None,None]*b[:,None]
    y,x=np.floor(y).astype(int),np.floor(x).astype(int)
    ok=(x>=0)&(x<gray.shape[1])&(y>=0)&(y<gray.shape[0])
    g=gray[y[ok],x[ok]]
    if len(g)<8:return False
    if (g<135).mean()>.46 and ((g>12)&(g<118)).mean()>.19:return True
    # 浅灰色块需能在至少两条边找到亮度阶跃，避免在普通阴影中选出大框。
    if ((g>=32)&(g<174)).mean()<.55:return False
    hits=0
    for n,d,s,t in ((u,r.w,v,b),(-u,r.w,v,b),(v,r.h,u,a),(-v,r.h,u,a)):
        x,y=r.center()[:,None]+n[:,None]*(d*.5)+s[:,None]*t-.5
        outer=sample(gray,x+3*n[0],y+3*n[1])
        inner=sample(gray,x-2*n[0],y-2*n[1])
        if np.mean((outer-inner>43)&(inner>=28))>.42:hits+=1
    return hits>=2


def side(gray,center,normal,axis,span):
    # 沿每条边取独立剖面。只信任两边有稳定平台且能定位半高点的那部分。
    if span<6:return
    along=np.linspace(-span*.5+1.45,span*.5-1.45,min(320,max(6,round(span))))
    x,y=center[:,None]+axis[:,None]*along-.5
    ok=(x>=3.75)&(x<gray.shape[1]-4.75)&(y>=3.75)&(y<gray.shape[0]-4.75)
    if ok.sum()<5:return
    x,y,along=x[ok],y[ok],along[ok]
    z=np.arange(-3.75,3.76,.25)[:,None]
    g=sample(gray,x+normal[0]*z,y+normal[1]*z)
    low,high=np.median(g[:6],axis=0),np.median(g[-6:],axis=0)
    norm=(g-low)/np.maximum(1.,high-low)
    good=((low>=18)&(low<174)&(high>128)&(high-low>68)&(np.ptp(g[:6],axis=0)<28)&
          (np.ptp(g[-6:],axis=0)<32)&(np.min(g[5:20],axis=0)>low-23)&
          (np.min(np.diff(norm,axis=0),axis=0)>-.16)&(norm[7]<.38)&(norm[-8]>.62))
    # 亚像素交点。不能把黑色的手绘轮廓或遮挡处当成矩形的短边。
    j=np.arange(len(x))
    i=np.maximum(1,(norm>.5).argmax(0))
    crossing=z[i-1,0]+.25*(.5-norm[i-1,j])/np.maximum(.001,norm[i,j]-norm[i-1,j])
    good &= (abs(crossing)<1.55)
    if good.sum()<max(5,.31*len(x)):return
    a,d=along[good],crossing[good]
    if np.ptp(a)<.42*np.ptp(along):return
    slope=0.
    offset=np.median(d)
    for limit in (.8,.4,.21):
        weight=1./(1.+((d-offset-slope*a)/limit)**2)
        xbar=np.average(a,weights=weight)
        slope=np.sum(weight*(a-xbar)*d)/max(.001,np.sum(weight*(a-xbar)**2))
        offset=np.average(d-slope*a,weights=weight)
    if abs(slope)*span>3 or np.median(abs(d-offset-slope*a))>.27:return
    # 距台阶半高点 94% 的过渡结束位置；有明显亮度振铃时保留略宽的修复带。
    width=z[(norm[:,good]>.94).argmax(0),0]-d
    ring=np.median(np.max(g[17:26,good],axis=0)-high[good])
    outer=float(np.clip(np.percentile(width,75)+.08+np.clip((ring-2.)*.07,0.,.55),.66,MARGIN))
    return float(offset),float(slope),len(a),outer


def refine(gray,r):
    u,v=r.axes()
    ref=r.center()
    pairs=[(-v,u,r.w,r.h),(u,v,r.h,r.w),(v,-u,r.w,r.h),(-u,-v,r.h,r.w)]
    data=[side(gray,ref+n*d*.5,n,t,span) for n,t,span,d in pairs]
    good=[p for p in data if p]
    if not good:return r
    # 只允许支持度高的长边修正角度；方向相反的估计多来自非矩形轮廓。
    slopes=[(p[1],p[2]) for p in good if p[2]>=16]
    rotation=0.
    if slopes:
        a,b=np.array(slopes).T
        if np.ptp(a)<.013:
            rotation=-np.average(a,weights=b*b)
    if abs(rotation)*max(r.w,r.h)>.95:rotation=0.
    offset=[p[0] if p and abs(p[0])<1.25 else 0. for p in data]
    top,right,bottom,left=offset
    # 窄框仅有局部可见时不让单边的一小段笔画决定整个宽度。
    if r.h<12 and any(not p or p[2]<r.w*.55 for p in (data[0],data[2])):
        top=bottom=0.
    xy=ref+.5*((right-left)*u+(bottom-top)*v)
    if np.any(xy<0) or np.any(xy>gray.shape[::-1]):return r
    w,h=r.w+right+left,r.h+top+bottom
    if min(w,h)<3. or max(w,h)>math.hypot(*gray.shape)+1:return r
    margin=round(max(p[3] for p in good),3)
    return replace(r,x=float(xy[0]),y=float(xy[1]),w=w,h=h,angle=r.angle+math.degrees(rotation),margin=margin)


def nearby(gray,point):
    # 遮挡边上点击到笔画时，只在附近重新选一个有稳定暗底的种子。
    x,y=point
    l,t=max(0,x-26),max(0,y-26)
    g=gray[t:y+27,l:x+27]
    scores=np.asarray(Image.fromarray(((g>=23)&(g<=100)).astype('uint8')*255).filter(ImageFilter.BoxBlur(2)))
    b,a=np.where(scores>=173)
    if not len(a):return
    d=np.hypot(a+l-x,b+t-y)
    for i in np.argsort(d+(255.-scores[b,a])*.018):
        if d[i]>22:return
        yield int(a[i]+l),int(b[i]+t)


def allow_rim(r):
    # 仅新点选或用户主动重新贴合的矩形包含外侧去残点区，手工轮廓不扩大。
    radius=min(MAX_RIM,2.75+.068*min(r.w,r.h))
    return replace(r,previous_margin=r.margin,margin=radius)
