"""根据局部灰度、四边对比及邻近平行关系，对候选旋转框排序和去重。"""
from functools import lru_cache
from pathlib import Path
import numpy as np
from barscan import clip01, nms


@lru_cache(maxsize=1)
def forest():
    # 只读本地数值数组。每个结点包含特征号、切分值、叶子概率。
    with np.load(Path(__file__).with_name("ranker.npz"),allow_pickle=False) as f:
        return f["forest"]


def grade(rows):
    if not len(rows):return np.empty(0)
    x,y,w,h,a,s,ratio,leak,low=rows[:,:9].T
    left,top,right,bottom=rows[:,9:13].T
    ends=(left+right)*.5
    sides=(top+bottom)*.5
    weak=np.minimum(top,bottom)
    strong=np.maximum(top,bottom)
    l,t,r,b=rows[:,26:30].T
    p02,p10,p50,p85,p95,p99,peak,flat,clips=rows[:,17:26].T
    stretch=w/h
    texture=clip01((p50-p02-4.)/25.)
    quality=.48*sides+.15*weak+.13*ends+.10*np.maximum(left,right)+.14*(t+b)/2
    quality+=.065*texture-.25*(1.-texture)**2
    quality+=np.clip(np.log2(w/55.)*.068,-.10,.09)
    quality-=clip01((7.8-h)/3.6)*.22+clip01((25.-w)/13.)*.22
    quality-=clip01((1.64-stretch)*1.75)*.145+clip01((stretch-8)/8.)*.13
    quality-=.8*leak+.33*low+.49*clips
    quality-=np.maximum(0.,abs(ratio-.445)-.136)*2.
    quality-=np.maximum(0.,p85-138)*.007+np.maximum(0.,p95-147)*.003
    quality-=clip01((p85-ratio*255-6)/16)*.14
    quality-=clip01((p85-p50-31)/23)*.11
    quality-=clip01((p02-107)/26)*.14
    quality-=clip01((ratio*255-p95-28)/20)*.11
    return quality

def features(rs):
    x,y,w,h,a,s,ratio,leak,low=rs[:,:9].T
    l,t,r,b=rs[:,9:13].T
    p02,p10,p50,p85,p95,p99,peak,flat,clips=rs[:,17:26].T
    v=ratio*255
    F=[np.log(w),np.log(h),w/h,w*h,grade(rs),leak,low,
        np.minimum(l,r),np.maximum(l,r),np.minimum(t,b),np.maximum(t,b),t+b,l+r,
        p02-v,p10-v,p50-v,p85-v,p95-v,p99-v,p99-p85,p95-p50,p50-p10,p50-p02,p50/v,p95/v,p99/v,peak,flat,clips]
    for part in [rs[:,13:17],rs[:,26:30],rs[:,30:34]]:
        l,t,r,b=part.T
        F.extend([np.minimum(l,r),np.maximum(l,r),np.minimum(t,b),np.maximum(t,b),t+b,l+r])
    return np.stack(F,1).astype('f')

def vot(clf,rr):
    X=morefeat(rr)
    row=np.arange(len(rr))[:,None]
    tree=np.arange(len(clf))[None,:]
    idx=np.ones((len(rr),len(clf)),dtype=np.int32)
    for _ in range(8):
        node=clf[tree,idx]
        step=(X[row,node[:,:,0].astype(int)]>=node[:,:,1]).astype(int)
        idx=np.where(node[:,:,2]==-1,idx*2+step,idx)
    return clf[tree,idx,2].mean(1)

def extra_score(R):
    x,y,w,h,a,s,ratio,leak,low=R[:,:9].T
    l,t,r,b=R[:,9:13].T
    p02,p10,p50,p85,p95,p99,peak,flat,clips=R[:,17:26].T
    quality=.23*(t+b)+.19*np.minimum(t,b)+.13*(l+r)+.09*np.maximum(l,r)
    quality+=np.clip(np.log(w*h/700)*.055,-.13,.10)
    quality-=clip01((9-h)/4)*.19+clip01((23-w)/13)*.15
    quality-=.72*leak+.28*low+.18*clips+clip01((p99-170)/60)*.13
    quality-=np.maximum(0.,abs(ratio-.455)-.146)*2.+clip01((p95-152)/23.)*.23
    quality-=clip01((p85-142)/12.)*.18+clip01((p95-ratio*255-15)/20.)*.13
    quality-=clip01((10.-p50+p02)/7)*.14
    return quality


def permissive(a):
    x,y,w,h,a0,s,ratio,leak,low=a[:,:9].T
    l,t,r,b=a[:,9:13].T
    p02,p10,p50,p85,p95,p99,peak,flat,clips=a[:,17:26].T
    q=extra_score(a)
    q+=.17*clip01((p85-105)/26.)*clip01((156.-p95)/9.)*clip01((185-p99)/20.)
    q+=.055*(p95<154)*clip01((p50-50)/36.)-.20*clip01((p99-170.)/40.)
    q-=.18*clip01((40.-p50)/30.)+.12*clip01((p50-p02-96)/36.)
    return q


def morefeat(rr):
    x,y,w,h,a,s,t,leak,low=rr[:,:9].T
    p02,p10,p50,p85,p95,p99,peak,flat,clips=rr[:,17:26].T
    return np.column_stack((features(rr),permissive(rr),p50,p85,p95,p99,p85-p10,p95-p85,p99-p95,p85-p50,t)).astype('f')


def ranked(a,th=.48):
    model=forest()
    if not len(a):return []
    q=permissive(a)
    good=(q>-.045)&(a[:,2]>=10)&(a[:,3]>=4.3)
    if not good.any():return []
    a=a[good].copy()
    q=q[good]
    p=vot(model,a)
    conf=.85*p+.15*clip01(q)
    a[:,5]=conf+.075*clip01(q)+.028*np.clip(np.log2(a[:,2]/57),-1.,2.)
    group=nms(a[np.argsort(-a[:,5])],.19)
    if not group:return []
    cand=np.stack(group)
    x,y,w,h,a,b,t=cand[:,:7].T
    dx=x[:,None]-x
    dy=y[:,None]-y
    theta=np.deg2rad(a)
    along=abs(dx*np.cos(theta)+dy*np.sin(theta))
    dist=abs(dy*np.cos(theta)-dx*np.sin(theta))
    parallel=abs((a[:,None]-a+90)%180-90)
    peer=(parallel<6.)&(abs(np.log(h[:,None]/h))<.50)&(abs(t[:,None]-t)<.13)&(along<.53*(w[:,None]+w))&(dist<5.5*h)&(dist>.89*h)
    support=(peer*clip01((b-.19)/.24)).max(1)
    cand[:,5]+=.25*support
    same=(abs(t[:,None]-t)<.055)&(b[None,:]>.58)&(np.hypot(dx,dy)<5*np.maximum(w,36))&(np.hypot(dx,dy)>1.2*h)
    cand[:,5]+=.04*same.any(1)
    return list(cand[cand[:,5]>=th])



def link_parts(rows,gray):
    """合并同轴、等厚、间隔很小的碎片。横跨大片白纸时保持分离。"""
    from barscan import read
    linked=[]
    for src in sorted(rows,key=lambda r:-r[2]):
        z=src.copy()
        for b in linked:
            x,y,w,h,a=b[:5]
            if abs((a-z[4]+90)%180-90)>6.5 or abs(h-z[3])>max(2.,h*.23):continue
            u=np.array([np.cos(np.deg2rad(a)),np.sin(np.deg2rad(a))])
            shift=z[:2]-b[:2]
            dx=shift@u
            dy=shift@np.array([-u[1],u[0]])
            gap=abs(dx)-.5*(w+z[2])
            if abs(dy)>max(1.75,h*.22) or gap>1.25*h or abs(b[6]-z[6])>.125:continue
            if gap>1.:
                coords=b[:2]+np.linspace(w*.5,abs(dx)-z[2]*.5,7)[:,None]*np.sign(dx)*u
                if (read(gray,coords)>193).mean()>.54:continue
            lo=min(-.5*w,dx-.5*z[2])
            hi=max(.5*w,dx+.5*z[2])
            b[:2]+=(lo+hi)*.5*u
            b[2]=hi-lo
            b[5]=max(b[5],z[5])
            break
        else:linked.append(z)
    return linked

