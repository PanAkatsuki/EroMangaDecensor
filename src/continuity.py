"""验证同一条笔画是否从遮罩两侧连续穿过，按实测剖面修复边界附近的缺口。"""
import numpy as np
from split_tone import sample,fade


def matched_tracks(data,origin,n,t,span,depth):
    # 在沿边的坐标系里以四分之一像素取样。对每个方向分别检查两端的线心和两侧留白。
    u=np.arange(-5.,span+5.,.25)
    offsets=np.linspace(2.45,min(6.,depth-1.45),7)
    z=np.r_[-offsets,offsets][:,None]
    x,y=origin[:,None,None]+n[:,None,None]*z+t[:,None,None]*u
    scan=sample(data,x,y)
    left,right=np.roll(scan,8,axis=1),np.roll(scan,-8,axis=1)
    paper=np.minimum(left,right)
    darkness=np.maximum(0.,paper-scan)
    evidence=darkness*fade(paper,96.,177.)
    best=np.zeros(len(u))
    slopes=np.zeros_like(best)
    rows=np.arange(len(z))[:,None]
    for m in np.arange(-.875,.876,.125):
        j=np.rint(m*z*4.).astype(int)+np.arange(len(u))
        strip=evidence[rows,np.clip(j,0,len(u)-1)]
        a,b=strip.reshape(2,-1,len(u))
        x0,x1=a.mean(0),b.mean(0)
        support=np.minimum(x0,x1)
        score=support+.13*(x0+x1)-.5*(a.std(0)+b.std(0))
        score*=fade(np.minimum(a.min(0),b.min(0)),3.,18.)
        score*=fade(support/np.maximum(np.maximum(x0,x1),1.),.22,.55)
        better=score>best
        slopes[better]=m
        best[better]=score[better]
    valid=(best>27.)&(best>=np.roll(best,1))&(best>np.roll(best,-1))&(u>2.)&(u<span-2.)
    accepted=[]
    for i in np.argsort(-best*valid):
        if not valid[i]:break
        if any(abs(u[i]-s)<2.2 for s in accepted):continue
        accepted.append(u[i])
        m=slopes[i]
        indices=i+np.rint(z*m*4).astype(int)+np.arange(-6,7)
        if indices.min()<0 or indices.max()>=len(u):continue
        strip=scan[rows,indices]
        pos=u[indices]
        wings=np.minimum(strip[:,:2].mean(1),strip[:,-2:].mean(1))
        ink=np.maximum(0.,wings[:,None]-strip)
        weights=(np.maximum(ink-5.,0))**1.25
        center=(weights*pos).sum(1)/np.maximum(.01,weights.sum(1))
        residual=center-(u[i]+m*z[:,0])
        if np.percentile(abs(residual),85)>.54:continue
        # 从两端的实测位置和宽度估计过渡，不延长只有一侧可见的笔画。
        m0=m+np.sum(residual*z[:,0])/np.sum(z*z)
        s0=u[i]+residual.mean()
        peak=np.median(ink.max(1))
        strength=np.median(ink.sum(1))*.25
        if peak<28. or strength<36.:continue
        sigma=np.clip(strength/(2.51*peak)*.77,.44,.84)
        # 只有在交界处检测到比两边更浅的短缺口才能启用。
        q=np.arange(-1.75,1.76,.35)
        cx,cy=origin[:,None]+t[:,None]*(s0+m0*q)+n[:,None]*q
        core=sample(data,cx,cy)
        bg=np.interp(q,[-2.5,2.5],[np.median(wings[:7]),np.median(wings[7:])])
        missing=np.mean(np.clip((core-bg+peak)/peak,0.,1.))
        if missing<.33:continue
        yield s0,m0,sigma,peak,float(missing),bg[[0,-1]]


def bridge(data,sides,normals,protected,report):
    out=data.copy()
    count=0
    for k,d in enumerate(sides):
        along=sides[(k+3)%4]
        span=along[0,0]+sides[(k+1)%4][0,0]
        depth=d[0,0]+sides[(k+2)%4][0,0]
        if span<7 or depth<6.3 or span>2800:continue
        n,t=np.asarray(normals[k]),np.asarray(normals[(k+3)%4])
        origin=-d[0,0]*n-along[0,0]*t
        edge=np.nonzero((abs(d)<3.1)&(along>1.)&(along<span-1.)&~protected)
        y,x=edge
        if not len(y):continue
        z=d[edge]
        for center,slope,width,peak,missing,paper in matched_tracks(data,origin,n,t,span,depth):
            lateral=along[edge]-center-slope*z
            ids=np.flatnonzero(abs(lateral)<width*2.15)
            if not len(ids):continue
            iy,ix=y[ids],x[ids]
            reference=np.interp(z[ids],[-2.6,2.6],paper)
            target=reference-1.12*peak*np.exp(-.5*(lateral[ids]/width)**2)
            gap=fade(abs(z[ids]),3.1,1.65)*fade(missing,.30,.68)
            correction=np.clip((out[iy,ix]-target)*gap,0.,124.)
            if correction.max()>9.:count+=1
            out[iy,ix]-=correction
    report['matched_gaps']=count
    return out.clip(0,255)

