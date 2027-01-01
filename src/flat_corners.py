"""Recover Flat tips using overlapping, locally verified contour samples."""
import numpy as np
import flat_short
from engine55 import cdf, SIGMA, unit


def _shoulders(t,z,d,values,valid):
    """Use flat samples on both sides; the adjacent edge may clip the interior."""
    outside=(d< -2.15)&(d> -5.9)
    inside=(d>2.36)&(d<5.9)
    anchors=valid&(values>78.)&(outside|inside)
    a,b=outside&anchors,inside&anchors
    if min(a.sum(),b.sum())<6:
        return
    x,y=np.median(values[a]),np.median(values[b])
    if min(x,y)<108. or abs(x-y)>26.:
        return
    # Fit a common low-frequency ramp without chasing isolated strokes.
    u=np.stack((np.ones_like(t),t-t[anchors].mean(),z),axis=-1)
    r=u[anchors]
    levels=values[anchors]
    weight=1./(1.+((levels-np.where(a[anchors],x,y))/9.)**2)
    for _ in range(3):
        wt=r.T*weight
        beta=np.linalg.solve(wt@r+np.diag([.0001,1.,1.]),wt@levels)
        err=levels-r@beta
        weight=1./(1.+(err/6.)**2)
    if abs(beta[1])>2.4 or abs(beta[2])>3.2:
        return
    pred=u@beta
    delta=abs(values-pred)
    noise=max(1.,1.48*np.median(abs(err)))
    if noise>13.:
        return
    for side in (a,b):
        if np.mean(delta[side]<max(5.,1.9*noise))<.60:
            return
    # Reject distinct plateaus even if the fitted slope would connect them.
    detrended=values-beta[1]*t
    gap=abs(np.median(detrended[a])-np.median(detrended[b]))
    spread=sum(np.median(abs(detrended[k]-np.median(detrended[k]))) for k in (a,b))
    if gap>max(8.,4.5*spread):
        return
    return pred,noise


def _nearby(t,d,values,valid):
    # In a corner a crossing may occlude the far end of the reference.
    # Accept local plateaus only on a previously verified side, with a
    # strong agreement both across and along the edge.
    local=valid&(t<8.)&(t>1.25)&(values>100.)
    a=local&(d< -2.15)
    b=local&(d>2.35)
    if min(a.sum(),b.sum())<5:
        return
    x,y=np.median(values[a]),np.median(values[b])
    if abs(x-y)>16.:
        return
    levels=np.where(a,x,y)
    dev=abs(values-levels)
    if min((dev[a]<15.).mean(),(dev[b]<15.).mean())<.54:
        return
    return x+(y-x)*np.clip((d+3.6)/7.2,0.,1.),max(1.,np.median(dev[a|b])*1.1)


def _evidence(t,z,d,observed,base,fit,free,known):
    if fit is None:
        return
    pred,noise=fit
    # Require a consistent pair in the unedited input on THIS segment. A
    # neighboring halo can support a short run, never create one by itself.
    front=(d> -1.5)&(d<-.20)
    back=(d>.33)&(d<1.85)
    valid=free&(t>1.45)&(abs(d-z)<.03)
    f=front&valid
    b=back&valid
    if min(f.sum(),b.sum())<4:
        return
    excess=observed-pred
    old=pred-base
    rise=np.median(excess[f])
    drop=np.median(-excess[b])
    peak=np.median(-old[f])
    dip=np.median(old[b])
    if not known:
        # On a new side verify the weak outer lobe on disjoint runs.
        # Otherwise a chance fluctuation near parallel ink can look paired.
        split=np.median(t[f])
        for group in (f&(t<=split),f&(t>split)):
            if group.sum()<2 or np.median(excess[group])<max(1.15,.85*noise):
                return
    if rise<max(.85 if known else 1.9,noise*(.35 if known else 1.15)):
        return
    if drop<max(4.,noise*.95) or not 3.<dip<48. or not -4.<peak<35.:
        return
    if peak+dip<max(8.,1.3*noise):
        return
    lit=f&(excess>.65)&(old> -45.)
    dim=b&(excess< -3.)&(old>2.)&(old<60.)
    if lit.sum()<max(3,.48*f.sum()) or dim.sum()<max(3,.48*b.sum()):
        return
    if min(np.ptp(t[lit]),np.ptp(t[dim]))<(1.75 if known else 2.25):
        return
    return pred,noise,dip,peak


def refine(raw,base,final,dist,coverage,opacity,contour,allowed,protected,report,*,short=None):
    if contour is None or not .12<opacity<.86:
        return final
    vertices=np.asarray(contour.vertices,dtype=float)
    known=set(report.get('flat_seam_sides',()))|set(report.get('flat_review_sides',()))
    checked=used=0
    changes=set(report.get('flat_corners_sides',()))
    delta=weight=None
    written=[]
    for k,(cx,cy) in enumerate(vertices):
        x0,y0=int(np.floor(cx)),int(np.floor(cy))
        roi=np.s_[max(0,y0-15):min(raw.shape[0],y0+16),max(0,x0-15):min(raw.shape[1],x0+16)]
        if not (0<=roi[0].start<roi[0].stop and 0<=roi[1].start<roi[1].stop):
            continue
        y,x=np.mgrid[roi]
        x,y=x+.5-cx,y+.5-cy
        d=dist[roi]
        permit=allowed[roi]&contour.valid[roi]&(coverage[roi]>0.)&(d> -1.66)&(d<2.18)
        if not permit.any():
            continue
        free=contour.valid[roi]&~protected[roi]
        if contour.border_fixed is not None:
            free=free&~contour.border_fixed[roi]
        # Nominal, independent transmission for confirming the ripple.
        observed=raw[roi]/(1.-opacity*cdf(d/SIGMA))
        sides=[]
        for sign in (-1,1):
            j=(k+sign)%len(vertices)
            index=k if sign>0 else j
            dx,dy=vertices[j]-vertices[k]
            length=float(np.hypot(dx,dy))
            if length<4.:
                continue
            t=(dx*x+dy*y)/length
            z=sign*(dx*y-dy*x)/length
            span=min(length,12.5)
            lane=(t>=0.)&(t<=span)&(abs(z)<6.25)&(abs(d-z)<.06)
            if not (lane&permit).any():
                continue
            checked+=1
            fit=_shoulders(t,z,d,final[roi],lane&free)
            if fit is None and index in known and short and index in short:
                extra=flat_short.interior(z,d)&(t>=0.)&(t<=span)
                fit=_shoulders(t,z,d,final[roi],(lane|extra)&free)
            if fit is None and index in known:
                fit=_nearby(t,d,final[roi],lane&free)
            vote=_evidence(t,z,d,observed,base[roi],fit,lane&free,index in known)
            if vote is not None:
                sides.append((index,length,t,z,vote))
                used+=1
        for index,length,t,z,(pred,noise,dip,peak) in sides:
            # On a junction the two independent estimates should converge.
            # A crossing stroke or abrupt change must not propagate round it.
            if len(sides)==2:
                neighbor=next(s[-1][0] for s in sides if s[0]!=index)
                compatible=abs(neighbor-pred)<max(6.,noise)
                blend=.5*unit((4.-t)/4.)*compatible
                pred=pred+blend*(neighbor-pred)
            same=(abs(d-z)<.04)&(t>=0.)&(t<=length)
            if len(sides)==2:
                same|=(t<0.)&(z<0.)&(np.hypot(t,z)<1.67)
            residual=pred-final[roi]
            old=pred-base[roi]
            positive=(old>1.)&(d>-.28)
            negative=(old< -1.)&(d<.51)
            local=permit&same&(positive|negative)&(residual*old>0.)
            cap=np.where(positive,np.clip(1.7*dip+8.,11.,48.),np.clip(1.9*peak+10.,9.,31.))
            confidence=unit((cap+7.-abs(old))/9.)*unit((final[roi]-78.)/60.)
            confidence*=unit((2.22-d)/.52)*unit((d+1.8)/.40)
            reach=max(5.,.54*length+1.) if length<=20. else 7.
            # Prior windows may already have removed the seam farther
            # along the edge. Recheck the local signed contrast first.
            band=free&same&(t>=1.25)&(t<max(reach,8.))
            a=band&(d<-.18)&(d> -1.52)
            b=band&(d>.28)&(d<1.83)
            gain=0.
            if min(a.sum(),b.sum())>=4:
                seen=final[roi]
                gap=np.median(seen[a])-np.median(seen[b])
                gap-=.25*(np.median(pred[a])-np.median(pred[b]))
                gain=unit((gap-1.5)/7.)
            # At a vertex the straight strip cannot see the first samples.
            # Require good color continuity, or an independent local dip.
            sharp=unit((9.-noise)/6.)
            tip=unit((2.6-t)/1.05)*sharp
            w=local*unit((reach-t)/2.7)*np.maximum(gain,tip)
            step=np.sign(residual)*np.maximum(0.,np.minimum(abs(residual),abs(old))-.22*noise)
            shift=np.clip(step,-24.,35.)*confidence
            take=(w>0.)&(abs(shift)>.52)
            if not take.any():
                continue
            if min(a.sum(),b.sum())>=4:
                # Restrict the interior proposal before blending with the
                # other vertex. Do not replace an undershoot with a halo.
                preview=seen+w*shift/np.maximum(.85,w)
                swing=(np.median(preview[b])-np.median(seen[b])
                       -np.median(preview[a])+np.median(seen[a]))
                if swing>max(gap,0.)+.6:
                    w=np.where(t<1.25,w,w*max(0.,gap)/swing)
            if delta is None:
                delta=np.zeros_like(dist,dtype='f')
                weight=np.zeros_like(delta)
            delta[roi]+=w*shift
            weight[roi]+=w
            written.append((index,roi,(w>0)&(abs(shift)>.52)))
    out=final
    count=0
    if delta is not None:
        new=np.clip(final+.975*delta/np.maximum(.85,weight),0.,255.)
        take=np.rint(new)!=np.rint(final)
        count=int(take.sum())
        if count:
            out=np.where(take,new,final)
            for index,roi,support in written:
                if np.any(support&take[roi]):
                    changes.add(index)
    for key,value in (('checked',checked),('windows',used),('pixels',count)):
        name='flat_corners_'+key
        report[name]=report.get(name,0)+value
    report['flat_corners_sides']=sorted(changes)
    return out
