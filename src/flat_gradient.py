"""Fit local, corroborated Flat exposure errors on actual opposing segments."""
import numpy as np
from engine55 import cdf, SIGMA


def _pairs(contour):
    """Only pair segments whose inward normals face each other."""
    sides=sorted((s for s in contour.sides if s.length>=16. and len(s.t)>80),
                 key=lambda s:s.length,reverse=True)
    for i,a in enumerate(sides):
        for b in sides[i+1:]:
            if np.dot(a.normal,b.normal)<-.94:
                yield a,b


def _fit(u,v,width,gap,outer,inner,tone,valid,wide=False):
    """Share a smooth surface across the seam, separating the exposure bias.

    The inner samples determine curvature; the outside shoulders constrain
    the same surface independently. Exclude the transition band entirely.
    """
    use=valid&(inner|outer)
    if min((use&outer).sum(),(use&inner).sum())<24:
        return
    x=u[use]
    y=v[use]
    core=inner[use]
    for part in (y<0.,y>=0.):
        for flank in (part&core,part&~core):
            if flank.sum()<11 or np.ptp(x[flank])<7.5:
                return
    data=tone[use]
    # Balance the cumulative weight of the two shoulders against the fill.
    scale=np.array([1.,width*.5,gap*.5])
    plane=np.stack((np.ones_like(x),x,y),axis=1)/scale
    dx,dy=plane[:,1:].T
    a=np.column_stack((plane,dx*dx,dx*dy,dy*dy,-plane*core[:,None]))
    weight=np.where(core,min(1.,6./gap),1.)
    mid=np.median(data)
    data=data-mid
    # The weak curvature penalty stabilizes the fit on thin strips.
    reg=np.diag([.001,.02,.02,.15,.12,.12,.01,.08,.08])
    w=weight/(1.+(data/20.)**2)
    for _ in range(5):
        wt=a.T*w
        p=np.linalg.solve(wt@a+reg,wt@data)
        err=abs(data-a@p)
        w=weight/(1.+(err/3.5)**2)
    p[0]+=mid
    noise=max(.55,1.48*np.median(err))
    if noise>4. or np.max(abs(p[1:3]/scale[1:]))>1.6:
        return
    if np.max(abs(p[3:6]/[scale[1]**2,scale[1]*scale[2],scale[2]**2]))>.028:
        return
    # A correction cannot explain isolated marks or change sign over a strip.
    bias=p[6:]/scale
    swing=sum(abs(p[7:]))
    # For small exposure errors, require a broader and more uniform
    # measurement. A fit localized to a shadow or a step must fail.
    floor=max(1.15,1.45*noise) if wide else max(2.,1.7*noise)
    if wide and (abs(bias[0])>3.5 or swing>.42*abs(bias[0])):
        return
    if (abs(bias[0])<floor or np.max(abs(bias[1:]))>.29 or
            abs(bias[0])+swing>13. or abs(bias[0])-swing<(.75 if wide else 1.)):
        return
    good=err<max(3.,2.5*noise)
    for half,part in ((v<0.,y<0.),(v>=0.,y>=0.)):
        for mask,test in ((outer,~core),(inner,core)):
            if (good&test&part).sum()<.58*(mask&half).sum():
                return
    a,b=u/scale[1],v/scale[2]
    bg=p[0]+a*p[1]+b*p[2]+a*a*p[3]+a*b*p[4]+b*b*p[5]
    shift=bias[0]+u*bias[1]+v*bias[2]
    return bg,shift,noise


def _verify(d,raw,coverage,opacity,bg,shift,side,noise):
    # Hold out the measured edge. The raw samples must agree better with
    # an opacity error than with a real step or smooth shadow boundary.
    if min((d<0).sum(),(d>0).sum())<6:
        return False
    trans=1.-opacity*coverage
    error=bg*trans-raw
    fit=abs(error-shift*coverage*(1.-opacity))
    step=abs(error-shift*(d>0)*trans)
    smooth=abs(error-shift*(.5+d/8.)*trans)
    if np.median(fit)>=min(np.median(step),np.median(smooth))*.91 or np.median(fit)>2.7:
        return False
    # A shadow confined to one end of a strip must not authorize a change
    # across the entire interior. Test the paired loss on each edge.
    margin=.27*max(0.,noise-1.25)
    for half in (side,~side):
        if min(np.median((step-fit)[half]),np.median((smooth-fit)[half]))<=margin:
            return False
    return True


def _wide_check(u,d,raw,opacity,bg,shift,side):
    """Both ends must independently beat a real step and a soft shadow."""
    coverage=cdf(d/SIGMA)
    trans=1.-opacity*coverage
    error=bg*trans-raw
    fit=abs(error-shift*coverage*(1.-opacity))
    controls=(abs(error),abs(error-shift*(d>0)*trans),abs(error-shift*(.5+d/8.)*trans))
    # Test the paired gain on every quarter. Limit leverage of single
    # dark marks and glints without discarding sub-level differences.
    for flank in (side,~side):
        for end in (u<0.,u>=0.):
            mask=flank&end
            if np.count_nonzero(mask)<12:
                return False
            for control in controls:
                if np.clip(control[mask]-fit[mask],-1.,1.).mean()<.025:
                    return False
    return True


def _accumulate(sides,raw,pixels,coverage,dist,opacity,yy,xx,total,mass,missing=None):
    # Work in the bisector coordinates of the two actual sides. Their gap
    # can change along a trapezoid. Other parts of a polygon are independent.
    normal=np.subtract(sides[0].normal,sides[1].normal)
    nx,ny=normal/np.linalg.norm(normal)
    y,x,d=(np.concatenate([getattr(s,k) for s in sides]) for k in ('y','x','d'))
    side=np.arange(len(d))>=len(sides[0].d)
    u=x*ny-y*nx
    v=x*nx+y*ny
    lo=max(u[~side].min(),u[side].min())
    hi=min(u[~side].max(),u[side].max())
    if hi-lo<12.:
        return 0
    def line(s):
        a,b=s.normal
        offset=np.median(s.x*a+s.y*b-s.d)
        return np.array([offset,b*nx-a*ny])/(a*nx+b*ny)
    left,right=map(line,sides)
    gaps=(right-left)@np.array([[1.,1.],[lo,hi]])
    if gaps.max()<=9. or gaps.min()>=86.:
        return 0
    t=xx*ny-yy*nx
    z=xx*nx+yy*ny
    eligible=(z>=left[0]+left[1]*t)&(z<=right[0]+right[1]*t)
    outside=(d< -2.55)&(d> -5.7)
    wide=missing is not None
    if wide and hi-lo<40.:
        return 0
    width=min(48. if wide else 24.,hi-lo)
    step=16. if wide else 9.
    centers=np.linspace(lo+width/2,hi-width/2,1+int(np.ceil((hi-lo-width)/step)))
    counts=0
    for mid in centers:
        strip=abs(u-mid)<=width/2
        if min((strip&side).sum(),(strip&~side).sum())<35:
            continue
        l=left[0]+mid*left[1]
        r=right[0]+mid*right[1]
        gap=r-l
        if not 9.<gap<86.:
            continue
        y0=(l+r)*.5
        pred=np.flatnonzero(eligible&(abs(t-mid)<=width/2))
        if pred.size<max(40,.60*width*(gap-1.)):
            continue
        if wide and np.count_nonzero(missing[pred])<.20*pred.size:
            continue
        # Do not bridge a concave notch to collect a remote reference.
        ray=np.linspace(mid-.42*width,mid+.42*width,7)
        depth=np.linspace(0.,1.,int(gap))[:,None]
        pos=(left[0]+left[1]*ray+1.2)*(1.-depth)+(right[0]+right[1]*ray-1.2)*depth
        yi=np.rint(pos*ny-ray*nx).astype(int)
        xi=np.rint(pos*nx+ray*ny).astype(int)
        if (yi.min()<0 or yi.max()>=dist.shape[0] or xi.min()<0 or
                xi.max()>=dist.shape[1] or np.any(dist[yi,xi]<=0.)):
            continue
        outer=strip&outside
        edge=strip&(abs(d)<.75)
        if min((edge&side).sum(),(edge&~side).sum())<6:
            continue
        e=outer|edge
        ey,ex=y[e],x[e]
        jy,jx=yy[pred],xx[pred]
        pu=np.r_[u[e],t[pred]]-mid
        pv=np.r_[v[e],z[pred]]-y0
        # Fit on independent source samples. Earlier edge corrections can
        # bias the fitted curvature even when they touched only one strip.
        inverse=raw[jy,jx]/(1.-opacity*coverage[jy,jx])
        tone=np.r_[raw[ey,ex],inverse]
        valid=(tone>85.)&(tone<252.)
        border=np.r_[outer[e],np.zeros(len(jy),bool)]
        inner=np.r_[np.zeros(len(ey),bool),dist[jy,jx]>2.55]
        fit=_fit(pu,pv,width,gap,border,inner,tone,valid,wide)
        if fit is None:
            continue
        bg,shift,noise=fit
        n=len(ey)
        held=~outer[e]
        # Avoid validating against coverage already inferred from this
        # very transition. The nominal geometry provides a held-out check.
        if not _verify(d[edge],raw[y[edge],x[edge]],cdf(d[edge]/SIGMA),
                       opacity,bg[:n][held],shift[:n][held],side[edge],noise):
            continue
        if wide and not _wide_check(u[edge]-mid,d[edge],raw[y[edge],x[edge]],opacity,
                                    bg[:n][held],shift[:n][held],side[edge]):
            continue
        # Transfer only the bias. Preserve even subtle details independently
        # of the fitted surface and fade candidates at unsupported endpoints.
        err=abs(tone[n:]-(bg[n:]-shift[n:]))
        trust=np.clip((max(4.,noise*2.85)-err)/max(2.,noise*1.35),0.,1.)
        if trust.mean()<.66:
            continue
        counts+=1
        weight=np.clip(1.-abs(pu[n:])*2./width,0.,1.)
        if wide:
            weight*=missing[pred]
        # Remove the part already corrected, without reversing an earlier
        # decision or introducing any detail from the fitted surface.
        delta=shift[n:]
        paid=np.maximum(0.,np.sign(delta)*(pixels[jy,jx]-inverse))
        total[pred]+=weight*trust*np.sign(delta)*np.maximum(0.,abs(delta)-paid)
        mass[pred]+=weight
    return counts


def refine(raw,pixels,coverage,dist,opacity,contour,write,report):
    """Blend each confirmed local correction once, including overlapping pairs."""
    report.setdefault('flat_gradient_samples',0)
    report.setdefault('flat_gradient_pixels',0)
    report.setdefault('flat_gradient_wide_samples',0)
    if contour is None or not .12<opacity<.85 or dist.size>450000:
        return pixels
    if (dist[[0,-1],:]>0).any() or (dist[:,[0,-1]]>0).any():
        return pixels  # an incomplete polygon tile
    # The exposure fit reads the original signal, including real pixels
    # just outside a clipped selection. Ownership only limits the transfer.
    # Otherwise clipping one half can destroy both halves of a valid fit.
    yy,xx=np.nonzero((dist>.5)&(coverage>.65)&contour.valid)
    targets=write[yy,xx]>0
    if contour.border_fixed is not None:
        targets&=~contour.border_fixed[yy,xx]
    if not targets.any():
        return pixels
    src=pixels[yy,xx].astype(float)
    total=np.zeros_like(src)
    mass=np.zeros_like(src)
    counts=sum(_accumulate(pair,raw,pixels,coverage,dist,opacity,yy,xx,total,mass)
               for pair in _pairs(contour))
    # Revisit gaps in coverage just once, with a broader field of view.
    # Freeze the support so neither strip order nor clipping can change it.
    missing=mass==0.
    if missing.any():
        wide=sum(_accumulate(pair,raw,pixels,coverage,dist,opacity,yy,xx,total,mass,missing)
                 for pair in _pairs(contour))
        report['flat_gradient_wide_samples']+=wide
        counts+=wide
    report['flat_gradient_samples']+=counts
    if not counts:
        return pixels
    correction=total/np.maximum(.48,mass)
    confidence=np.clip((dist[yy,xx]-.45)/1.8,0.,1.)
    new=np.clip(src+.84*confidence*np.clip(correction,-9.,9.),0.,255.)
    take=targets&(np.rint(src)!=np.rint(new))
    if not take.any():
        return pixels
    out=pixels.copy()
    out[yy[take],xx[take]]=new[take]
    report['flat_gradient_pixels']+=int(take.sum())
    return out
