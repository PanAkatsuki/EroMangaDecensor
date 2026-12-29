"""Measure a narrow gray halo between two confirmed strips of white paper."""
import pixel_trace as audit
import cv2
import numpy as np

from local_screen import unit
from noisy_paper import _phase


def _runs(side, shift, before, now):
    # Sliding windows follow the contour. Use the original dip to retain
    # evidence even when a corner pass has already fixed most of a run.
    t = side.t
    d = side.d-shift
    y,x = side.y,side.x
    outer = (d> -5.)&(d< -1.65)
    inner = (d>1.65)&(d<4.65)
    v = now[y,x]
    if ((d< -1.38)&(v>=248.)).sum()<7 or ((d>1.12)&(v>=247.)).sum()<5:
        return
    centers = np.arange(np.ceil(t[0]),np.floor(t[-1])+1.)
    lo,hi = np.searchsorted(t,[centers-3.5,centers+3.5])

    def total(a):
        sums = np.r_[0.,np.cumsum(a,dtype=float)]
        return sums[hi]-sums[lo]

    def paper(mask,cut):
        n = total(mask)
        clean = (n>=10)&(total(mask&(v>=cut))>=.77*n)
        level = total(mask*np.maximum(v,236.))/np.maximum(n,1.)
        return clean,level

    out,a = paper(outer,248.)
    inside,b = paper(inner,247.)
    ok = out&inside&(a>=251.)&(b>=249.)&(abs(a-b)<6.)
    # Near lettering the next ink stroke can be only a few pixels
    # away. Accept a shorter reference only for a deep, continuous dip
    # with repeated paper highlights on the masked side.
    near = (d> -3.2)&(d< -1.38)
    back = (d>1.12)&(d<3.2)
    n,m = total(near),total(back)
    clean = near&(v>=248.)
    short = (n>=8)&(total(clean)>=.74*n)&(m>=8)
    short &= (total(back&(v>=249.))>=.33*m)&(total(back&(v>=233.))>=.70*m)
    if not (ok|short).any():
        return
    # A broad two-sided trough near the fitted transition distinguishes
    # edge loss from a narrow pen stroke or a shadow deeper inside.
    left = (d> -1.05)&(d<0.)
    right = (d>=0.)&(d<1.10)
    band = left|right
    orig = before[y,x]
    gap = (255.-orig).clip(0.,42.)
    n = total(band)
    # When the boundary falls exactly on pixel centers the dark center
    # row has two lighter shoulders, one row to either side.
    aligned = total((abs(d)<.18)&(gap>20.))>=4
    aligned &= (total(left&(gap>=6.))>=4)&(total((d>.8)&(d<1.1)&(gap>=6.))>=4)
    deep = (total(band&(gap>=16.))>=.61*n)&(total(right&(gap>=20.))>=3)
    short &= aligned|(deep&(total(left&(gap>=9.))>=4))
    narrow = short&~ok
    ok |= short
    ok &= (n>=10)&(total(band&(orig<205.))==0)
    # A nearby paper pass supplies additional evidence for sections
    # where just a few border pixels were too dark for that pass.
    known = total(band&(v-orig>=4.))>=.6*n
    ok &= known|aligned|((total(left&(gap>=15.))>=2)&(total(right&(gap>=15.))>=2))
    ok &= aligned|(total(band&(gap>=8.))>=np.where(known,.36,.55)*n)
    ok &= known|(total(band&(gap>=20.))>=3)
    level = np.where(narrow,total(clean*v)/np.maximum(1.,total(clean))-1.,.5*(a+b))
    def mean(mask):
        return total(mask*gap)/np.maximum(1.,total(mask))-(255.-level)
    l,r = mean(left),mean(right)
    ok &= (l>4.)&(r>6.)&(l+r>15.)&(l>.29*r)&(r>.32*l)
    ok &= total(left&(gap>=6.))>=3
    ok &= total(right&(gap>=8.))>=3
    # A coherent single pixel line lacks a shoulder on the exterior.
    shoulder = (d> -1.1)&(d< -.45)
    ok &= total(shoulder&(gap>=4.))>=2
    wings = band&(abs(d)>.56)
    ok &= (total(wings)<3)|(total(wings&(gap>=5.))>=2)
    ok &= total(band&(v<249.))>0
    if not ok.any():
        return
    return d,centers,ok,level,l+r,narrow


def _corner(side,shift,at_end,level,active,contour,phase,ink,src,now,change):
    # The contour sampler omits the ambiguous tip shared by two edges.
    # Visit only the immediate neighborhood of a verified white corner.
    j = -1 if at_end else 0
    nx,ny = side.normal
    tx,ty = (-ny,nx) if at_end else (ny,-nx)
    end = side.length-side.t[j] if at_end else side.t[j]
    cx = side.x[j]+.5-side.d[j]*nx-end*tx
    cy = side.y[j]+.5-side.d[j]*ny-end*ty
    yy,xx = np.mgrid[int(cy)-6:int(cy)+7,int(cx)-6:int(cx)+7]
    take = (yy>=0)&(xx>=0)&(yy<src.shape[0])&(xx<src.shape[1])
    y,x = yy[take],xx[take]
    along = (x+.5-cx)*tx+(y+.5-cy)*ty
    depth = (x+.5-cx)*nx+(y+.5-cy)*ny-shift
    outer = (along>=0.)&(along<4.)&(depth> -3.5)&(depth< -1.45)&contour.valid[y,x]
    if outer.sum()<5 or np.mean(src[y[outer],x[outer]]>=248.)<.80:
        return
    near = (along>-.7)&(along<2.6)&(depth> -1.25)&(depth<2.5)
    near &= contour.valid[y,x]&(active[y,x]>0.)&~ink[y,x]&(phase[y,x]<.085)
    fade = unit((along[near]+.7)/.8)*unit((depth[near]+1.25)/.75)*unit((2.5-depth[near])/.9)
    y,x = y[near],x[near]
    gain = .94*fade*unit((src[y,x]-208.)/11.)*np.clip(level-src[y,x],0.,35.)
    change[y,x] = np.maximum(change[y,x],src[y,x]+gain-now[y,x])


def _mild_runs(side,shift,before,pixels):
    """Look for a shallow trough between two near-white shoulders.

    Measure each shoulder separately. A gray fill, brightness step or ramp
    can have a white exterior but lacks a dip below its interior shoulder.
    """
    t,d=side.t,side.d-shift
    z=before[side.y,side.x]
    outer=(d>-5.)&(d< -1.65)
    inner=(d>1.65)&(d<4.65)
    left=(d> -1.05)&(d<0.)
    right=(d>=0.)&(d<1.1)
    band=left|right
    if (np.count_nonzero(outer&(z>=252.))<12 or np.count_nonzero(inner&(z>=249.))<10
            or np.count_nonzero(left&(z<253.))<4 or np.count_nonzero(right&(z<250.))<4):
        return
    centers=np.arange(np.ceil(t[0]),np.floor(t[-1])+1.)
    lo,hi=np.searchsorted(t,[centers-3.5,centers+3.5])

    def total(a):
        s=np.r_[0.,np.cumsum(a,dtype=float)]
        return s[hi]-s[lo]

    def mean(mask,n):
        return total(np.where(mask,z,0.))/np.maximum(n,1.)

    no,ni,nl,nr=map(total,(outer,inner,left,right))
    a,b=mean(outer,no),mean(inner,ni)
    ok=(no>=12)&(ni>=10)&(nl>=5)&(nr>=5)
    ok&=(a>=253.)&(b>=250.)&(abs(a-b)<4.5)
    ok&=(total(outer&(z>=251.))>=.90*no)&(total(inner&(z>=248.))>=.85*ni)
    ok&=total((outer|inner)&(z<238.))==0
    # Reject strokes, previously corrected spans and single-sided shadows.
    ok&=total(band&((z<237.)|(np.rint(pixels[side.y,side.x])!=np.rint(z))))==0
    l,r=a-mean(left,nl),b-mean(right,nr)
    # On a pixel-centered edge the exterior row is a shoulder rather
    # than the darkest row. Still require a dip on both sides.
    aligned=total((abs(d)<.15)&(z<249.))>=4
    ok&=(l>=np.where(aligned,1.7,2.25))&(r>=2.25)&(l+r>=7.)&(l+r<=24.)
    ok&=(l>=np.where(aligned,.24,.34)*r)&(r>=.34*l)
    ok&=(total(left&(z<253.))>=.6*nl)&(total(right&(z<250.))>=.55*nr)
    # A thin, solid pencil stroke can also straddle an edge. Require a
    # lighter shoulder beyond the center of the dip. With no samples there
    # (half-pixel alignment), require a small interior paper offset.
    wing=(abs(d)>.70)&(abs(d)<1.40)
    nw=total(wing)
    ok&=np.where(nw>=3,total(wing&(z<252.8))>=np.maximum(2.,.20*nw),a-b>1.)
    # With equal paper levels require a graded shoulder. A flat narrow
    # stripe has only two levels and should not be mistaken for a halo.
    middle=total(wing&(z>249.5)&(z<253.))
    ok&=(a-b>1.)|((middle>=3)&(l+r>=10.))
    if ok.sum()<3:return
    return d,centers,ok,a,b,l,r,lo,hi


def _mild(side,runs,before,pixels,active,phase,ink,change):
    d,centers,ok,a,b,l,r,lo,hi=runs
    t,y,x=side.t,side.y,side.x
    wave=phase[y,x]
    # Repeated dots raise the phase response; require agreement over a run
    # of adjacent windows, not a row of isolated white highlights.
    near=(abs(d)<2.5)
    def total(values):
        s=np.r_[0.,np.cumsum(values,dtype=float)]
        return s[hi]-s[lo]
    local=total(wave*near)/np.maximum(1,total(near))
    ok&=local<.105
    ok&=total(near&ink[y,x])==0
    ok&=total(near&(change[y,x]>0.))==0
    middle=np.flatnonzero(ok[:-2]&ok[1:-1]&ok[2:])+1
    if not middle.size:return
    seeds=np.unique(np.concatenate((middle-1,middle,middle+1)))
    j=np.searchsorted(centers[seeds],t)
    p=seeds[np.maximum(0,j-1)]
    q=seeds[np.minimum(j,len(seeds)-1)]
    k=np.where(abs(t-centers[p])<abs(t-centers[q]),p,q)
    distance=abs(t-centers[k])
    use=(distance<3.)&(d> -1.4)&(side.d> -1.45)&(d<2.35)&(wave<.24)
    use&=(active[y,x]>0.)&~ink[y,x]&(change[y,x]==0.)
    use&=(np.rint(before[y,x])==np.rint(pixels[y,x]))&(before[y,x]>=237.)
    if not use.any():return
    iy,ix=y[use],x[use]
    z=d[use]
    i=k[use]
    # Interpolate between the local paper levels rather than painting to 255.
    goal=a[i]+unit((z+1.35)/3.)*(b[i]-a[i])
    cap=np.minimum(11.,1.6*np.where(z<0.,l[i],r[i])+1.)
    confidence=.55*wave[use]+.45*local[i]
    fade=unit((3.-distance[use])/1.75)*unit((.21-confidence)/.08)
    fade*=unit((z+1.4)/.75)*unit((2.35-z)/1.1)
    amount=.9*fade*np.clip(goal-pixels[iy,ix],0.,cap)
    change[iy,ix]=np.maximum(change[iy,ix],amount)


def refine(before,pixels,active,grid,contour,report,write=None):
    shifts = report.get('edge_fit_px') if contour.depth is None else None
    phase = None
    change = np.zeros_like(pixels)
    for side in contour.sides:
        shift = shifts[side.index][0] if shifts is not None else 0.
        runs = _runs(side,shift,before,pixels)
        if runs is None:
            continue
        d,centers,ok,level,loss,narrow = runs
        if phase is None:
            phase = _phase(before.astype('f',copy=False),[grid] if grid is not None else [])
            ink = cv2.dilate((before<195.).astype('uint8'),None)>0
        t,y,x = side.t,side.y,side.x
        # Veto periodic dots even when their highlights look like paper.
        wave = phase[y,x]
        lo,hi = np.searchsorted(t,[centers-3.5,centers+3.5])
        weights = np.r_[0.,np.cumsum(wave,dtype=float)]
        ok &= weights[hi]-weights[lo]<np.where(narrow,.075,.13)*(hi-lo)
        # Require at least three corroborating windows for short strips.
        count = np.r_[0,np.cumsum(ok)]
        ix = np.arange(len(ok))
        repeats = count[np.minimum(ix+4,len(ok))]-count[np.maximum(ix-3,0)]
        ok &= ~narrow|(repeats>=3)
        if ok.sum()<2:
            continue
        # Require nearby agreement and limit each pixel by a single
        # estimate. Overlapping windows cannot add their gains together.
        narrow = narrow[ok]
        centers,level,loss = centers[ok],level[ok],loss[ok]
        j = np.searchsorted(centers,t)
        a,b = np.maximum(j-1,0),np.minimum(j,len(centers)-1)
        k = np.where(abs(t-centers[a])<abs(t-centers[b]),a,b)
        radius = abs(t-centers[k])
        lo,hi = np.searchsorted(centers,[t-3.8,t+3.8])
        use = (hi-lo>=2)&(radius<3.5)&(d> -1.45)&(d<1.95)&(side.d> -1.45)
        # Follow the last few pixels of a confirmed dip between strokes.
        # Stop at ink crossing the rim, even at a very acute angle.
        short = narrow[k]
        reach = short&(radius<5.5)&(wave<.10)&(d> -1.3)&(d<2.6)
        if reach.any():
            obstacles = t[(abs(d)<1.1)&(before[y,x]<202.)]
            reach &= np.searchsorted(obstacles,t)==np.searchsorted(obstacles,centers[k])
            reach &= (before[y,x]>=210.)&((d<1.3)|(before[y,x]>=230.))
            use |= reach
        use &= (active[y,x]>0.)&contour.valid[y,x]&~ink[y,x]&(wave<.21)&(side.d> -1.45)
        if not use.any():
            continue
        iy,ix = y[use],x[use]
        z = d[use]
        src = before[iy,ix]
        goal = level[k[use]]
        cap = np.minimum(39.,1.25*loss[k[use]]+8.)
        # The strength tapers away from the boundary. Earlier corrections
        # count toward this ceiling, including a partially restored corner.
        far = reach[use]
        fade = unit((np.where(far,5.5,3.5)-radius[use])/1.5)*unit((.21-wave[use])/.08)
        fade *= unit((z+1.45)/.65)*unit((np.where(far,2.6,1.95)-z)/.8)
        fade *= unit((pixels[iy,ix]-np.where(short[use],202.,205.))/9.)
        gain = np.clip(goal-src,0.,cap)
        target = src+.96*fade*gain
        change[iy,ix] = np.maximum(change[iy,ix],target-pixels[iy,ix])
        for end,distance in ((False,centers),(True,side.length-centers)):
            close = narrow&(distance<5.)
            if close.sum()>=2:
                _corner(side,shift,end,np.median(level[close]),active,contour,
                        phase,ink,before,pixels,change)
    # Only inspect unclaimed runs after the stronger halo and corner pass.
    prior=None
    for side in contour.sides:
        shift=shifts[side.index][0] if shifts is not None else 0.
        mild=_mild_runs(side,shift,before,pixels)
        if mild is None:continue
        if phase is None:
            phase=_phase(before.astype('f',copy=False),[grid] if grid is not None else [])
            ink=cv2.dilate((before<195.).astype('uint8'),None)>0
        if prior is None:prior=change>0.
        _mild(side,mild,before,pixels,active,phase,ink,change)
    if write is not None:
        change *= write
    result = pixels+change
    n = int(np.count_nonzero(np.rint(result)!=np.rint(pixels)))
    if not n:
        return pixels
    if prior is not None:
        mild_mask=~prior&(np.rint(result)!=np.rint(pixels))
        light=int(np.count_nonzero(mild_mask))
        if light:
            report['mild_halo_pixels']=report.get('mild_halo_pixels',0)+light
            trace=audit.active()
            if trace is not None:trace.mark_mild_halo(mild_mask)
    report['paper_halo_pixels'] = report.get('paper_halo_pixels',0)+n
    return result


def finish(before,pixels,active,grid,contour,report,write=None):
    """Reserve only the areas already corrected, not the entire box."""
    import paper_span
    available = write
    if before is not pixels and (report.get('white_pixels') or report.get('paper_edge_pixels')):
        # A second interior lift is unwarranted in the same local patch.
        fixed = (np.rint(pixels)>np.rint(before)).astype('uint8')
        free = cv2.dilate(fixed,None,iterations=5)==0
        available = free if write is None else free*write
    pixels = paper_span.refine(pixels,active,grid,contour,report,available)
    audit.record('span',pixels)
    return refine(before,pixels,active,grid,contour,report,write)
