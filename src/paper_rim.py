"""Local white paper calibration for short mixed halftone boundaries."""
import cv2
import numpy as np
from local_screen import unit
from segment_rim import _reference


def _paper(side,src,t,inside):
    wide = _reference(side,src,t,inside)
    if wide is None:
        return
    near = _reference(side,src,t,inside,near=True)
    level,_,trust = wide
    if near is not None:
        use = near[2]>trust+.06
        level = np.where(use,near[0],level)
        trust = np.where(use,near[2],trust)
    return level,trust


def _measure(side,src,coverage,shift,period):
    # Use short runs along the contour. A dark grid elsewhere in the same
    # box must not stand in for the white paper under this stretch.
    z = side.d-shift
    valid = (side.d> -1.45)&(side.d<2.85)&(coverage[side.y,side.x]>0.)
    if valid.sum()<12:
        return
    y,x,t,d = (a[valid] for a in (side.y,side.x,side.t,z))
    px = src[y,x]
    if (px>219.).sum()<10 or np.ptp(t)<5.:
        return
    bins,index = np.unique(np.floor(t),return_inverse=True)
    centers = bins+.5
    inside = _paper(side,src,centers,True)
    outside = _paper(side,src,centers,False)
    if inside is None or outside is None:
        return
    hi,a = inside
    lo,b = outside
    support = np.minimum(a,b)*unit((np.minimum(hi,lo)-239.)/7.)*unit((16.-abs(hi-lo))/7.)
    if (support>.32).sum()<4:
        return
    # A corner can truncate one of the two clean strips. Allow only a
    # short continuation from its immediate neighbors.
    ref = .55*hi+.45*lo
    kernel = np.array([.42,.8,1.,.8,.42])
    def smooth(v):
        return np.convolve(v,kernel,mode='full')[2:-2]
    mass = smooth(support)
    level = smooth(ref*support)/np.maximum(mass,.01)
    trust = unit(mass/1.18)
    gap = level[index]-px
    clean = (gap>=-13.)&(gap<38.)&(px>=214.)
    weight = trust[index]*clean
    core = (d>.04)&(d<1.98)
    # Require repeated loss over several consecutive columns, spread
    # across both interleaved groups, plus a smaller loss on a second row.
    def reduce_bins(mask):
        strength = np.zeros_like(centers)
        np.maximum.at(strength,index,np.where(mask,gap*weight,0.))
        return strength
    loss = reduce_bins(core)
    shoulder = reduce_bins((d> -1.15)&(d<2.3)&(gap*weight<loss[index]-.15))
    radius = np.clip(1.4*period,3.8,6.)
    lo,hi = np.searchsorted(centers,[centers-radius,centers+radius])
    def local(v):
        acc = np.r_[0.,np.cumsum(v)]
        return acc[hi]-acc[lo]
    good = (loss>=8.)&(loss<=33.)
    n = local(good)
    even = local(good&(bins.astype(int)%2==0))
    strong = (n>=4)&(even>=1)&(n-even>=1)&(n>=.52*(hi-lo))
    strong &= local(good&(shoulder>2.2))>=2
    if not strong.any():
        return
    # Estimate the missing brightness by normal distance. Neighboring
    # dots, highlights and deep strokes cannot contribute to the profile.
    lo,hi = np.searchsorted(t,[t-radius,t+radius])
    j = np.arange((hi-lo).max())
    ix = np.minimum(lo[:,None]+j,len(t)-1)
    similar = np.maximum(0.,1.-abs(d[:,None]-d[ix])/.76)
    w = similar*weight[ix]*(j<(hi-lo)[:,None])
    mean = (w*np.clip(gap[ix],-6.,29.)).sum(axis=1)/np.maximum(w.sum(axis=1),.01)
    allowed = unit((mean-1.5)/4.)*unit((w.sum(axis=1)-1.)/2.)
    allowed *= unit((d+1.4)/.85)*unit((2.65-d)/.8)
    allowed *= unit((39.-gap)/12.)*unit((px-213.)/10.)
    allowed *= unit((side.end[valid]-1.35)/1.7)*trust[index]
    allowed *= unit(smooth(strong.astype(float))/1.2)[index]
    amount = np.minimum(np.clip(gap-1.,0.,25.),np.maximum(0.,1.18*mean))
    delta = allowed*amount
    evidence = good&strong
    if not evidence.any() or (delta>1.).sum()<4:
        return
    # A sharp isolated pen stroke has a tall peak and no shoulder. Require
    # a sustained deficit on the neighboring depth layer as well.
    broad = np.sum(shoulder[evidence])>.38*np.sum(loss[evidence])
    substantial = evidence.mean()>.54 and np.median(loss[evidence])>10.
    if broad and substantial:
        return y,x,delta,side


def _ends(side,y,x,lift,src,coverage,valid):
    """Extend a confirmed run only through a clean paper corner."""
    nx,ny = side.normal
    h,w = src.shape
    for end in (False,True):
        j = -1 if end else 0
        dx,dy = (-ny,nx) if end else (ny,-nx)
        distance = side.length-side.t[j] if end else side.t[j]
        ox = side.x[j]+.5-nx*side.d[j]-dx*distance
        oy = side.y[j]+.5-ny*side.d[j]-dy*distance
        along = (x+.5-ox)*dx+(y+.5-oy)*dy
        near = (along<6.) & (lift>4.)
        if near.sum()<3 or lift[near].sum()<25.:
            continue
        # Sample the actual segment and exclude padding around image edges.
        yy,xx = np.mgrid[int(oy)-9:int(oy)+10,int(ox)-9:int(ox)+10]
        keep = (yy>=0)&(yy<h)&(xx>=0)&(xx<w)
        yy,xx = yy[keep],xx[keep]
        keep = valid[yy,xx]
        yy,xx = yy[keep],xx[keep]
        t = (xx+.5-ox)*dx+(yy+.5-oy)*dy
        d = (xx+.5-ox)*nx+(yy+.5-oy)*ny
        px = src[yy,xx]
        inner = px[(t>3.)&(t<6.5)&(d>2.8)&(d<5.4)]
        outer = px[(t>-1.)&(t<4.)&(d< -1.6)&(d> -3.6)]
        if min(len(inner),len(outer))<5:
            continue
        if min(np.percentile(inner,25),np.percentile(outer,25))<243.:
            continue
        ref = .5*(np.median(inner)+np.median(outer))
        area = (t>=-.65)&(t<4.6)&(d>=-1.35)&(d<2.4)&(coverage[yy,xx]>0.)
        if not area.any():
            continue
        # An isolated opaque mark or continuous ink has priority.
        local = (d> -1.45)&(d<2.5)&(t> -1.5)&(t<3.6)
        if (px[local]<199.).any():
            continue
        fade = unit((4.6-t[area])/2.)*unit((2.4-d[area])/.8)*unit((d[area]+1.35)/.85)
        fade *= unit((px[area]-200.)/14.)
        amount = np.clip(ref-px[area]-1.5,0.,min(30.,2.*np.percentile(lift[near],80)))
        yield yy[area],xx[area],fade*amount


def refine(reference,pixels,coverage,alpha,grid,contour,report,write=None):
    if not .12<alpha<.86 or grid is None:
        return pixels
    offsets = report.get('edge_fit_px') if contour.depth is None else None
    matches = []
    for side in contour.sides:
        shift = offsets[side.index][0] if offsets is not None else 0.
        candidate = _measure(side,reference,coverage,shift,grid.period)
        if candidate is not None:
            matches.append(candidate)
    # An isolated line is ambiguous. Require another independently
    # supported boundary before restoring any pixels in this box.
    if len(matches)<2:
        return pixels
    # Corroborate using a different direction. Parallel sides alone
    # can both coincide with line work. Check in linear time.
    nx,ny = matches[0][-1].normal
    if not any(abs(nx*s.normal[1]-ny*s.normal[0])>.5 for *_,s in matches[1:]):
        return pixels
    # Bright peaks at a paper/screen transition can be as bright as
    # discolored paper. Protect them using the surrounding ink samples.
    ink = (reference<211.).astype('uint8')
    dark = cv2.boxFilter(ink,-1,(3,3),normalize=False)-ink
    target = pixels.copy()
    for y,x,lift,side in matches:
        corners = _ends(side,y,x,lift,reference,coverage,contour.valid)
        for iy,ix,gain in [(y,x,lift),*corners]:
            strength = np.clip(1.-.50*dark[iy,ix],0.,1.)
            increase = reference[iy,ix]+gain*strength
            take = (pixels[iy,ix]>=reference[iy,ix])&(np.rint(increase)>np.rint(target[iy,ix]))
            if write is not None:
                take &= write[iy,ix]>0.
            target[iy[take],ix[take]] = increase[take]
    count = int(np.count_nonzero(np.rint(target)!=np.rint(pixels)))
    if count:
        report['paper_edge_pixels'] = report.get('paper_edge_pixels',0)+count
        return target
    return pixels
