"""Small white wedges left between a rectangle corner and crossing line art."""
import cv2
import numpy as np

from local_screen import unit
from white_restore import _blur
from noisy_paper import _phase


def _sample(src,x,y,ok,grid,narrow=False):
    # Paper must wrap around the corner. An isolated bright highlight
    # on just one side is not evidence of continuous white paper.
    a = (x< -1.9)&(x> -6.5)
    b = (y< -1.9)&(y> -6.5)
    diagonal = src[a&b&ok]
    if len(diagonal)<12 or np.percentile(diagonal,20)<249.:
        return
    level = float(np.median(diagonal))
    for region in (a&(y>-.5)&(y<8.),b&(x>-.5)&(x<8.)):
        strip = src[ok&region]
        if len(strip)<18 or np.mean(strip>level-5.)<.52:
            return
    if narrow:
        # The end of a short strip often tapers against an ink stroke.
        # Reject the stroke first and sample two bands closer to the end.
        seed = ok&(x>.55)&(x<4.)&(y>.7)&(y<7.)
        if seed.sum()<16 or np.mean(src[seed]<218.)>.12:
            return
        seed &= src>=218.
    else:
        seed = ok&(x>=1.25)&(y>=1.25)&(x<7.)&(y<7.)
    yy,xx = np.nonzero(seed)
    z = src[seed]
    if not narrow and (len(z)<20 or np.mean(z<225.)>.08):
        return
    loss = level-np.median(z)
    peak = np.percentile(z,90)
    if narrow:
        if not 7.<loss<24. or peak<level-11. or peak<np.median(z)+6.:
            return
        # A thin dark rim alone must never lift the clean paper behind it.
        deep = src[seed&(x>2.5)&(y>2.)]
        if len(deep)<5 or level-np.median(deep)<max(5.,.55*loss):
            return
    elif not 5.<loss<17. or peak<level-7.:
        return
    # Look for the same drop close to both edges and further inside.
    for side,split in ((x[seed],2.25 if narrow else 4.),(y[seed],4.)):
        if any(len(p)<6 or np.median(p)>level-3. for p in (z[side<split],z[side>=split])):
            return
    # Avoid a real gray step or a patch of faint dots.
    residual = np.clip(z-np.median(z),-12.,12.)
    energy = np.mean(residual**2)
    if not 5.<energy<104.:
        return
    if grid is None:
        return seed,level,loss
    power = sum(abs(np.mean(residual*np.exp(2j*np.pi*(fx*xx+fy*yy))))**2
                for fx,fy in grid.waves)
    if 2.*power>.41*energy:
        return
    return seed,level,loss


def eligible(pixels,active,bar,keep,limit,report):
    if report.get('white_pixels') or report.get('paper_edge_pixels') or min(bar[3:])<8.:
        return False
    inside=active[keep]>0.
    if limit is not None:
        inside &= limit[keep]>0.
    a=pixels[keep]
    return np.count_nonzero(inside&(a>230.))>=36 and np.count_nonzero(inside&(a<215.))>=90


def refine(pixels,active,bar,keep,grid,limit,report):
    if not eligible(pixels,active,bar,keep,limit,report):
        return pixels
    valid = np.zeros(pixels.shape,bool)
    valid[keep] = True
    inside = valid&(active>0.)
    if limit is not None:
        inside &= limit>0.
    x,y,angle,w,h = bar
    iy,ix = np.ogrid[:pixels.shape[0],:pixels.shape[1]]
    c,s = np.cos(np.radians(angle)),np.sin(np.radians(angle))
    u = (ix+.5-x)*c+(iy+.5-y)*s
    v = (iy+.5-y)*c-(ix+.5-x)*s
    sides = (v,w-u,h-v,u)
    src = np.ascontiguousarray(pixels,dtype='f')
    narrow = min(w,h)<15.
    found = []
    for k,a in enumerate(sides):
        b = sides[k-1]
        if narrow and (k%2==0)==(w>=h):
            a,b = b,a
        match = _sample(src,a,b,valid,grid,narrow)
        if match is not None:
            found.append((a,b,*match))
    if not found:
        return pixels
    # Follow bright pixels from a confirmed patch up to a stroke.
    # A line or nearby grid should stop the correction, even at its peaks.
    bright = _blur((src>220.).astype('f'),3)
    anchors = _blur((src>(229. if narrow else 237.)).astype('f'),5)
    phase = _phase(src,[grid] if grid is not None else [])
    connected = inside&(src>218.)&(bright>=.64)&(anchors>.35)
    connected &= phase<.34
    _,labels = cv2.connectedComponents(connected.astype('uint8'),connectivity=8)
    delta = np.zeros_like(src)
    for a,b,seed,level,loss in found:
        ids = labels[seed]
        key = np.bincount(ids,minlength=2)[1:].argmax()+1
        if (ids==key).sum()<.68*len(ids):
            continue
        take = labels==key
        depth = np.minimum(a[take],b[take])
        fade = unit((depth+1.45)/.85)*unit((9.-depth)/2.)
        if narrow:
            fade *= unit((10.-a[take])/3.)*unit((min(w,h)+1.45-b[take])/.85)
        else:
            fade *= unit((21.-np.maximum(a[take],b[take]))/4.)
        fade *= unit((bright[take]-.64)/.25)*unit((anchors[take]-.35)/.36)
        fade *= unit((src[take]-216.)/12.) if narrow else unit((src[take]-219.)/14.)
        fade *= unit((.34-phase[take])/.14)
        if limit is not None:
            fade *= limit[take]
        change = np.clip(level-src[take],0.,min(28.,loss*1.5+9.))
        # Keep the contrast of fine pencil lines. Follow connected dark
        # runs within the paper, limiting them to the measured offset.
        pencil = take&(src<level-loss-7.)&(np.minimum(a,b)>.8)
        _,runs,stats,_ = cv2.connectedComponentsWithStats(pencil.astype('uint8'),connectivity=8)
        lengths = np.maximum(stats[:,cv2.CC_STAT_WIDTH],stats[:,cv2.CC_STAT_HEIGHT])
        lengths[0] = 0
        stroke = lengths[runs[take]]>=4
        change[stroke] = np.minimum(change[stroke],loss)
        delta[take] = np.maximum(delta[take],.94*fade*change)
    out = pixels+delta
    count = int(np.count_nonzero(np.rint(out)!=np.rint(pixels)))
    if count:
        if narrow:
            report['strip_paper_pixels'] = count
        report.update(white_pixels=count,corner_paper_pixels=count,
                      white_mean_lift=round(float(delta.sum()/count),3))
        return out
    return pixels
