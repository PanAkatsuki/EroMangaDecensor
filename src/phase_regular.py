"""Phase alignment and scatter measurements shared by strip, page and main filters."""
import math
import numpy as np


def _coherence(coeff, waves, inside, outside):
    """Both spectral peaks must have the same phase on either side of the mask."""
    def phase(u, v, fx, fy, selection):
        y,x = np.nonzero(selection)
        stride = max(1, len(x)//1024)
        x,y = x[::stride],y[::stride]
        z = u[y,x] - 1j*v[y,x]
        z /= np.maximum(abs(z), 1.e-5)
        return np.mean(z * np.exp(-2j*np.pi*(x*fx+y*fy)))
    values = []
    for (fx,fy),u,v in zip(waves,coeff[::2],coeff[1::2]):
        p = phase(u,v,fx,fy,inside)
        q = phase(u,v,fx,fy,outside)
        values.append(float((p*q.conjugate()).real))
    return min(values)


def _directions(pairs):
    axes = []
    for x,y,err in pairs:
        norm = math.hypot(x,y)
        if max(map(abs,err))>.07:
            continue
        if axes:
            dx,dy = axes[0][:2]
            if abs(x*dy-y*dx) < .65*norm*math.hypot(dx,dy):
                continue
        axes.append((x,y,err))
        if len(axes)==2:
            break
    return axes


def _pair_errors(detail, coeff, axis, selection, min_pairs):
    dx,dy,(da,db) = axis
    y,x = np.nonzero(selection)
    h,w = detail.shape
    ok = (x+dx>=0)&(x+dx<w)&(y+dy>=0)&(y+dy<h)
    y,x = y[ok],x[ok]
    ok = selection[y+dy,x+dx]
    if ok.sum()<min_pairs:
        return None
    y,x = y[ok],x[ok]
    a,b,c,d = coeff
    # Remove the deterministic error of the nearest discrete phase offset.
    shift = ((math.cos(2*math.pi*da)-1)*a[y,x]+math.sin(2*math.pi*da)*b[y,x]
           + (math.cos(2*math.pi*db)-1)*c[y,x]+math.sin(2*math.pi*db)*d[y,x])
    return np.abs(detail[y+dy,x+dx]-detail[y,x]-shift)


def _scatter(detail, coeff, axis, selection, min_pairs=40):
    err = _pair_errors(detail,coeff,axis,selection,min_pairs)
    return None if err is None else float(np.median(err))


def split_agreement(coeff,fit,inside,outside):
    """Check both ends of a short reference band against the same interior."""
    y,x=np.nonzero(outside)
    along=x if np.ptp(x)>np.ptp(y) else y
    if np.ptp(along)<3.*fit.period:
        return 0.
    low=along<np.median(along)
    if min(low.sum(),(~low).sum())<len(along)/3.:
        return 0.
    half=np.zeros_like(outside)
    half[y[low],x[low]]=True
    return min(_coherence(coeff,fit.waves,inside,mask) for mask in (half,outside&~half))


def local_reference(fit):
    return fit.votes < max(4,.5*fit.windows)


def _near_gain(current,extra,coeff,axes,inside,ratios):
    # Require a substantial gain in both directions. Stop before either
    # direction becomes smoother than the same dots outside the box.
    if any(obs < max(ref*1.45,ref+2.) for obs,ref in ratios):
        return 0.
    low,high = 0.,1.
    for _ in range(5):
        amount = .5*(low+high)
        test = current+amount*extra
        if all(_scatter(test,coeff,axis,inside)>=ref for axis,(_,ref) in zip(axes,ratios)):
            low = amount
        else:
            high = amount
    if low<=0.:
        return 0.
    probe = current+low*extra
    if any(_scatter(probe,coeff,axis,inside)>obs-.5 for axis,(obs,_) in zip(axes,ratios)):
        return 0.
    return low
