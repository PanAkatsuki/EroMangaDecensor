"""Check signed residual bands on halftone sides after the other passes.

A locally plausible grid is a frequency suggestion, not permission to
copy a pattern. Measure a separate transmission bias on each flank.
"""
import numpy as np

import compact_rim
import phase_rim
import pixel_trace as audit
from local_screen import unit


def _response(t,d,a,expected,noise):
    # Exclude the seam from the model. Require a return to the background
    # on the far side; a sustained shadow should survive this check.
    pred=np.clip(expected,0.,255.)
    err=a-pred
    clear=(a>55.)&(pred>72.)&(abs(err)<max(45.,min(80.,4.6*noise)))
    far=d< -1.55
    outside=far&clear
    if outside.sum()<max(8,.60*far.sum()):
        return
    bias=np.median(err[outside])
    scatter=max(2.,1.48*np.median(abs(err[outside]-bias)))
    if abs(bias)>max(7.,noise) or scatter>24.:
        return
    # Each side must independently show the predicted texture, including
    # when the reference was pooled from several faces of a tiny box.
    wave=pred[outside]-pred[outside].mean()
    if np.std(wave)<max(6.,.76*scatter) or wave@(a[outside]-a[outside].mean())<.45*(wave@wave):
        return
    err=err-bias
    tail=(d>1.55)&clear
    if tail.sum()<max(3,.32*(d>1.55).sum()):
        return
    bands=((d>=-1.05)&(d<-.06),(d>.12)&(d<1.30))
    levels=[]
    for band in bands:
        # A clipped crest offers no sign information about a bright fringe.
        use=band&clear&~((a>=254.)&(pred>=250.))
        if use.sum()<max(4,.57*band.sum()) or np.ptp(t[use])<.47*np.ptp(t):
            return
        delta=err[use]
        level=.5*(np.median(delta)+np.mean(delta))
        if np.mean(np.sign(level)*delta>0.)<.69:
            return
        mid=.5*(t[0]+t[-1])
        for half in (use&(t<mid),use&(t>=mid)):
            if half.sum()<2 or np.mean(err[half])*np.sign(level)<.20*abs(level):
                return
        levels.append(level)
    lo,hi=levels
    sigma=max(noise*.8,scatter)
    if (lo*hi>=0. or min(abs(lo),abs(hi))<max(4.,.40*sigma)
            or abs(lo-hi)<max(14.,1.85*sigma) or max(abs(lo),abs(hi))>65.):
        return
    if abs(np.median(err[tail]))>max(7.,sigma,.54*abs(hi)):
        return
    # Taper the two sides separately. Don't cross the local prediction
    # or make an ink stroke lighter just because it touches a border.
    profile=lo*unit((d+1.36)/.70)*unit(-d/.30)+hi*unit(d/.36)*unit((1.55-d)/.72)
    step=np.sign(err)*np.minimum(abs(err),np.maximum(0.,np.sign(err)*profile))
    protect=unit((a-55.)/52.)*unit((255.-a)/12.)*unit((pred-72.)/34.)
    protect*=unit((max(34.,2.9*sigma)-abs(err-profile))/max(10.,sigma))
    return -np.clip(.80*step,-30.,30.)*protect*clear


def _windows(s,data,grid,shared):
    if shared is not None:
        base,wave,noise=shared
        yield slice(None),base+wave,noise,np.ones_like(s.d)
        return
    t=s.t
    width=min(np.ptp(t),np.clip(6.*grid.period,16.,32.))
    if width<max(7.,2.2*grid.period):
        return
    n=1+int(np.ceil(2.*(np.ptp(t)-width)/width))
    for mid in np.linspace(t[0]+width/2.,t[-1]-width/2.,n):
        l,r=np.searchsorted(t,(mid-width/2.-1.e-6,mid+width/2.+1.e-6))
        sl=slice(l,r)
        fit=phase_rim._model(s.x[sl],s.y[sl],t[sl],s.d[sl],data[sl],grid)
        if fit is None:
            continue
        pred,_,noise,coef=fit
        # A genuine change of shade across the boundary can produce
        # opposing residuals when the two levels are fitted by one ramp.
        if noise>24. or abs(coef[2])>8. or coef[0]<75.:
            continue
        yield sl,pred,noise,.1+.9*unit(1.-abs(t[sl]-mid)*2./width)


def _residual(t,d,a,pred,noise):
    """A signed profile estimated on the remaining error, not the initial mask."""
    pred=np.clip(pred,0.,255.)
    err=a-pred
    outer=d< -1.55
    inner=d>2.25
    safe=(a>48.)&(pred>58.)&(abs(err)<max(50.,min(80.,4.*noise)))
    # Both distant flanks must carry the same pattern. A change of shading
    # or a different texture is not a soft edge.
    centers=[]
    for zone in (outer,inner):
        ok=zone&safe
        if ok.sum()<max(6,.52*zone.sum()):
            return
        wave=pred[ok]-pred[ok].mean()
        if np.std(wave)<max(2.5,.36*noise):
            return
        gain=wave@(a[ok]-a[ok].mean())/(wave@wave)
        if not .38<gain<1.76:
            return
        centers.append(np.median(err[ok]))
    if abs(centers[0]-centers[1])>max(6.,noise):
        return
    err=err-np.mean(centers)
    safe&=~((a>=254.)&(pred>=249.))
    # Ink may cross a strip, but one crossing cannot authorize its neighbors.
    def measure(band):
        use=band&safe
        if use.sum()<max(5,.56*band.sum()) or np.ptp(t[use])<.52*np.ptp(t):
            return
        delta=err[use]
        med=np.median(delta)
        level=med+np.clip(delta-med,-noise-5.,noise+5.).mean()
        sign=np.sign(level)
        mid=.5*(t[0]+t[-1])
        stable=np.mean(sign*delta>0.)>=.7
        for half in (use&(t<mid),use&(t>=mid)):
            if half.sum()<2 or np.median(err[half])*sign<.26*abs(level):
                stable=False
        return level,stable
    # A narrow remnant often peaks *inside* the boundary. Combining it
    # with the zero crossing can make a serious defect look insignificant.
    # Also test a displaced pair. Its evidence must extend over the same
    # segment and decay before the deep reference band.
    front=measure((d>=-1.46)&(d<-.57))
    back=measure((d>.62)&(d<1.49))
    mid=(d>=-.38)&(d<.32)&safe
    tail=(d>1.80)&(d<=2.60)&safe
    pair=False
    narrow=False
    if back is not None and back[1] and tail.sum()>=4:
        hi=back[0]
        lo,fl=front if front else (0.,False)
        center=np.median(err[mid]) if mid.sum()>=3 else None
        outer=fl and lo*hi<0. and abs(lo)>max(3.,.32*noise)
        returned=abs(np.median(err[tail]))<max(5.,noise,.40*abs(hi))
        isolated=(center is not None and center*np.sign(hi)<.38*abs(hi)
                  and lo*np.sign(hi)<.23*abs(hi))
        if (returned and max(9.,.95*noise)<abs(hi)<61. and
                (outer or (isolated and abs(hi)>max(12.,1.36*noise)))):
            narrow=True
            pair=outer
            if not outer:
                lo=0.
    if not narrow:
        front=measure((d>=-1.10)&(d<-.03))
        back=measure((d>.08)&(d<1.30))
        if front is None or back is None:
            return
        lo,fl=front
        hi,bk=back
        if not bk or not max(5.,.64*noise)<abs(hi)<57.:
            return
        if tail.sum()<4 or abs(np.median(err[tail]))>max(6.,noise,.52*abs(hi)):
            return
        pair=fl and lo*hi<0. and abs(lo)>max(3.,.34*noise) and abs(lo-hi)>max(12.,1.55*noise)
        if not pair:
            # Even an aligned shadow can be dark inside. A residual that
            # straddles the edge with the same sign needs to be left alone.
            if (abs(hi)<max(10.,1.13*noise) or abs(lo)>.55*abs(hi)
                    or lo*np.sign(hi)>max(1.,.14*abs(hi))
                    or abs(hi-lo)<max(9.,1.1*noise)):
                return
            lo=0.
    if narrow:
        left=unit((d+1.36)/.42)*unit(-d/.62)
        right=unit((d-.06)/.74)*unit((1.55-d)/.32)
    else:
        left=unit((d+1.36)/.64)*unit(-d/.30)
        right=unit(d/.32)*unit((1.55-d)/.57)
    profile=lo*left+hi*right
    guard=unit((a-48.)/52.)*unit((pred-58.)/45.)*unit((255.-a)/10.)
    guard*=unit((max(38.,3.*noise)-abs(err-profile))/max(12.,noise))
    want=np.sign(err)*np.minimum(abs(err),np.maximum(0.,np.sign(err)*profile))
    conf=unit((abs(hi-lo)/max(5.,noise)-1.)/2.)
    primary=np.clip((.58+.22*conf)*want,-26.,26.)*guard*safe
    band=(right>.52)&safe&(guard>.45)
    extra=np.zeros_like(primary)
    if band.sum()>=4:
        remaining=err-primary
        bias=np.median(remaining[band])
        if bias*np.sign(hi)>max(2.,.24*noise) and np.mean(remaining[band]*hi>0.)>=.67:
            extra=np.clip(.72*(want-primary),-11.,11.)*guard*safe
    return -primary,-extra


def _observed(d,a,pred,raw,alpha,noise):
    """Recheck a putative seam against uncorrected transmission.

    A prior lift can make a real shadow look bipolar. A soft mask error
    instead changes polarity across the edge in the original observations.
    """
    from engine55 import cdf,SIGMA
    expected=np.clip(pred,0.,255.)
    signal=raw-expected*(1.-alpha*cdf(d/SIGMA))
    clear=(expected>58.)&(a>48.)&(abs(a-expected)<max(56.,3.5*noise))
    def level(lo,hi):
        valid=clear&(d>=lo)&(d<hi)
        if valid.sum()<3:
            return
        return float(np.median(signal[valid]))
    front,mid,back=level(-1.3,-.4),level(-.4,.25),level(.72,1.35)
    if (front is not None and mid is not None and back is not None
            and front< -4. and mid< -8. and back< -2.):
        return None
    outer=level(-1.24,-.12)
    inner=level(.28,1.46)
    if (outer is not None and inner is not None and outer*inner<0.
            and abs(outer)>max(4.,.45*noise) and abs(inner)>max(4.,.38*noise)):
        return np.sign(inner),False
    # A nearly axis-aligned seam can fall between the first two inside
    # rows. Require the reversal in the source as well as in the result.
    first=level(.16,.84)
    second=level(1.16,1.84)
    if (first is not None and second is not None and first*second<0.
            and abs(first)>max(12.,1.2*noise) and abs(second)>max(3.,.26*noise)
            and np.count_nonzero(abs(d-.5)<.34)>=8
            and np.mean(abs(d[(d>0.)&(d<1.)]-.5))<.16):
        return np.sign(first),True
    return 0.,False


def _bands(t,d,a,pred,noise,polarity,shifted):
    """Resolve a thin displaced remnant after the first corrections.

    Independent raw evidence permits a weaker screen on a light backing.
    Estimate the residual at several normal distances, so averaging over
    the zero crossing does not hide a remaining dark or bright row.
    """
    expected=np.clip(pred,0.,255.)
    err=a-expected
    clear=(expected>65.)&(a>52.)&(abs(err)<max(58.,min(76.,4.*noise)))
    outside=clear&(d< -1.55)
    inside=clear&(d>2.35)
    if min(outside.sum(),inside.sum())<7:
        return
    if (abs(np.median(err[inside])-np.median(err[outside]))>max(7.,noise)
            or np.median(abs(err[inside]))>max(12.,noise*1.65)):
        return
    bias=.5*(np.median(err[outside])+np.median(err[inside]))
    err=err-bias
    mid=.5*(t[0]+t[-1])
    values=np.zeros_like(d)
    evidence=False
    if shifted:
        bands=((.16,.84,polarity),(1.16,1.84,-polarity))
    else:
        bands=((.31,1.07,polarity),(.84,1.59,polarity),(-1.38,-.49,-polarity))
    for left,right,sign in bands:
        zone=(d>=left)&(d<right)
        use=zone&clear
        if use.sum()<max(5,.60*zone.sum()) or np.ptp(t[use])<.50*np.ptp(t):
            continue
        delta=err[use]*sign
        level=np.median(delta)
        if not max(5.,.62*noise)<level<60. or np.mean(delta>0.)<.72:
            continue
        halves=[err[use&h]*sign for h in (t<mid,t>=mid)]
        if any(len(h)<2 or np.median(h)<.23*level for h in halves):
            continue
        if sign==polarity:
            evidence=True
        taper=unit((d-left+.37)/.50)*unit((right+.37-d)/.50)
        fit=sign*level*taper
        values=np.where(abs(fit)>abs(values),fit,values)
    if not evidence:
        return
    guard=unit((a-52.)/53.)*unit((expected-65.)/45.)*unit((255.-a)/10.)
    guard*=unit((max(35.,2.8*noise)-abs(err-values))/max(12.,noise))
    need=np.sign(err)*np.minimum(abs(err),np.maximum(0.,np.sign(err)*values))
    primary=np.clip(.72*need,-26.,26.)*guard*clear
    core=(d>.4)&(d<1.55)&(abs(primary)>1.)
    extra=np.zeros_like(primary)
    remaining=(err-primary)[core]*polarity
    if len(remaining)>=4 and np.median(remaining)>max(2.,.22*noise) and np.mean(remaining>0.)>=.68:
        extra=np.clip(.75*(need-primary),-10.,10.)*guard*clear
    return -primary,-extra


def refine(frame,block,reference,active,grid,*,recheck=False):
    contour=frame.rim_contour
    pixels=block.pixels
    write=np.zeros_like(pixels,bool)
    write[frame.keep]=frame.writable(block.coverage)
    if grid is None:
        from local_screen import _depth
        contour.depth=_depth(pixels.shape,frame.bar)
    return correct(reference,pixels,active,write,contour,grid,frame.report,
                   getattr(frame,'raw',None),getattr(frame,'edge_candidates',()),
                   recheck=recheck,alpha=getattr(block,'opacity',None))


def correct(reference,pixels,active,write,contour,grid,report,raw,candidates,*,recheck,alpha=None):
    """Use one contour-based correction for a rectangle or a polygon tile."""
    trace=audit.active()
    facts=trace.facts if trace is not None else {}
    if grid is None:
        import rim_grid
        grid,n=rim_grid.choose(raw,contour.depth,contour,candidates)
        audit.facts(rim_local_candidates=n,rim_local_independent=True)
        if grid is None:
            return pixels
    out=pixels
    write=write&(active>0.)
    if not recheck:
        write&=abs(pixels-reference)<.001
    if contour.border_fixed is not None:
        write&=~contour.border_fixed
    sides=contour.sides
    pooled={}
    if 3<=len(sides)<=8 and max(s.length for s in sides)<=max(26.,8.*grid.period):
        pooled=compact_rim._fit(sides,reference,grid) or {}
    used=set(report.get('rim_local_sides',()))
    checked=accepted=up=down=revised=0
    for s in sides:
        pos=s.y,s.x
        allowed=write[pos]&(s.d> -1.36)&(s.d<1.55)
        if not allowed.any() or np.ptp(s.t)<max(4.,1.35*grid.period):
            continue
        checked+=1
        original=reference[pos]
        data=pixels[pos]
        total=np.zeros_like(s.d)
        extra=np.zeros_like(s.d)
        mass=np.zeros_like(s.d)
        for sl,pred,noise,weight in _windows(s,original,grid,pooled.get(s.index)):
            if not allowed[sl].any():
                continue
            mass[sl]+=weight
            args=(s.t[sl],s.d[sl],data[sl],pred,noise)
            polarity,shifted=0.,False
            if alpha is not None and raw is not None:
                evidence=_observed(s.d[sl],data[sl],pred,raw[s.y[sl],s.x[sl]],alpha,noise)
                if evidence is None:
                    continue
                polarity,shifted=evidence
            shift=_response(*args)
            if shift is not None:
                step=shift,0.
            else:
                step=_residual(*args)
                if polarity and recheck:
                    bands=_bands(*args,polarity,shifted)
                    if bands is not None and (step is None or
                            np.sum(abs(bands[0]))>np.sum(abs(step[0]))):
                        step=bands
            if step is None and recheck and polarity:
                # A previous pass may have removed the opposing band on
                # just part of this window. Keep the originally supported
                # estimate for the untouched samples only.
                untouched=abs(data[sl]-original[sl])<.001
                if untouched.any() and not untouched.all():
                    prior_step=_response(s.t[sl],s.d[sl],original[sl],pred,noise)
                    if prior_step is not None and np.any(prior_step[untouched]):
                        step=np.where(untouched,prior_step,0.),0.
            if step is None:
                continue
            total[sl]+=weight*step[0]
            extra[sl]+=weight*step[1]
            accepted+=1
        scale=unit((s.end-1.25)/1.45)/np.maximum(.35,mass)
        prior=data-original
        # Only extend earlier changes that agree in sign. A stronger correction
        # already applied by a different stage consumes this pixel's budget.
        budget=np.maximum(0.,38.-abs(prior))
        def target(shift):
            return np.clip(data+np.clip(shift*scale,-budget,budget),0.,255.).astype(pixels.dtype)
        final=total+extra
        final_values=target(final)
        diff=np.rint(final_values)-np.rint(data)
        take=allowed&(diff!=0.)&(prior*final>=0.)
        if take.any():
            if out is pixels:
                out=pixels.copy()
            out[s.y[take],s.x[take]]=final_values[take]
            up+=int((diff[take]>0.).sum())
            down+=int((diff[take]<0.).sum())
            revised+=int(np.count_nonzero(take&(np.rint(final_values)!=np.rint(target(total)))))
            used.add(s.index)
    audit.facts(rim_local_checked=facts.get('rim_local_checked',0)+checked,
                rim_local_period=float(grid.period),
                rim_local_accepted=facts.get('rim_local_accepted',0)+accepted,
                rim_local_recheck=facts.get('rim_local_recheck',0)+revised)
    if up+down:
        report.update(rim_local_sides=sorted(used),rim_local_period=round(float(grid.period),5))
        for key,num in [('up',up),('down',down),('pixels',up+down),('recheck',revised)]:
            report['rim_local_'+key]=report.get('rim_local_'+key,0)+num
    return out
